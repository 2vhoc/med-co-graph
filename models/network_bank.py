"""Hierarchical Hybrid Network Bank (EMA Class Vectors + Learnable Morphology Vectors) & SupCon Loss."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class NetworkBank(nn.Module):
    """Stores hierarchical class representations B = {B_class, B_sub} (including Background=0):
    - B_class (num_classes, proj_dim): updated via EMA from real RoI features during training.
    - B_sub   (num_classes, K, proj_dim): learnable sub-vectors capturing intra-class morphologies.

    Refines RoI hidden feature `h` via Cross-Attention with fixed alpha:
        h' = h + alpha * f(h, B)
    """

    def __init__(
        self,
        feat_dim: int,
        num_classes: int,
        num_sub_vectors: int = 4,
        proj_dim: int = 256,
        num_heads: int = 4,
        ema_momentum: float = 0.99,
        alpha: float = 0.20,
        include_background: bool = True,
    ) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.num_classes = num_classes  # Background (0) + C disease classes
        self.num_sub_vectors = num_sub_vectors
        self.proj_dim = proj_dim
        self.ema_momentum = ema_momentum
        self.alpha = float(alpha)  # Fixed scalar
        self.include_background = include_background

        self.bank_classes = num_classes if include_background else num_classes - 1
        self.class_offset = 0 if include_background else 1

        # Level 1: Class-level vectors updated via EMA (real RoI feature centroids)
        init_cls = F.normalize(torch.randn(self.bank_classes, proj_dim), dim=-1)
        self.register_buffer("class_bank", init_cls)
        self.register_buffer("class_initialized", torch.zeros(self.bank_classes, dtype=torch.bool))

        # Level 2: Morphology sub-vectors per class learned via gradient + contrastive loss
        init_sub = torch.empty(self.bank_classes, num_sub_vectors, proj_dim)
        for c in range(self.bank_classes):
            q, _ = torch.linalg.qr(torch.randn(proj_dim, num_sub_vectors))
            init_sub[c] = q.t()[:num_sub_vectors]
        self.sub_bank = nn.Parameter(F.normalize(init_sub, dim=-1))

        # Projection & Cross-Attention f(h, B)
        self.proj_in = nn.Sequential(
            nn.Linear(feat_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.cross_attn = nn.MultiheadAttention(embed_dim=proj_dim, num_heads=num_heads, batch_first=True)
        self.proj_out = nn.Sequential(
            nn.Linear(proj_dim, feat_dim),
            nn.LayerNorm(feat_dim),
        )
        nn.init.zeros_(self.proj_out[0].weight)
        nn.init.zeros_(self.proj_out[0].bias)

    def get_normalized_banks(self) -> Tuple[torch.Tensor, torch.Tensor]:
        b_cls = F.normalize(self.class_bank, dim=-1)
        b_sub = F.normalize(self.sub_bank, dim=-1)
        return b_cls, b_sub

    @torch.no_grad()
    def update_ema(
        self,
        z: torch.Tensor,
        labels: torch.Tensor,
        max_ious: Optional[torch.Tensor] = None,
        fg_iou_threshold: float = 0.65,
        bg_iou_threshold: float = 0.30,
    ) -> None:
        """Update class-level EMA vectors B_class from clean RoI embeddings."""
        z_det = F.normalize(z.detach(), dim=-1)
        for c_bank in range(self.bank_classes):
            lbl = c_bank + self.class_offset
            mask = labels == lbl
            if max_ious is not None:
                if lbl > 0:
                    mask = mask & (max_ious >= fg_iou_threshold)
                else:
                    mask = mask & (max_ious <= bg_iou_threshold)
            if not mask.any():
                continue
            batch_mean = F.normalize(z_det[mask].mean(dim=0), dim=-1)
            if not bool(self.class_initialized[c_bank].item()):
                self.class_bank[c_bank].copy_(batch_mean)
                self.class_initialized[c_bank] = True
            else:
                updated = self.ema_momentum * self.class_bank[c_bank] + (1.0 - self.ema_momentum) * batch_mean
                self.class_bank[c_bank].copy_(F.normalize(updated, dim=-1))

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Label-free refinement: h' = h + alpha * f(h, B)."""
        z_raw = self.proj_in(h)
        z = F.normalize(z_raw, dim=-1)  # (N, D)

        b_cls, b_sub = self.get_normalized_banks()
        # Concatenate class vectors and morphology sub-vectors as Key/Value bank memory
        b_all = torch.cat([b_cls.unsqueeze(1), b_sub], dim=1)  # (C_b, 1 + K, D)
        kv = b_all.reshape(-1, self.proj_dim).unsqueeze(0).expand(h.size(0), -1, -1)  # (N, C_b*(1+K), D)

        attn_out, _ = self.cross_attn(query=z.unsqueeze(1), key=kv, value=kv, need_weights=False)
        f_hb = self.proj_out(attn_out.squeeze(1))  # (N, feat_dim)
        h_refined = h + self.alpha * f_hb

        # Similarity per class (max across class vector + K morphology sub-vectors)
        sim_all = torch.matmul(z, b_all.reshape(-1, self.proj_dim).t()).view(
            h.size(0), self.bank_classes, 1 + self.num_sub_vectors
        )
        class_max_sim = sim_all.max(dim=-1).values  # (N, C_b)
        if not self.include_background:
            bg_pad = torch.zeros((h.size(0), 1), device=h.device, dtype=class_max_sim.dtype)
            full_class_sim = torch.cat([bg_pad, class_max_sim], dim=-1)
        else:
            full_class_sim = class_max_sim

        return h_refined, {
            "z": z,
            "class_max_sim": full_class_sim,
            "alpha": torch.full((h.size(0),), self.alpha, device=h.device, dtype=h.dtype),
        }

    def compute_contrastive_loss(
        self,
        z: torch.Tensor,
        labels: torch.Tensor,
        max_ious: Optional[torch.Tensor] = None,
        fg_iou_threshold: float = 0.65,
        bg_iou_threshold: float = 0.30,
        contrastive_temp: float = 0.1,
    ) -> torch.Tensor:
        """Hybrid InfoNCE / Supervised Contrastive Loss against B_class (EMA) + B_sub (Learnable)."""
        device = z.device
        b_cls, b_sub = self.get_normalized_banks()  # (C_b, D), (C_b, K, D)
        C_b, K, D = b_sub.shape

        valid_mask = labels >= self.class_offset
        if max_ious is not None:
            fg_mask = (labels > 0) & (max_ious >= fg_iou_threshold)
            if self.include_background:
                bg_mask = (labels == 0) & (max_ious <= bg_iou_threshold)
                bg_idx = torch.nonzero(bg_mask, as_tuple=False).squeeze(-1)
                max_bg = max(16, 2 * int(fg_mask.sum().item()))
                if bg_idx.numel() > max_bg:
                    perm = torch.randperm(bg_idx.numel(), device=device)[:max_bg]
                    keep = torch.zeros_like(bg_mask)
                    keep[bg_idx[perm]] = True
                    bg_mask = keep
                valid_mask = valid_mask & (fg_mask | bg_mask)
            else:
                valid_mask = valid_mask & fg_mask

        if valid_mask.sum() < 2:
            return z.new_zeros(())

        z_sel = z[valid_mask]
        y_sel = labels[valid_mask] - self.class_offset
        M = z_sel.size(0)
        rows = torch.arange(M, device=device)

        b_all = torch.cat([b_cls.unsqueeze(1), b_sub], dim=1)  # (C_b, 1 + K, D)
        sim_all = torch.matmul(z_sel, b_all.reshape(-1, D).t()).view(M, C_b, 1 + K)

        # Positive: EMA class vector + nearest morphology sub-vector of the true class
        true_cls_sim = sim_all[rows, y_sel, 0].unsqueeze(-1)
        true_sub_sims = sim_all[rows, y_sel, 1:]  # (M, K)
        best_sub_idx = true_sub_sims.argmax(dim=-1).detach()
        true_sub_sim = true_sub_sims[rows, best_sub_idx].unsqueeze(-1)

        # Negatives: all class & morphology vectors of OTHER classes
        other_mask = torch.ones((M, C_b), device=device, dtype=torch.bool)
        other_mask[rows, y_sel] = False
        neg_logits = sim_all[other_mask].view(M, (C_b - 1) * (1 + K))

        # Symmetric InfoNCE over both class anchor and morphology sub-vector
        loss_cls_con = F.cross_entropy(
            torch.cat([true_cls_sim, neg_logits], dim=-1) / contrastive_temp,
            torch.zeros(M, dtype=torch.long, device=device),
        )
        loss_sub_con = F.cross_entropy(
            torch.cat([true_sub_sim, neg_logits], dim=-1) / contrastive_temp,
            torch.zeros(M, dtype=torch.long, device=device),
        )
        return 0.5 * (loss_cls_con + loss_sub_con)
