"""GraphBank v2: Residual Dual-Branch + Composite Node C_AB Supervision + Reverse Decoding."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.graph_bank import CooccurrenceGraphSpec, GraphAttentionBlock


class MultiPrototypeGraphBankV2(nn.Module):
    """Residual dual-branch Multi-Prototype Co-occurrence GraphBank v2.

    Upgrades over v1:
      1. Direct supervision of composite nodes C_AB (y_comp = y_A * y_B) with Focal BCE
         and learnable non-negative reverse decoding:
             logit_A' = logit_A + alpha_AB * softplus(logit_C_AB)
      2. Residual dual-branch output guaranteeing baseline capacity >= plain direct head:
             logits_base = direct_logits + gamma_gnn * delta_GNN + gamma_proto * (node_sims / proto_score_temp)
    """

    def __init__(
        self,
        feat_dim: int,
        graph_spec: CooccurrenceGraphSpec,
        num_prototypes: int = 5,
        proj_dim: int = 256,
        gnn_dim: int = 128,
        num_heads: int = 4,
        gnn_layers: int = 2,
        ema_momentum: float = 0.99,
        proto_temp: float = 0.10,
        proto_score_temp: float = 0.25,
        init_gamma_gnn: float = 0.10,
        init_gamma_proto: float = 0.05,
        init_alpha_raw: float = -2.2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.graph_spec = graph_spec
        self.num_classes = graph_spec.num_classes
        self.include_background = graph_spec.include_background
        self.bg_index = graph_spec.bg_index
        self.composite_pairs = list(graph_spec.composite_pairs)
        self.num_composites = len(self.composite_pairs)
        self.composite_offset = graph_spec.composite_offset
        self.num_nodes = graph_spec.num_nodes
        self.num_prototypes = int(num_prototypes)
        self.proj_dim = int(proj_dim)
        self.gnn_dim = int(gnn_dim)
        self.ema_momentum = float(ema_momentum)
        self.proto_temp = float(proto_temp)
        self.proto_score_temp = float(proto_score_temp)

        # Direct branch (identical capacity to PlainClassifierHead)
        self.direct_head = nn.Sequential(
            nn.LayerNorm(self.feat_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.feat_dim, self.num_classes + 1),
        )

        # Orthogonalized EMA morphology prototypes (updated via K-Means warm-start & no-grad EMA)
        init_protos = torch.empty(self.num_nodes, self.num_prototypes, self.proj_dim)
        for v in range(self.num_nodes):
            q, _ = torch.linalg.qr(torch.randn(self.proj_dim, self.num_prototypes))
            init_protos[v] = q.t()[: self.num_prototypes]
        self.register_buffer("prototypes", F.normalize(init_protos, dim=-1))
        self.register_buffer("proto_initialized", torch.zeros(self.num_nodes, dtype=torch.bool))
        self.register_buffer("adj_prior", torch.tensor(graph_spec.adj_prior, dtype=torch.float32))

        if self.composite_pairs:
            comp_t = torch.tensor(self.composite_pairs, dtype=torch.long)
            inc = torch.zeros((self.num_composites, self.num_classes), dtype=torch.float32)
            for k, (a, b) in enumerate(self.composite_pairs):
                inc[k, a] = 1.0
                inc[k, b] = 1.0
        else:
            comp_t = torch.zeros((0, 2), dtype=torch.long)
            inc = torch.zeros((0, self.num_classes), dtype=torch.float32)
        self.register_buffer("composite_pairs_tensor", comp_t)
        self.register_buffer("comp_incidence", inc)

        # Projection into normalized prototype space
        self.proj_in = nn.Sequential(
            nn.Linear(self.feat_dim, self.proj_dim),
            nn.LayerNorm(self.proj_dim),
            nn.GELU(),
            nn.Linear(self.proj_dim, self.proj_dim),
        )

        # Node token builder + structural/learned Graph Attention
        self.node_encoder = nn.Sequential(
            nn.Linear(self.proj_dim * 2 + 1, self.gnn_dim),
            nn.LayerNorm(self.gnn_dim),
            nn.GELU(),
        )
        self.node_pos_embed = nn.Parameter(torch.randn(1, self.num_nodes, self.gnn_dim) * 0.02)
        self.gnn_blocks = nn.ModuleList(
            [GraphAttentionBlock(self.gnn_dim, num_heads=num_heads, dropout=dropout) for _ in range(gnn_layers)]
        )
        self.node_readout = nn.Linear(self.gnn_dim, 1)
        # Near-zero init for disease & background deltas so GraphBank starts gently on top of direct_head
        nn.init.normal_(self.node_readout.weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.node_readout.bias)

        # Dedicated composite readout head (normal init so C_AB learns crisp co-occurrence immediately)
        self.comp_readout = nn.Linear(self.gnn_dim, 1) if self.num_composites > 0 else None

        # Learnable residual fusion gates
        self.gamma_gnn = nn.Parameter(torch.full((self.num_classes,), float(init_gamma_gnn)))
        self.gamma_proto = nn.Parameter(torch.full((self.num_classes,), float(init_gamma_proto)))
        self.gamma_bg_gnn = nn.Parameter(torch.tensor(float(init_gamma_gnn)))

        # Non-negative reverse-decoding coupling alpha_AB = softplus(comp_alpha_raw) (~0.10 at init=-2.2)
        if self.num_composites > 0:
            self.comp_alpha_raw: Optional[nn.Parameter] = nn.Parameter(
                torch.full((self.num_composites,), float(init_alpha_raw))
            )
        else:
            self.comp_alpha_raw = None

    @torch.no_grad()
    def warm_start_from_features(self, features_by_node: Dict[int, torch.Tensor], seed: int = 42) -> Dict[int, int]:
        """Initialize the K morphology prototypes per node via K-Means on pre-extracted RoI features."""
        from sklearn.cluster import KMeans

        was_training = self.training
        self.eval()
        device = self.prototypes.device
        counts: Dict[int, int] = {}

        for node_idx, raw_feats in features_by_node.items():
            if not (0 <= node_idx < self.num_nodes) or raw_feats.numel() == 0:
                continue
            feats = raw_feats.to(device=device, dtype=torch.float32)
            z = F.normalize(self.proj_in(feats), dim=-1)
            n_samples = int(z.size(0))
            counts[node_idx] = n_samples

            if n_samples >= self.num_prototypes:
                km = KMeans(n_clusters=self.num_prototypes, n_init=10, random_state=seed)
                km.fit(z.detach().cpu().numpy())
                centroids = torch.from_numpy(km.cluster_centers_).to(device=device, dtype=self.prototypes.dtype)
                centroids = F.normalize(centroids, dim=-1)
            else:
                gen = torch.Generator(device="cpu").manual_seed(seed + node_idx)
                base = z.detach().cpu()
                reps = [base[i % n_samples] for i in range(self.num_prototypes)]
                stacked = torch.stack(reps, dim=0)
                noise = torch.randn(stacked.shape, generator=gen) * 0.05
                centroids = F.normalize((stacked + noise).to(device=device, dtype=self.prototypes.dtype), dim=-1)

            self.prototypes[node_idx].copy_(centroids)
            self.proto_initialized[node_idx] = True

        if was_training:
            self.train()
        return counts

    def build_node_targets(self, targets: torch.Tensor) -> torch.Tensor:
        """Map multi-label disease targets (N, C) to all V graph nodes (diseases + bg + composites)."""
        n = targets.size(0)
        node_t = targets.new_zeros((n, self.num_nodes))
        node_t[:, : self.num_classes] = (targets > 0.5).to(node_t.dtype)

        if self.include_background and self.bg_index is not None:
            is_bg = (targets.sum(dim=-1) < 0.5).to(node_t.dtype)
            node_t[:, self.bg_index] = is_bg

        if self.composite_pairs_tensor.numel() > 0:
            a_idx = self.composite_pairs_tensor[:, 0]
            b_idx = self.composite_pairs_tensor[:, 1]
            both = ((targets[:, a_idx] > 0.5) & (targets[:, b_idx] > 0.5)).to(node_t.dtype)
            node_t[:, self.composite_offset :] = both

        return node_t

    def forward(
        self,
        h: torch.Tensor,
        base_logits: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Residual Dual-Branch forward with composite node C_AB reverse decoding."""
        del base_logits
        if h.size(0) == 0:
            empty_z = h.new_zeros((0, self.proj_dim))
            empty_c = h.new_zeros((0, self.num_classes))
            empty_bg = h.new_zeros((0,))
            empty_comp = h.new_zeros((0, self.num_composites))
            empty_ns = h.new_zeros((0, self.num_nodes))
            empty_ps = h.new_zeros((0, self.num_nodes, self.num_prototypes))
            alpha_ab = (
                F.softplus(self.comp_alpha_raw)
                if self.comp_alpha_raw is not None
                else h.new_zeros((0,))
            )
            return empty_c, {
                "z": empty_z,
                "node_sims": empty_ns,
                "proto_sims": empty_ps,
                "proto_weights": empty_ps,
                "delta_logits": empty_c,
                "bg_logit": empty_bg,
                "comp_logits": empty_comp,
                "comp_boost": empty_c,
                "alpha_ab": alpha_ab,
                "gamma_gnn": self.gamma_gnn,
                "gamma_proto": self.gamma_proto,
            }

        # Branch 1: Direct MLP head (unconstrained baseline capacity)
        direct_out = self.direct_head(h)
        direct_disease_logits = direct_out[:, : self.num_classes]
        direct_bg_logit = direct_out[:, self.num_classes]

        # Branch 2: 5-Prototype Matching + Co-occurrence GNN
        z = F.normalize(self.proj_in(h), dim=-1)  # (N, D)
        protos = F.normalize(self.prototypes, dim=-1)  # (V, K, D)

        proto_sims = torch.einsum("nd,vkd->nvk", z, protos)  # (N, V, K)
        proto_weights = F.softmax(proto_sims / self.proto_temp, dim=-1)  # (N, V, K)
        matched_protos = torch.einsum("nvk,vkd->nvd", proto_weights, protos)  # (N, V, D)
        node_sims = (proto_sims * proto_weights).sum(dim=-1)  # (N, V)

        z_exp = z.unsqueeze(1).expand(-1, self.num_nodes, -1)
        node_inputs = torch.cat([z_exp, matched_protos, node_sims.unsqueeze(-1)], dim=-1)
        node_feats = self.node_encoder(node_inputs) + self.node_pos_embed

        for block in self.gnn_blocks:
            node_feats = block(node_feats, self.adj_prior)

        node_deltas = self.node_readout(node_feats).squeeze(-1)  # (N, V)
        delta_gnn = node_deltas[:, : self.num_classes]
        disease_node_sims = node_sims[:, : self.num_classes]

        if self.include_background and self.bg_index is not None:
            delta_bg_gnn = node_deltas[:, self.bg_index]
            bg_logit = direct_bg_logit + self.gamma_bg_gnn * delta_bg_gnn
        else:
            bg_logit = direct_bg_logit

        logits_base = (
            direct_disease_logits
            + self.gamma_gnn.unsqueeze(0) * delta_gnn
            + self.gamma_proto.unsqueeze(0) * (disease_node_sims / self.proto_score_temp)
        )

        # Upgrade 1: Composite node C_AB readout + non-negative reverse decoding into (A, B)
        if self.num_composites > 0 and self.comp_readout is not None and self.comp_alpha_raw is not None:
            comp_feats = node_feats[:, self.composite_offset :, :]
            comp_logits = self.comp_readout(comp_feats).squeeze(-1)  # (N, M_comp)
            alpha_ab = F.softplus(self.comp_alpha_raw)  # (M_comp,) >= 0
            weighted_comp = F.softplus(comp_logits) * alpha_ab.unsqueeze(0)
            comp_boost = torch.matmul(weighted_comp, self.comp_incidence.to(dtype=weighted_comp.dtype))
        else:
            comp_logits = h.new_zeros((h.size(0), 0))
            alpha_ab = h.new_zeros((0,))
            comp_boost = torch.zeros_like(logits_base)

        refined_logits = logits_base + comp_boost
        return refined_logits, {
            "z": z,
            "node_sims": node_sims,
            "proto_sims": proto_sims,
            "proto_weights": proto_weights,
            "delta_logits": delta_gnn,
            "bg_logit": bg_logit,
            "comp_logits": comp_logits,
            "comp_boost": comp_boost,
            "alpha_ab": alpha_ab,
            "gamma_gnn": self.gamma_gnn,
            "gamma_proto": self.gamma_proto,
        }

    @torch.no_grad()
    def update_ema(self, z: torch.Tensor, targets: torch.Tensor) -> None:
        """No-grad online K-Means (hard top-1) EMA update of the 5 morphology prototypes per active node."""
        if z.size(0) == 0:
            return
        z_det = F.normalize(z.detach(), dim=-1)
        node_targets = self.build_node_targets(targets)

        for v in range(self.num_nodes):
            mask = node_targets[:, v] > 0.5
            if not mask.any():
                continue
            z_pos = z_det[mask]
            protos_v = F.normalize(self.prototypes[v], dim=-1)
            sims = torch.matmul(z_pos, protos_v.t())
            best_k = sims.argmax(dim=-1)

            was_init = bool(self.proto_initialized[v].item())
            for k in range(self.num_prototypes):
                k_mask = best_k == k
                if not k_mask.any():
                    continue
                centroid = F.normalize(z_pos[k_mask].mean(dim=0), dim=-1)
                if not was_init:
                    self.prototypes[v, k].copy_(centroid)
                else:
                    updated = self.ema_momentum * protos_v[k] + (1.0 - self.ema_momentum) * centroid
                    self.prototypes[v, k].copy_(F.normalize(updated, dim=-1))
            if not was_init:
                self.proto_initialized[v] = True

    def compute_losses(
        self,
        refined_logits: torch.Tensor,
        aux: Dict[str, Any],
        targets: torch.Tensor,
        contrastive_weight: float = 0.15,
        contrastive_temp: float = 0.10,
        diversity_weight: float = 0.02,
        focal_gamma: float = 1.25,
        bg_loss_weight: float = 0.40,
        comp_loss_weight: float = 0.50,
        comp_pos_weight: float = 2.0,
        delta_reg_weight: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """Multi-label Focal BCE + Composite Focal BCE + Prototype InfoNCE + Diversity + BG BCE."""
        del delta_reg_weight
        zero = refined_logits.new_zeros(())
        if refined_logits.size(0) == 0:
            return {
                "loss_total": zero,
                "loss_cls": zero,
                "loss_comp": zero,
                "loss_con": zero,
                "loss_div": zero,
                "loss_bg": zero,
            }

        targets_f = targets.to(dtype=refined_logits.dtype)

        # 1. Multi-label Focal BCE on final refined disease logits
        bce = F.binary_cross_entropy_with_logits(refined_logits, targets_f, reduction="none")
        probs = torch.sigmoid(refined_logits)
        pt = targets_f * probs + (1.0 - targets_f) * (1.0 - probs)
        focal_factor = (1.0 - pt).clamp(min=0.0, max=1.0) ** focal_gamma
        loss_cls = (focal_factor * bce).mean()

        # 2. Direct supervision of composite nodes C_AB against y_comp = y_A * y_B
        comp_logits = aux.get("comp_logits")
        if comp_loss_weight > 0.0 and self.num_composites > 0 and comp_logits is not None and comp_logits.numel() > 0:
            a_idx = self.composite_pairs_tensor[:, 0]
            b_idx = self.composite_pairs_tensor[:, 1]
            y_comp = ((targets_f[:, a_idx] > 0.5) & (targets_f[:, b_idx] > 0.5)).to(dtype=comp_logits.dtype)
            pw = torch.full((self.num_composites,), float(comp_pos_weight), device=comp_logits.device, dtype=comp_logits.dtype)
            comp_bce = F.binary_cross_entropy_with_logits(comp_logits, y_comp, pos_weight=pw, reduction="none")
            p_comp = torch.sigmoid(comp_logits)
            pt_comp = y_comp * p_comp + (1.0 - y_comp) * (1.0 - p_comp)
            ff_comp = (1.0 - pt_comp).clamp(min=0.0, max=1.0) ** focal_gamma
            loss_comp = (ff_comp * comp_bce).mean()
        else:
            loss_comp = zero

        # 3. Multi-positive prototype InfoNCE contrastive loss
        node_targets = self.build_node_targets(targets_f)
        node_max_sim = aux["proto_sims"].max(dim=-1).values / contrastive_temp
        pos_mask = node_targets > 0.5
        neg_mask = node_targets < 0.5
        valid_rows = pos_mask.any(dim=-1) & neg_mask.any(dim=-1)

        if valid_rows.any():
            logits_v = node_max_sim[valid_rows]
            pos_v = pos_mask[valid_rows]
            neg_v = neg_mask[valid_rows]
            logits_shift = logits_v - logits_v.max(dim=-1, keepdim=True).values.detach()
            exp_logits = torch.exp(logits_shift)
            neg_sum = (exp_logits * neg_v.to(exp_logits.dtype)).sum(dim=-1, keepdim=True)
            log_prob = logits_shift - torch.log(exp_logits + neg_sum + 1e-8)
            loss_con = (-(log_prob * pos_v.to(log_prob.dtype)).sum(dim=-1) / pos_v.sum(dim=-1).clamp_min(1)).mean()
        else:
            loss_con = zero

        # 4. Prototype usage diversity KL
        if valid_rows.any():
            pos_pw = aux["proto_weights"][pos_mask]
            if pos_pw.size(0) > 0:
                mean_usage = pos_pw.mean(dim=0).clamp_min(1e-6)
                uniform_target = torch.full_like(mean_usage, 1.0 / self.num_prototypes)
                loss_div = F.kl_div(mean_usage.log(), uniform_target, reduction="sum")
            else:
                loss_div = zero
        else:
            loss_div = zero

        # 5. Background BCE
        bg_logit = aux.get("bg_logit")
        if bg_loss_weight > 0.0 and bg_logit is not None:
            is_bg = (targets_f.sum(dim=-1) < 0.5).to(dtype=refined_logits.dtype)
            loss_bg = F.binary_cross_entropy_with_logits(bg_logit, is_bg)
        else:
            loss_bg = zero

        loss_total = (
            loss_cls
            + comp_loss_weight * loss_comp
            + contrastive_weight * loss_con
            + diversity_weight * loss_div
            + bg_loss_weight * loss_bg
        )
        return {
            "loss_total": loss_total,
            "loss_cls": loss_cls,
            "loss_comp": loss_comp,
            "loss_con": loss_con,
            "loss_div": loss_div,
            "loss_bg": loss_bg,
        }
