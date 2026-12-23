"""CropGraphClassifierV2: High-res Crop + Global Context + SpatialProposalGraph + GraphBank v2."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.crop_graph_classifier import CropBackboneWrapper, PlainClassifierHead
from models.graph_bank import CooccurrenceGraphSpec
from models.graph_bank_v2 import MultiPrototypeGraphBankV2


class SpatialProposalGraphBlock(nn.Module):
    """Intra-image Spatial Cross-Region Attention across overlapping/nearby proposals (~0.35M params)."""

    def __init__(
        self,
        feat_dim: int = 512,
        attn_dim: int = 192,
        num_heads: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if attn_dim % num_heads != 0:
            raise ValueError(f"attn_dim ({attn_dim}) must be divisible by num_heads ({num_heads})")
        self.feat_dim = int(feat_dim)
        self.attn_dim = int(attn_dim)
        self.num_heads = int(num_heads)
        self.head_dim = attn_dim // num_heads

        self.norm = nn.LayerNorm(self.feat_dim)
        self.qkv = nn.Linear(self.feat_dim, self.attn_dim * 3)
        self.spatial_bias_mlp = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Linear(16, self.num_heads),
        )
        self.drop = nn.Dropout(dropout)
        self.out_proj = nn.Linear(self.attn_dim, self.feat_dim)
        # Zero-init output projection so the residual spatial graph starts strictly as identity
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    @staticmethod
    def _compute_pairwise_spatial(boxes_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute pairwise `[IoU, dx, dy, dist]` and soft locality prior for boxes in `[0, 1]`."""
        x1 = boxes_norm[:, 0].clamp(0.0, 1.0)
        y1 = boxes_norm[:, 1].clamp(0.0, 1.0)
        x2 = boxes_norm[:, 2].clamp(0.0, 1.0)
        y2 = boxes_norm[:, 3].clamp(0.0, 1.0)
        bw = (x2 - x1).clamp(min=1e-4)
        bh = (y2 - y1).clamp(min=1e-4)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        area = bw * bh

        ix1 = torch.maximum(x1.unsqueeze(1), x1.unsqueeze(0))
        iy1 = torch.maximum(y1.unsqueeze(1), y1.unsqueeze(0))
        ix2 = torch.minimum(x2.unsqueeze(1), x2.unsqueeze(0))
        iy2 = torch.minimum(y2.unsqueeze(1), y2.unsqueeze(0))
        inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
        union = (area.unsqueeze(1) + area.unsqueeze(0) - inter).clamp(min=1e-6)
        iou = inter / union

        dx = cx.unsqueeze(0) - cx.unsqueeze(1)
        dy = cy.unsqueeze(0) - cy.unsqueeze(1)
        dist = torch.sqrt(dx * dx + dy * dy + 1e-8)

        rel = torch.stack([iou, dx, dy, dist], dim=-1)  # (M, M, 4)
        locality_prior = torch.log((iou + torch.exp(-dist / 0.25)).clamp(min=1e-4))
        return rel, locality_prior

    def forward(
        self,
        h: torch.Tensor,
        boxes_norm: Optional[torch.Tensor],
        crop_img_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Apply image-isolated cross-region spatial attention to fused proposal features `(M, feat_dim)`."""
        m = h.size(0)
        if m <= 1 or boxes_norm is None:
            return h

        h_norm = self.norm(h)
        qkv = self.qkv(h_norm).view(m, 3, self.num_heads, self.head_dim)
        q = qkv[:, 0].transpose(0, 1)  # (H, M, Hd)
        k = qkv[:, 1].transpose(0, 1)  # (H, M, Hd)
        v = qkv[:, 2].transpose(0, 1)  # (H, M, Hd)

        # Compute full attention logits in fp32 for numeric stability with -inf masks
        scale = 1.0 / math.sqrt(self.head_dim)
        attn_logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale  # (H, M, M)

        rel, locality_prior = self._compute_pairwise_spatial(boxes_norm.float())
        spatial_bias = self.spatial_bias_mlp(rel.to(dtype=h.dtype)).float().permute(2, 0, 1)  # (H, M, M)
        eye = torch.eye(m, device=h.device, dtype=torch.bool)
        locality = locality_prior.masked_fill(eye, 0.0).unsqueeze(0)  # zero bias on self-loop

        attn_logits = attn_logits + spatial_bias + locality
        same_img = crop_img_idx.unsqueeze(1) == crop_img_idx.unsqueeze(0)  # (M, M)
        attn_logits = attn_logits.masked_fill(~same_img.unsqueeze(0), -1e4)

        attn = F.softmax(attn_logits, dim=-1).to(dtype=v.dtype)
        attn = self.drop(attn)
        out = torch.matmul(attn, v).transpose(0, 1).contiguous().view(m, self.attn_dim)
        return h + self.drop(self.out_proj(out))


class CropGraphClassifierV2(nn.Module):
    """Independent medical Crop + Global Context + Geometry + SpatialProposalGraph + GraphBank v2."""

    def __init__(
        self,
        graph_spec: CooccurrenceGraphSpec,
        backbone_name: str = "convnext_base.fb_in22k_ft_in1k_384",
        pretrained: bool = True,
        feat_dim: int = 512,
        num_prototypes: int = 5,
        proj_dim: int = 256,
        gnn_dim: int = 128,
        spatial_attn_dim: int = 192,
        num_heads: int = 4,
        gnn_layers: int = 2,
        ema_momentum: float = 0.99,
        proto_temp: float = 0.10,
        proto_score_temp: float = 0.25,
        dropout: float = 0.25,
        drop_path_rate: float = 0.2,
        use_dummy_backbone: bool = False,
        grad_checkpoint: bool = False,
        use_graph_bank: bool = True,
    ) -> None:
        super().__init__()
        self.graph_spec = graph_spec
        self.num_classes = graph_spec.num_classes
        self.feat_dim = int(feat_dim)
        self.use_graph_bank = bool(use_graph_bank)

        self.encoder = CropBackboneWrapper(
            backbone_name=backbone_name,
            pretrained=pretrained,
            drop_path_rate=drop_path_rate,
            use_dummy_backbone=use_dummy_backbone,
            grad_checkpoint=grad_checkpoint,
        )
        vis_dim = self.encoder.out_dim

        self.geo_mlp = nn.Sequential(
            nn.Linear(8, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )

        self.fusion = nn.Sequential(
            nn.Linear(vis_dim * 2 + 128, self.feat_dim),
            nn.LayerNorm(self.feat_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.feat_dim, self.feat_dim),
        )

        if self.use_graph_bank:
            self.spatial_graph: Optional[SpatialProposalGraphBlock] = SpatialProposalGraphBlock(
                feat_dim=self.feat_dim,
                attn_dim=spatial_attn_dim,
                num_heads=num_heads,
                dropout=min(0.20, dropout),
            )
            self.graph_bank: Optional[MultiPrototypeGraphBankV2] = MultiPrototypeGraphBankV2(
                feat_dim=self.feat_dim,
                graph_spec=graph_spec,
                num_prototypes=num_prototypes,
                proj_dim=proj_dim,
                gnn_dim=gnn_dim,
                num_heads=num_heads,
                gnn_layers=gnn_layers,
                ema_momentum=ema_momentum,
                proto_temp=proto_temp,
                proto_score_temp=proto_score_temp,
                dropout=dropout,
            )
            self.plain_head: Optional[PlainClassifierHead] = None
        else:
            self.spatial_graph = None
            self.graph_bank = None
            self.plain_head = PlainClassifierHead(
                feat_dim=self.feat_dim,
                num_classes=self.num_classes,
                dropout=dropout,
            )

    def extract_fused_features(
        self,
        crops: torch.Tensor,
        global_imgs: torch.Tensor,
        crop_img_idx: torch.Tensor,
        geo_feats: torch.Tensor,
    ) -> torch.Tensor:
        if crops.size(0) == 0:
            return crops.new_zeros((0, self.feat_dim))
        f_crop = self.encoder(crops)
        f_global_all = self.encoder(global_imgs)
        f_global = f_global_all[crop_img_idx]
        f_geo = self.geo_mlp(geo_feats)
        return self.fusion(torch.cat([f_crop, f_global, f_geo], dim=-1))

    def apply_spatial_and_classify(
        self,
        h: torch.Tensor,
        boxes_norm: Optional[torch.Tensor],
        crop_img_idx: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Run optional intra-image SpatialProposalGraph then active head (GraphBank v2 or PlainHead)."""
        if self.spatial_graph is not None:
            h_ctx = self.spatial_graph(h, boxes_norm=boxes_norm, crop_img_idx=crop_img_idx)
        else:
            h_ctx = h
        head = self.graph_bank if self.graph_bank is not None else self.plain_head
        assert head is not None
        return head(h_ctx, base_logits=None)

    def compute_head_losses(
        self,
        logits: torch.Tensor,
        aux: Dict[str, Any],
        targets: torch.Tensor,
        **kwargs: Any,
    ) -> Dict[str, torch.Tensor]:
        if self.graph_bank is not None:
            return self.graph_bank.compute_losses(logits, aux, targets, **kwargs)
        assert self.plain_head is not None
        filtered = {
            k: v for k, v in kwargs.items() if k not in {"comp_loss_weight", "comp_pos_weight"}
        }
        res = self.plain_head.compute_losses(logits, aux, targets, **filtered)
        res.setdefault("loss_comp", logits.new_zeros(()))
        return res

    @torch.no_grad()
    def update_ema(self, z: torch.Tensor, targets: torch.Tensor) -> None:
        if self.graph_bank is not None:
            self.graph_bank.update_ema(z, targets)

    def forward(
        self,
        crops: torch.Tensor,
        global_imgs: torch.Tensor,
        crop_img_idx: torch.Tensor,
        geo_feats: torch.Tensor,
        boxes_norm: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        h = self.extract_fused_features(crops, global_imgs, crop_img_idx, geo_feats)
        return self.apply_spatial_and_classify(h, boxes_norm=boxes_norm, crop_img_idx=crop_img_idx)
