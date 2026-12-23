"""Independent High-Res Medical Crop + Global Chest Context + Geometry + MultiPrototypeGraphBank."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

from models.graph_bank import CooccurrenceGraphSpec, MultiPrototypeGraphBank


def compute_geo_features(boxes_xyxy: torch.Tensor, img_w: float, img_h: float) -> torch.Tensor:
    """Compute 8D anatomical geometry vector for each box without using detector confidence."""
    if boxes_xyxy.numel() == 0:
        return torch.zeros((0, 8), dtype=torch.float32)

    w_safe = max(1.0, float(img_w))
    h_safe = max(1.0, float(img_h))

    x1 = boxes_xyxy[:, 0].clamp(0.0, w_safe)
    y1 = boxes_xyxy[:, 1].clamp(0.0, h_safe)
    x2 = boxes_xyxy[:, 2].clamp(0.0, w_safe)
    y2 = boxes_xyxy[:, 3].clamp(0.0, h_safe)

    bw = (x2 - x1).clamp(min=1.0)
    bh = (y2 - y1).clamp(min=1.0)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    cx_n = cx / w_safe
    cy_n = cy / h_safe
    w_n = bw / w_safe
    h_n = bh / h_safe
    area_n = (bw * bh) / (w_safe * h_safe)
    log_aspect = torch.log(bw / bh).clamp(-3.0, 3.0)
    min_x_edge = torch.minimum(cx, w_safe - cx) / w_safe
    min_y_edge = torch.minimum(cy, h_safe - cy) / h_safe

    return torch.stack([cx_n, cy_n, w_n, h_n, area_n, log_aspect, min_x_edge, min_y_edge], dim=-1)


def crop_boxes_from_pil(
    img_pil: Image.Image,
    boxes_xyxy: Sequence[Sequence[float]] | torch.Tensor,
    context_scale: float = 1.35,
    crop_size: int = 224,
    global_size: int = 224,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Crop context-expanded lesion regions + whole chest image + 8D anatomical geometry.

    Returns raw [0, 1] float tensors so each backbone applies its own normalization cleanly.
    """
    rgb_img = img_pil.convert("RGB")
    img_w, img_h = rgb_img.size

    global_resized = rgb_img.resize((global_size, global_size), Image.BILINEAR)
    global_tensor = TF.to_tensor(global_resized)  # (3, G, G)

    if isinstance(boxes_xyxy, torch.Tensor):
        boxes_t = boxes_xyxy.detach().cpu().to(dtype=torch.float32)
    else:
        boxes_t = (
            torch.tensor(boxes_xyxy, dtype=torch.float32)
            if len(boxes_xyxy) > 0
            else torch.zeros((0, 4), dtype=torch.float32)
        )

    if boxes_t.size(0) == 0:
        return (
            torch.zeros((0, 3, crop_size, crop_size), dtype=torch.float32),
            global_tensor,
            torch.zeros((0, 8), dtype=torch.float32),
        )

    geo_t = compute_geo_features(boxes_t, float(img_w), float(img_h))
    crops: list[torch.Tensor] = []

    for row in boxes_t.tolist():
        x1, y1, x2, y2 = row
        bw = max(4.0, x2 - x1)
        bh = max(4.0, y2 - y1)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)

        half_w = 0.5 * bw * context_scale
        half_h = 0.5 * bh * context_scale
        crop_box = (
            int(math.floor(cx - half_w)),
            int(math.floor(cy - half_h)),
            int(math.ceil(cx + half_w)),
            int(math.ceil(cy + half_h)),
        )
        # Ensure at least 2x2 valid crop box
        if crop_box[2] <= crop_box[0] + 1:
            crop_box = (crop_box[0], crop_box[1], crop_box[0] + 2, crop_box[3])
        if crop_box[3] <= crop_box[1] + 1:
            crop_box = (crop_box[0], crop_box[1], crop_box[2], crop_box[1] + 2)

        patch = rgb_img.crop(crop_box).resize((crop_size, crop_size), Image.BILINEAR)
        crops.append(TF.to_tensor(patch))

    return torch.stack(crops, dim=0), global_tensor, geo_t


class CropBackboneWrapper(nn.Module):
    """Unified wrapper supporting `timm`, `torchxrayvision` (`xrv_densenet121`), and `dummy`."""

    def __init__(
        self,
        backbone_name: str = "convnext_small.fb_in22k_ft_in1k",
        pretrained: bool = True,
        drop_path_rate: float = 0.2,
        use_dummy_backbone: bool = False,
        grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.backbone_name = "dummy" if use_dummy_backbone else str(backbone_name)

        self.register_buffer(
            "imagenet_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
        )

        if self.backbone_name == "dummy":
            self.mode = "dummy"
            self.net = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.GELU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.out_dim = 128
        elif self.backbone_name == "xrv_densenet121":
            import torchxrayvision as xrv  # type: ignore

            self.mode = "xrv"
            self.net = xrv.models.DenseNet(weights="densenet121-res224-all" if pretrained else None)
            self.out_dim = int(self.net.classifier.in_features)
        else:
            import timm  # type: ignore

            self.mode = "timm"
            self.net = timm.create_model(
                self.backbone_name,
                pretrained=pretrained,
                num_classes=0,
                drop_path_rate=drop_path_rate,
            )
            if grad_checkpoint and hasattr(self.net, "set_grad_checkpointing"):
                self.net.set_grad_checkpointing(True)
            self.out_dim = int(self.net.num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode `[0, 1]` float RGB tensor `(N, 3, H, W)` into `(N, out_dim)`."""
        if x.size(0) == 0:
            return x.new_zeros((0, self.out_dim))

        if self.mode == "dummy":
            return self.net(x).flatten(1)

        if self.mode == "xrv":
            x_gray = x.mean(dim=1, keepdim=True)
            if x_gray.shape[-2:] != (224, 224):
                x_gray = F.interpolate(x_gray, size=(224, 224), mode="bilinear", align_corners=False)
            x_xrv = (x_gray * 2.0 - 1.0) * 1024.0
            feats = self.net.features(x_xrv)
            feats = F.relu(feats, inplace=False)
            return F.adaptive_avg_pool2d(feats, (1, 1)).flatten(1)

        x_norm = (x - self.imagenet_mean.to(dtype=x.dtype)) / self.imagenet_std.to(dtype=x.dtype)
        return self.net(x_norm)


class PlainClassifierHead(nn.Module):
    """Fair no-GraphBank ablation head using an MLP classifier and matching focal/bg losses."""

    def __init__(self, feat_dim: int, num_classes: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, self.num_classes + 1),
        )

    def forward(
        self,
        h: torch.Tensor,
        base_logits: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Predict disease logits and background logit directly without GraphBank."""
        del base_logits
        if h.size(0) == 0:
            zero_c = h.new_zeros((0, self.num_classes))
            zero_bg = h.new_zeros((0,))
            return zero_c, {"z": h, "bg_logit": zero_bg, "delta_logits": zero_c}

        out = self.head(h)
        disease_logits = out[:, : self.num_classes]
        bg_logit = out[:, self.num_classes]
        return disease_logits, {
            "z": h,
            "bg_logit": bg_logit,
            "delta_logits": disease_logits,
        }

    def compute_losses(
        self,
        refined_logits: torch.Tensor,
        aux: Dict[str, Any],
        targets: torch.Tensor,
        contrastive_weight: float = 0.15,
        diversity_weight: float = 0.02,
        focal_gamma: float = 1.5,
        delta_reg_weight: float = 0.0,
        bg_loss_weight: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """Compute multi-label Focal BCE + background BCE matching GraphBank's classification losses."""
        del contrastive_weight, diversity_weight, delta_reg_weight
        zero = refined_logits.new_zeros(())
        if refined_logits.size(0) == 0:
            return {
                "loss_total": zero,
                "loss_cls": zero,
                "loss_con": zero,
                "loss_div": zero,
                "loss_bg": zero,
            }

        targets_f = targets.to(dtype=refined_logits.dtype)
        bce = F.binary_cross_entropy_with_logits(refined_logits, targets_f, reduction="none")
        probs = torch.sigmoid(refined_logits)
        pt = targets_f * probs + (1.0 - targets_f) * (1.0 - probs)
        focal_factor = (1.0 - pt).clamp(min=0.0, max=1.0) ** focal_gamma
        loss_cls = (focal_factor * bce).mean()

        bg_logit = aux.get("bg_logit")
        if bg_loss_weight > 0.0 and bg_logit is not None:
            is_bg = (targets_f.sum(dim=-1) < 0.5).to(dtype=refined_logits.dtype)
            loss_bg = F.binary_cross_entropy_with_logits(bg_logit, is_bg)
        else:
            loss_bg = zero

        loss_total = loss_cls + bg_loss_weight * loss_bg
        return {
            "loss_total": loss_total,
            "loss_cls": loss_cls,
            "loss_con": zero,
            "loss_div": zero,
            "loss_bg": loss_bg,
        }

    @torch.no_grad()
    def update_ema(self, z: torch.Tensor, targets: torch.Tensor) -> None:
        """No-op for PlainClassifierHead (no EMA prototypes)."""
        del z, targets


class CropGraphClassifier(nn.Module):
    """Independent medical Crop + Global Chest Context + Geometry + MultiPrototypeGraphBank."""

    def __init__(
        self,
        graph_spec: CooccurrenceGraphSpec,
        backbone_name: str = "convnext_small.fb_in22k_ft_in1k",
        pretrained: bool = True,
        feat_dim: int = 512,
        num_prototypes: int = 5,
        proj_dim: int = 256,
        gnn_dim: int = 128,
        num_heads: int = 4,
        gnn_layers: int = 2,
        ema_momentum: float = 0.99,
        proto_temp: float = 0.10,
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
            self.graph_bank: Optional[MultiPrototypeGraphBank] = MultiPrototypeGraphBank(
                feat_dim=self.feat_dim,
                graph_spec=graph_spec,
                num_prototypes=num_prototypes,
                proj_dim=proj_dim,
                gnn_dim=gnn_dim,
                num_heads=num_heads,
                gnn_layers=gnn_layers,
                ema_momentum=ema_momentum,
                proto_temp=proto_temp,
                init_gate=0.25,
                dropout=dropout,
                standalone=True,
            )
            self.plain_head: Optional[PlainClassifierHead] = None
        else:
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
        """Encode crop + global chest context + anatomical geometry into `(M, feat_dim)`."""
        if crops.size(0) == 0:
            return crops.new_zeros((0, self.feat_dim))

        f_crop = self.encoder(crops)
        f_global_all = self.encoder(global_imgs)
        f_global = f_global_all[crop_img_idx]
        f_geo = self.geo_mlp(geo_feats)
        combined = torch.cat([f_crop, f_global, f_geo], dim=-1)
        return self.fusion(combined)

    def classify_fused(self, h: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Run GraphBank or PlainClassifierHead on fused crop representations `h`."""
        head = self.graph_bank if self.graph_bank is not None else self.plain_head
        assert head is not None
        return head(h, base_logits=None)

    def compute_head_losses(
        self,
        logits: torch.Tensor,
        aux: Dict[str, Any],
        targets: torch.Tensor,
        **kwargs: Any,
    ) -> Dict[str, torch.Tensor]:
        """Dispatch loss computation cleanly to GraphBank or PlainClassifierHead."""
        head = self.graph_bank if self.graph_bank is not None else self.plain_head
        assert head is not None
        return head.compute_losses(logits, aux, targets, **kwargs)

    @torch.no_grad()
    def update_ema(self, z: torch.Tensor, targets: torch.Tensor) -> None:
        """Update EMA prototypes when GraphBank is active."""
        if self.graph_bank is not None:
            self.graph_bank.update_ema(z, targets)

    def forward(
        self,
        crops: torch.Tensor,
        global_imgs: torch.Tensor,
        crop_img_idx: torch.Tensor,
        geo_feats: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Run independent lesion classification + background prediction through the active head."""
        h = self.extract_fused_features(crops, global_imgs, crop_img_idx, geo_feats)
        return self.classify_fused(h)
