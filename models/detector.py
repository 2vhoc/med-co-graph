"""Faster R-CNN ResNet50-FPN v2 wrapper with Hierarchical Hybrid Network Bank."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou

from .network_bank import NetworkBank


class BankFastRCNNPredictor(nn.Module):
    """Keeps bbox_pred untouched on raw `h` and feeds `h' = h + alpha * f(h, B)` to cls_score."""

    def __init__(self, in_channels: int, num_classes: int, bank: NetworkBank) -> None:
        super().__init__()
        self.bank = bank
        self.cls_score = nn.Linear(in_channels, num_classes)
        self.bbox_pred = nn.Linear(in_channels, num_classes * 4)

        nn.init.normal_(self.cls_score.weight, std=0.01)
        nn.init.constant_(self.cls_score.bias, 0.0)
        nn.init.normal_(self.bbox_pred.weight, std=0.001)
        nn.init.constant_(self.bbox_pred.bias, 0.0)
        self.last_cache: Dict[str, Any] = {}

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.dim() == 4:
            x = torch.flatten(x, start_dim=1)
        h = x
        h_refined, meta = self.bank(h)
        scores = self.cls_score(h_refined)
        bbox_deltas = self.bbox_pred(h)

        if self.training:
            self.last_cache = {"meta": meta}
        return scores, bbox_deltas

    def classify_from_hidden(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        h_refined, meta = self.bank(h)
        logits = self.cls_score(h_refined)
        return logits, h_refined, meta


class XRayNetBankDetector(nn.Module):
    """Unified detector supporting `baseline` and `bank` modes on ResNet50-FPN v2."""

    def __init__(
        self,
        num_classes: int,
        mode: str = "bank",
        pretrained_backbone: bool = True,
        trainable_backbone_layers: int = 3,
        min_size: int = 512,
        max_size: int = 800,
        bank_cfg: Optional[dict] = None,
        score_thresh: float = 0.05,
        nms_thresh: float = 0.5,
        detections_per_img: int = 100,
    ) -> None:
        super().__init__()
        if mode not in {"baseline", "bank"}:
            raise ValueError(f"Unsupported detector mode: {mode!r}")
        self.mode = mode
        self.num_classes = num_classes

        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained_backbone else None
        self.model = fasterrcnn_resnet50_fpn_v2(
            weights=weights,
            trainable_backbone_layers=trainable_backbone_layers,
            min_size=min_size,
            max_size=max_size,
            box_score_thresh=score_thresh,
            box_nms_thresh=nms_thresh,
            box_detections_per_img=detections_per_img,
        )

        in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        if mode == "baseline":
            self.model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
            self.bank: Optional[NetworkBank] = None
        else:
            bcfg = bank_cfg or {}
            self.bank = NetworkBank(
                feat_dim=in_features,
                num_classes=num_classes,
                num_sub_vectors=int(bcfg.get("num_sub_vectors", 4)),
                proj_dim=int(bcfg.get("proj_dim", 256)),
                num_heads=int(bcfg.get("num_heads", 4)),
                ema_momentum=float(bcfg.get("ema_momentum", 0.99)),
                alpha=float(bcfg.get("alpha", 0.20)),
                include_background=bool(bcfg.get("include_background", True)),
            )
            self.model.roi_heads.box_predictor = BankFastRCNNPredictor(
                in_channels=in_features,
                num_classes=num_classes,
                bank=self.bank,
            )

        self._roi_sample_cache: Dict[str, torch.Tensor] = {}
        self._install_roi_sampler_hook()

    def _install_roi_sampler_hook(self) -> None:
        orig_select = self.model.roi_heads.select_training_samples
        cache = self._roi_sample_cache

        def wrapped_select(proposals: List[torch.Tensor], targets: List[Dict[str, torch.Tensor]]):
            sampled_props, matched_idxs, labels, reg_targets = orig_select(proposals, targets)
            ious_list = []
            for props_b, tgt_b in zip(sampled_props, targets):
                if tgt_b["boxes"].numel() == 0:
                    ious_list.append(torch.zeros((props_b.size(0),), device=props_b.device))
                else:
                    ious_list.append(box_iou(props_b, tgt_b["boxes"]).max(dim=1).values)
            cache["labels"] = torch.cat(labels, dim=0)
            cache["max_ious"] = torch.cat(ious_list, dim=0)
            return sampled_props, matched_idxs, labels, reg_targets

        self.model.roi_heads.select_training_samples = wrapped_select  # type: ignore[method-assign]

    def set_regression_trainable(self, trainable: bool) -> None:
        for p in self.model.roi_heads.box_predictor.bbox_pred.parameters():
            p.requires_grad = trainable

    def prepare_stage2_grpo(self) -> None:
        """Freeze Backbone, RPN, box_head, bbox_pred, and Bank vectors; update f(h,B) + cls_score."""
        for p in self.model.parameters():
            p.requires_grad = False

        if self.mode == "bank":
            predictor: BankFastRCNNPredictor = self.model.roi_heads.box_predictor  # type: ignore[assignment]
            for mod in (predictor.cls_score, predictor.bank.proj_in, predictor.bank.cross_attn, predictor.bank.proj_out):
                for p in mod.parameters():
                    p.requires_grad = True
            predictor.bank.sub_bank.requires_grad = False
        else:
            for p in self.model.roi_heads.box_predictor.cls_score.parameters():
                p.requires_grad = True

    def forward(
        self,
        images: List[torch.Tensor],
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
        contrastive_weight: float = 0.5,
        fg_iou_threshold: float = 0.65,
        bg_iou_threshold: float = 0.30,
        contrastive_temp: float = 0.1,
        update_ema: bool = True,
    ):
        if not self.training:
            return self.model(images)

        self._roi_sample_cache.clear()
        if self.mode == "bank":
            self.model.roi_heads.box_predictor.last_cache.clear()

        loss_dict = self.model(images, targets)

        if self.mode == "bank" and self.bank is not None:
            pred_cache = self.model.roi_heads.box_predictor.last_cache
            if pred_cache and "labels" in self._roi_sample_cache:
                z = pred_cache["meta"]["z"]
                labels = self._roi_sample_cache["labels"]
                max_ious = self._roi_sample_cache["max_ious"]
                if update_ema:
                    self.bank.update_ema(
                        z=z,
                        labels=labels,
                        max_ious=max_ious,
                        fg_iou_threshold=fg_iou_threshold,
                        bg_iou_threshold=bg_iou_threshold,
                    )
                loss_con = self.bank.compute_contrastive_loss(
                    z=z,
                    labels=labels,
                    max_ious=max_ious,
                    fg_iou_threshold=fg_iou_threshold,
                    bg_iou_threshold=bg_iou_threshold,
                    contrastive_temp=contrastive_temp,
                )
                loss_dict["loss_contrastive"] = contrastive_weight * loss_con
                loss_dict["_alpha_mean"] = pred_cache["meta"]["alpha"].mean().detach()
            pred_cache.clear()
        self._roi_sample_cache.clear()
        return loss_dict

    @torch.no_grad()
    def extract_candidate_rois(
        self,
        images: List[torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
        max_per_image: int = 64,
        iou_match_threshold: float = 0.5,
        bg_iou_upper: float = 0.35,
    ) -> Dict[str, torch.Tensor]:
        was_training = self.model.training
        self.model.eval()

        images_t, targets_t = self.model.transform(images, targets)
        features = self.model.backbone(images_t.tensors)
        proposals, _ = self.model.rpn(images_t, features, targets_t)

        selected_proposals: List[torch.Tensor] = []
        gt_labels_all: List[torch.Tensor] = []
        max_ious_all: List[torch.Tensor] = []

        for props_b, tgt_b in zip(proposals, targets_t):
            gt_boxes = tgt_b["boxes"]
            gt_labels = tgt_b["labels"]
            if gt_boxes.numel() > 0:
                pool = torch.cat([gt_boxes, props_b], dim=0)
                iou_mat = box_iou(pool, gt_boxes)
                max_iou, matched_idx = iou_mat.max(dim=1)
                roi_gt = torch.where(
                    max_iou >= iou_match_threshold,
                    gt_labels[matched_idx],
                    torch.zeros_like(matched_idx),
                )
                fg_idx = torch.nonzero(roi_gt > 0, as_tuple=False).squeeze(-1)
                bg_idx = torch.nonzero((roi_gt == 0) & (max_iou <= bg_iou_upper), as_tuple=False).squeeze(-1)
            else:
                pool = props_b
                max_iou = torch.zeros((pool.size(0),), device=pool.device)
                roi_gt = torch.zeros((pool.size(0),), dtype=torch.int64, device=pool.device)
                fg_idx = torch.empty((0,), dtype=torch.long, device=pool.device)
                bg_idx = torch.arange(pool.size(0), device=pool.device)

            n_fg = min(fg_idx.numel(), max_per_image // 2)
            if fg_idx.numel() > n_fg:
                fg_idx = fg_idx[torch.randperm(fg_idx.numel(), device=pool.device)[:n_fg]]

            n_bg = min(bg_idx.numel(), max_per_image - fg_idx.numel())
            if bg_idx.numel() > n_bg:
                bg_idx = bg_idx[torch.randperm(bg_idx.numel(), device=pool.device)[:n_bg]]

            keep_idx = torch.cat([fg_idx, bg_idx], dim=0)
            if keep_idx.numel() == 0:
                keep_idx = torch.arange(min(max_per_image, pool.size(0)), device=pool.device)

            selected_proposals.append(pool[keep_idx])
            gt_labels_all.append(roi_gt[keep_idx])
            max_ious_all.append(max_iou[keep_idx])

        pooled = self.model.roi_heads.box_roi_pool(features, selected_proposals, images_t.image_sizes)
        h = self.model.roi_heads.box_head(pooled)
        if h.dim() == 4:
            h = torch.flatten(h, start_dim=1)

        if was_training:
            self.model.train()

        return {
            "h": h.detach(),
            "gt_labels": torch.cat(gt_labels_all, dim=0).detach(),
            "max_ious": torch.cat(max_ious_all, dim=0).detach(),
        }

    def classify_from_roi_features(
        self, h: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        if self.mode == "bank":
            predictor: BankFastRCNNPredictor = self.model.roi_heads.box_predictor  # type: ignore[assignment]
            return predictor.classify_from_hidden(h)
        logits = self.model.roi_heads.box_predictor.cls_score(h)
        empty_sim = torch.zeros((h.size(0), self.num_classes), device=h.device, dtype=logits.dtype)
        return logits, h, {
            "z": F.normalize(h, dim=-1),
            "alpha": torch.zeros(h.size(0), device=h.device),
            "class_max_sim": empty_sim,
        }


def build_detector(cfg: dict, num_classes: int, mode_override: Optional[str] = None) -> XRayNetBankDetector:
    mcfg = cfg["model"]
    dcfg = cfg["data"]
    ecfg = cfg["eval"]
    mode = mode_override or cfg["stage1"].get("mode", "bank")
    return XRayNetBankDetector(
        num_classes=num_classes,
        mode=mode,
        pretrained_backbone=bool(mcfg.get("pretrained_backbone", True)),
        trainable_backbone_layers=int(mcfg.get("trainable_backbone_layers", 3)),
        min_size=int(dcfg.get("image_min_size", 512)),
        max_size=int(dcfg.get("image_max_size", 800)),
        bank_cfg=mcfg.get("bank", {}),
        score_thresh=float(ecfg.get("score_threshold", 0.05)),
        nms_thresh=float(ecfg.get("nms_iou_threshold", 0.5)),
        detections_per_img=int(ecfg.get("max_detections", 100)),
    )
