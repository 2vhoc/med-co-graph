"""YOLO26m + Region-level Multi-Prototype GraphBank Detector."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import MultiScaleRoIAlign, batched_nms, box_iou

from models.graph_bank import CooccurrenceGraphSpec, MultiPrototypeGraphBank


def _xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(dim=-1)
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    return torch.stack([x1, y1, x2, y2], dim=-1)


def letterbox_batch(
    images: Sequence[torch.Tensor],
    img_size: int = 640,
    pad_value: float = 0.0,
) -> Tuple[torch.Tensor, List[Dict[str, float]]]:
    """Resize and letterbox-pad variable-sized (3, H, W) tensors to (B, 3, img_size, img_size)."""
    if len(images) == 0:
        raise ValueError("Empty image batch")
    device = images[0].device
    dtype = images[0].dtype
    batch = torch.full((len(images), 3, img_size, img_size), pad_value, device=device, dtype=dtype)
    metas: List[Dict[str, float]] = []

    for i, img in enumerate(images):
        _, h, w = img.shape
        if h == img_size and w == img_size:
            batch[i] = img
            metas.append(
                {
                    "orig_w": float(w),
                    "orig_h": float(h),
                    "scale": 1.0,
                    "pad_x": 0.0,
                    "pad_y": 0.0,
                }
            )
            continue

        scale = min(img_size / float(h), img_size / float(w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = F.interpolate(img.unsqueeze(0), size=(new_h, new_w), mode="bilinear", align_corners=False).squeeze(0)

        pad_x = (img_size - new_w) // 2
        pad_y = (img_size - new_h) // 2
        batch[i, :, pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
        metas.append(
            {
                "orig_w": float(w),
                "orig_h": float(h),
                "scale": float(scale),
                "pad_x": float(pad_x),
                "pad_y": float(pad_y),
            }
        )
    return batch, metas


def scale_boxes_to_letterbox(boxes: torch.Tensor, meta: Dict[str, float]) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes
    out = boxes.clone()
    s = meta["scale"]
    out[:, [0, 2]] = out[:, [0, 2]] * s + meta["pad_x"]
    out[:, [1, 3]] = out[:, [1, 3]] * s + meta["pad_y"]
    return out


def unscale_boxes_from_letterbox(boxes: torch.Tensor, meta: Dict[str, float]) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes
    out = boxes.clone()
    s = meta["scale"]
    out[:, [0, 2]] = ((out[:, [0, 2]] - meta["pad_x"]) / s).clamp(0.0, meta["orig_w"])
    out[:, [1, 3]] = ((out[:, [1, 3]] - meta["pad_y"]) / s).clamp(0.0, meta["orig_h"])
    return out


class MultiScaleFPNRoIExtractor(nn.Module):
    """Aligns multi-scale YOLO FPN feature maps [P3, P4, P5] onto candidate lesion boxes."""

    def __init__(
        self,
        in_channels_list: Sequence[int],
        fpn_dim: int = 256,
        feat_dim: int = 512,
        output_size: int = 7,
    ) -> None:
        super().__init__()
        if len(in_channels_list) != 3:
            raise ValueError(f"Expected 3 FPN levels (P3, P4, P5), got {len(in_channels_list)}")
        self.proj_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(c_in, fpn_dim, kernel_size=1, bias=False),
                    nn.GroupNorm(num_groups=min(32, fpn_dim), num_channels=fpn_dim),
                    nn.SiLU(inplace=True),
                )
                for c_in in in_channels_list
            ]
        )
        self.roi_align = MultiScaleRoIAlign(
            featmap_names=["p3", "p4", "p5"],
            output_size=output_size,
            sampling_ratio=2,
        )
        self.head = nn.Sequential(
            nn.Linear(fpn_dim * 2, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.GELU(),
            nn.Linear(feat_dim, feat_dim),
            nn.LayerNorm(feat_dim),
        )

    def forward(
        self,
        fpn_feats: Sequence[torch.Tensor],
        boxes_list: List[torch.Tensor],
        image_shapes: List[Tuple[int, int]],
    ) -> torch.Tensor:
        if sum(b.size(0) for b in boxes_list) == 0:
            device = fpn_feats[0].device
            return torch.zeros((0, self.head[-1].normalized_shape[0]), device=device, dtype=fpn_feats[0].dtype)

        fmap_dict = {
            "p3": self.proj_convs[0](fpn_feats[0]),
            "p4": self.proj_convs[1](fpn_feats[1]),
            "p5": self.proj_convs[2](fpn_feats[2]),
        }
        pooled = self.roi_align(fmap_dict, boxes_list, image_shapes)  # (N_roi, fpn_dim, 7, 7)
        avg_p = F.adaptive_avg_pool2d(pooled, 1).flatten(1)
        max_p = F.adaptive_max_pool2d(pooled, 1).flatten(1)
        return self.head(torch.cat([avg_p, max_p], dim=-1))


class DummyYOLOBackbone(nn.Module):
    """Lightweight mock backbone + detector for fast CPU unit tests without ultralytics."""

    def __init__(self, num_classes: int, fpn_channels: Tuple[int, int, int] = (32, 64, 96)) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.fpn_channels = fpn_channels
        c3, c4, c5 = fpn_channels
        self.stem = nn.Sequential(nn.Conv2d(3, c3, 3, stride=2, padding=1), nn.ReLU(inplace=True))
        self.p3 = nn.Sequential(nn.Conv2d(c3, c3, 3, stride=4, padding=1), nn.ReLU(inplace=True))
        self.p4 = nn.Sequential(nn.Conv2d(c3, c4, 3, stride=2, padding=1), nn.ReLU(inplace=True))
        self.p5 = nn.Sequential(nn.Conv2d(c4, c5, 3, stride=2, padding=1), nn.ReLU(inplace=True))
        self.cls_conv = nn.Conv2d(c3, 4 + num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        s = self.stem(x)
        f3 = self.p3(s)
        f4 = self.p4(f3)
        f5 = self.p5(f4)

        b, _, h_in, w_in = x.shape
        raw = self.cls_conv(f3)  # (B, 4+C, Hf, Wf)
        _, _, hf, wf = raw.shape
        gy, gx = torch.meshgrid(
            torch.arange(hf, device=x.device, dtype=x.dtype),
            torch.arange(wf, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        stride_x = float(w_in) / float(wf)
        stride_y = float(h_in) / float(hf)
        cx = ((gx + 0.5) * stride_x).reshape(1, -1).expand(b, -1)
        cy = ((gy + 0.5) * stride_y).reshape(1, -1).expand(b, -1)
        bw = torch.full_like(cx, max(16.0, stride_x * 4.0))
        bh = torch.full_like(cy, max(16.0, stride_y * 4.0))
        boxes_xywh = torch.stack([cx, cy, bw, bh], dim=1)  # (B, 4, N)
        cls_probs = torch.sigmoid(raw[:, 4:, :, :].reshape(b, self.num_classes, -1))
        preds = torch.cat([boxes_xywh, cls_probs], dim=1)
        return [f3, f4, f5], preds


class YOLO26GraphDetector(nn.Module):
    """Wraps YOLO26m (or DummyYOLOBackbone) with RoIAlign + MultiPrototypeGraphBank."""

    def __init__(
        self,
        num_classes: int,
        graph_spec: CooccurrenceGraphSpec,
        weights_path: str = "yolo26m.pt",
        img_size: int = 640,
        feat_dim: int = 512,
        fpn_dim: int = 256,
        num_prototypes: int = 5,
        proj_dim: int = 256,
        gnn_dim: int = 128,
        num_heads: int = 4,
        gnn_layers: int = 2,
        ema_momentum: float = 0.99,
        proto_temp: float = 0.10,
        init_gate: float = 0.25,
        dropout: float = 0.20,
        freeze_yolo: bool = True,
        max_proposals_per_img: int = 150,
        proposal_conf_thresh: float = 0.01,
        use_dummy_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.graph_spec = graph_spec
        self.img_size = int(img_size)
        self.freeze_yolo = bool(freeze_yolo)
        self.max_proposals_per_img = int(max_proposals_per_img)
        self.proposal_conf_thresh = float(proposal_conf_thresh)
        self.use_dummy_backbone = bool(use_dummy_backbone)

        self._cached_fpn: Optional[List[torch.Tensor]] = None
        self._hook_handle = None

        if self.use_dummy_backbone:
            self.yolo_model = DummyYOLOBackbone(num_classes=self.num_classes)
            fpn_channels = list(self.yolo_model.fpn_channels)
            self.yolo_nc = self.num_classes
        else:
            from ultralytics import YOLO

            yolo_wrapper = YOLO(weights_path)
            self.yolo_model = yolo_wrapper.model
            detect_head = self.yolo_model.model[-1]
            self.yolo_nc = int(getattr(detect_head, "nc", self.num_classes))

            def _capture_fpn_hook(_module: nn.Module, inputs: Tuple[Any, ...]) -> None:
                feats = inputs[0]
                if isinstance(feats, (list, tuple)):
                    self._cached_fpn = [f for f in feats[:3]]

            self._hook_handle = detect_head.register_forward_pre_hook(_capture_fpn_hook)
            with torch.no_grad():
                was_train = self.yolo_model.training
                self.yolo_model.eval()
                dummy = torch.zeros(1, 3, 64, 64)
                _ = self.yolo_model(dummy)
                if self._cached_fpn is None or len(self._cached_fpn) < 3:
                    raise RuntimeError("Failed to capture 3 FPN levels [P3, P4, P5] from YOLO26m Detect head")
                fpn_channels = [int(f.shape[1]) for f in self._cached_fpn[:3]]
                self._cached_fpn = None
                if was_train:
                    self.yolo_model.train()

        if self.freeze_yolo:
            for p in self.yolo_model.parameters():
                p.requires_grad = False
            self.yolo_model.eval()

        self.roi_extractor = MultiScaleFPNRoIExtractor(
            in_channels_list=fpn_channels,
            fpn_dim=fpn_dim,
            feat_dim=feat_dim,
        )
        self.graph_bank = MultiPrototypeGraphBank(
            feat_dim=feat_dim,
            graph_spec=graph_spec,
            num_prototypes=num_prototypes,
            proj_dim=proj_dim,
            gnn_dim=gnn_dim,
            num_heads=num_heads,
            gnn_layers=gnn_layers,
            ema_momentum=ema_momentum,
            proto_temp=proto_temp,
            init_gate=init_gate,
            dropout=dropout,
        )

    def train(self, mode: bool = True) -> "YOLO26GraphDetector":
        super().train(mode)
        if self.freeze_yolo:
            self.yolo_model.eval()
        return self

    def _run_yolo_backbone(self, batch_imgs: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """Run YOLO backbone+neck+head and return (fpn_feats, boxes_per_img, base_logits_per_img)."""
        bsz, _, h_in, w_in = batch_imgs.shape
        if self.use_dummy_backbone:
            ctx = torch.no_grad() if self.freeze_yolo else torch.enable_grad()
            with ctx:
                fpn_feats, raw_preds = self.yolo_model(batch_imgs)
        else:
            self._cached_fpn = None
            ctx = torch.no_grad() if self.freeze_yolo else torch.enable_grad()
            with ctx:
                raw_out = self.yolo_model(batch_imgs)
            fpn_feats = self._cached_fpn
            if fpn_feats is None or len(fpn_feats) < 3:
                raise RuntimeError("YOLO26m forward hook did not capture [P3, P4, P5]")
            raw_preds = self._unwrap_yolo_output(raw_out)

        boxes_list, logits_list = self._parse_yolo_predictions(raw_preds, bsz, h_in, w_in)
        return fpn_feats, boxes_list, logits_list

    def _collect_3d_tensors(self, obj: Any, out: List[torch.Tensor]) -> None:
        if torch.is_tensor(obj):
            if obj.dim() == 3:
                out.append(obj)
            return
        if isinstance(obj, dict):
            for key in ("one2many", "one2one"):
                if key in obj:
                    self._collect_3d_tensors(obj[key], out)
            for key, val in obj.items():
                if key not in ("one2many", "one2one"):
                    self._collect_3d_tensors(val, out)
            return
        if isinstance(obj, (list, tuple)):
            for item in obj:
                self._collect_3d_tensors(item, out)

    def _unwrap_yolo_output(self, raw_out: Any) -> torch.Tensor:
        candidates: List[torch.Tensor] = []
        self._collect_3d_tensors(raw_out, candidates)
        if not candidates:
            raise TypeError(f"Unsupported YOLO output structure (no 3D tensor found): {type(raw_out)}")

        # Prefer raw multi-class dense predictions (B, 4+C, N) so co-occurring A+B logits stay intact
        for t in candidates:
            if t.shape[1] == 4 + self.num_classes and t.shape[2] > 6:
                return t
        for t in candidates:
            if t.shape[1] >= 5 and t.shape[2] > 6 and t.shape[-1] != 6:
                return t
        return candidates[0]

    def _parse_yolo_predictions(
        self,
        preds: torch.Tensor,
        bsz: int,
        h_in: int,
        w_in: int,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Parse (B, 4+nc, N) or (B, max_det, 6) into top-K candidate boxes & base_logits."""
        boxes_list: List[torch.Tensor] = []
        logits_list: List[torch.Tensor] = []

        # Case A: End-to-end postprocessed detections (B, M, 6) -> [x1, y1, x2, y2, conf, cls_id]
        if preds.dim() == 3 and preds.shape[-1] == 6:
            for b in range(bsz):
                det = preds[b]
                valid = det[:, 4] > 1e-4
                det = det[valid]
                if det.size(0) == 0:
                    boxes_list.append(preds.new_zeros((0, 4)))
                    logits_list.append(preds.new_zeros((0, self.num_classes)))
                    continue
                if det.size(0) > self.max_proposals_per_img:
                    topk = torch.topk(det[:, 4], self.max_proposals_per_img).indices
                    det = det[topk]

                boxes = det[:, :4].clone()
                boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0.0, float(w_in))
                boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0.0, float(h_in))

                base_logits = preds.new_full((det.size(0), self.num_classes), -3.0)
                cls_ids = det[:, 5].long()
                confs = det[:, 4].clamp(1e-4, 1.0 - 1e-4)
                if self.yolo_nc == self.num_classes:
                    in_range = (cls_ids >= 0) & (cls_ids < self.num_classes)
                    rows = torch.nonzero(in_range, as_tuple=False).squeeze(-1)
                    if rows.numel() > 0:
                        base_logits[rows, cls_ids[rows]] = torch.logit(confs[rows])
                else:
                    base_logits.zero_()

                boxes_list.append(boxes)
                logits_list.append(base_logits)
            return boxes_list, logits_list

        # Case B: Raw decoded predictions (B, 4 + nc, N_anchors) -> [cx, cy, w, h, p_1..p_nc]
        if preds.dim() == 3 and preds.shape[1] >= 5:
            nc_pred = preds.shape[1] - 4
            for b in range(bsz):
                p = preds[b].t()  # (N, 4 + nc)
                xyxy = _xywh_to_xyxy(p[:, :4])
                xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clamp(0.0, float(w_in))
                xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clamp(0.0, float(h_in))
                valid_area = ((xyxy[:, 2] - xyxy[:, 0]) > 2.0) & ((xyxy[:, 3] - xyxy[:, 1]) > 2.0)
                p = p[valid_area]
                xyxy = xyxy[valid_area]

                if xyxy.size(0) == 0:
                    boxes_list.append(preds.new_zeros((0, 4)))
                    logits_list.append(preds.new_zeros((0, self.num_classes)))
                    continue

                cls_probs = p[:, 4:]
                is_prob = bool((cls_probs.min() >= 0.0) and (cls_probs.max() <= 1.0))
                score_map = cls_probs if is_prob else torch.sigmoid(cls_probs)
                max_scores, best_cls = score_map.max(dim=-1)

                # Filter out pure-noise background anchors (keep top fallback only if empty)
                conf_mask = max_scores >= self.proposal_conf_thresh
                if conf_mask.any():
                    xyxy = xyxy[conf_mask]
                    cls_probs = cls_probs[conf_mask]
                    max_scores = max_scores[conf_mask]
                    best_cls = best_cls[conf_mask]
                else:
                    k_fb = min(16, xyxy.size(0))
                    top_idx = torch.topk(max_scores, k_fb).indices
                    xyxy = xyxy[top_idx]
                    cls_probs = cls_probs[top_idx]
                    max_scores = max_scores[top_idx]
                    best_cls = best_cls[top_idx]

                if xyxy.size(0) > self.max_proposals_per_img * 6:
                    top_idx = torch.topk(max_scores, self.max_proposals_per_img * 6).indices
                    xyxy = xyxy[top_idx]
                    cls_probs = cls_probs[top_idx]
                    max_scores = max_scores[top_idx]
                    best_cls = best_cls[top_idx]

                # Per-class NMS preserves overlapping boxes of different co-occurring diseases (A & B)
                keep = batched_nms(
                    xyxy,
                    max_scores,
                    best_cls,
                    iou_threshold=0.60,
                )[: self.max_proposals_per_img]
                xyxy = xyxy[keep]
                cls_probs = cls_probs[keep]

                if nc_pred == self.num_classes:
                    if is_prob:
                        base_logits = torch.logit(cls_probs.clamp(1e-4, 1.0 - 1e-4))
                    else:
                        base_logits = cls_probs
                else:
                    base_logits = preds.new_zeros((xyxy.size(0), self.num_classes))

                boxes_list.append(xyxy)
                logits_list.append(base_logits)
            return boxes_list, logits_list

        raise RuntimeError(f"Unexpected YOLO prediction tensor shape: {tuple(preds.shape)}")

    @torch.no_grad()
    def extract_gt_and_bg_features(
        self,
        images: Sequence[torch.Tensor],
        gt_boxes_list: Sequence[torch.Tensor],
        gt_labels_list: Sequence[torch.Tensor],
        bg_iou_thresh: float = 0.25,
    ) -> Dict[int, List[torch.Tensor]]:
        """Extract RoI features for K-Means warm-start of disease, background, and composite A+B nodes."""
        was_training = self.training
        self.eval()
        device = next(self.roi_extractor.parameters()).device
        batch_imgs, metas = letterbox_batch([im.to(device) for im in images], img_size=self.img_size)
        fpn_feats, prop_boxes, _ = self._run_yolo_backbone(batch_imgs)
        img_shapes = [(self.img_size, self.img_size)] * len(images)

        collected: Dict[int, List[torch.Tensor]] = {}
        roi_boxes: List[torch.Tensor] = []
        roi_node_sets: List[List[int]] = []

        for i in range(len(images)):
            gt_b = scale_boxes_to_letterbox(gt_boxes_list[i].to(device), metas[i])
            gt_l = gt_labels_list[i].to(device)  # 1-based from CocoXrayDataset -> convert to 0-based
            gt_l0 = gt_l - 1

            # GT disease boxes + check multi-label overlaps for composite nodes
            img_boxes: List[torch.Tensor] = []
            if gt_b.size(0) > 0:
                img_boxes.append(gt_b)
                ious_gg = box_iou(gt_b, gt_b)
                for g_idx in range(gt_b.size(0)):
                    active_cls = set(gt_l0[ious_gg[g_idx] >= 0.30].tolist())
                    active_cls.add(int(gt_l0[g_idx].item()))
                    nodes = [c for c in active_cls if 0 <= c < self.num_classes]
                    for m, (a, b_cls) in enumerate(self.graph_spec.composite_pairs):
                        if a in active_cls and b_cls in active_cls:
                            nodes.append(self.graph_spec.composite_offset + m)
                    roi_node_sets.append(nodes)

            # Hard background proposals (far from all GT boxes)
            pb = prop_boxes[i]
            if pb.size(0) > 0:
                if gt_b.size(0) > 0:
                    max_iou = box_iou(pb, gt_b).max(dim=-1).values
                    bg_mask = max_iou <= bg_iou_thresh
                else:
                    bg_mask = torch.ones(pb.size(0), device=device, dtype=torch.bool)
                bg_boxes = pb[bg_mask][:16]
                if bg_boxes.size(0) > 0 and self.graph_spec.bg_index is not None:
                    img_boxes.append(bg_boxes)
                    for _ in range(bg_boxes.size(0)):
                        roi_node_sets.append([self.graph_spec.bg_index])

            roi_boxes.append(torch.cat(img_boxes, dim=0) if img_boxes else torch.zeros((0, 4), device=device))

        feats = self.roi_extractor(fpn_feats, roi_boxes, img_shapes).detach().cpu()
        for idx, nodes in enumerate(roi_node_sets):
            vec = feats[idx]
            for n_id in nodes:
                collected.setdefault(n_id, []).append(vec)

        if was_training:
            self.train()
        return collected

    def _build_proposal_targets(
        self,
        prop_boxes: List[torch.Tensor],
        prop_logits: List[torch.Tensor],
        gt_boxes_list: Sequence[torch.Tensor],
        gt_labels_list: Sequence[torch.Tensor],
        metas: List[Dict[str, float]],
        fg_iou_thresh: float = 0.50,
    ) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Build 1-to-1 inference-matched multi-label targets on real YOLO proposals only."""
        device = prop_boxes[0].device
        roi_boxes: List[torch.Tensor] = []
        roi_base_logits: List[torch.Tensor] = []
        roi_targets: List[torch.Tensor] = []

        for i in range(len(prop_boxes)):
            pb = prop_boxes[i]
            pl = prop_logits[i]
            roi_boxes.append(pb)
            if pb.size(0) == 0:
                continue
            roi_base_logits.append(pl)

            gt_b = scale_boxes_to_letterbox(gt_boxes_list[i].to(device), metas[i])
            gt_l0 = gt_labels_list[i].to(device) - 1
            targets_i = torch.zeros((pb.size(0), self.num_classes), device=device, dtype=torch.float32)
            if gt_b.size(0) > 0:
                ious = box_iou(pb, gt_b)
                pos_pairs = ious >= fg_iou_thresh
                for g_idx in range(gt_b.size(0)):
                    cls_id = int(gt_l0[g_idx].item())
                    if 0 <= cls_id < self.num_classes:
                        targets_i[pos_pairs[:, g_idx], cls_id] = 1.0
            roi_targets.append(targets_i)

        cat_base = torch.cat(roi_base_logits, dim=0) if roi_base_logits else torch.zeros((0, self.num_classes), device=device)
        cat_targets = torch.cat(roi_targets, dim=0) if roi_targets else torch.zeros((0, self.num_classes), device=device)
        return roi_boxes, cat_base, cat_targets

    def _build_contrastive_rois_and_targets(
        self,
        prop_boxes: List[torch.Tensor],
        gt_boxes_list: Sequence[torch.Tensor],
        gt_labels_list: Sequence[torch.Tensor],
        metas: List[Dict[str, float]],
        fg_iou_thresh: float = 0.50,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """Build clean GT + matched FG + sampled hard-BG RoIs for prototype Contrastive + EMA."""
        device = prop_boxes[0].device
        roi_boxes: List[torch.Tensor] = []
        roi_targets: List[torch.Tensor] = []

        for i in range(len(prop_boxes)):
            gt_b = scale_boxes_to_letterbox(gt_boxes_list[i].to(device), metas[i])
            gt_l0 = gt_labels_list[i].to(device) - 1

            parts = [prop_boxes[i]]
            if gt_b.size(0) > 0:
                parts.append(gt_b)
            all_boxes = torch.cat(parts, dim=0)
            if all_boxes.size(0) == 0:
                roi_boxes.append(all_boxes)
                continue

            targets_i = torch.zeros((all_boxes.size(0), self.num_classes), device=device, dtype=torch.float32)
            if gt_b.size(0) > 0:
                ious = box_iou(all_boxes, gt_b)
                pos_pairs = ious >= fg_iou_thresh
                for g_idx in range(gt_b.size(0)):
                    cls_id = int(gt_l0[g_idx].item())
                    if 0 <= cls_id < self.num_classes:
                        targets_i[pos_pairs[:, g_idx], cls_id] = 1.0
                is_fg = targets_i.sum(dim=-1) > 0
                is_bg = (ious.max(dim=-1).values < 0.25) & (~is_fg)
                fg_idx = torch.nonzero(is_fg, as_tuple=False).squeeze(-1)
                bg_idx = torch.nonzero(is_bg, as_tuple=False).squeeze(-1)
                max_bg = max(8, 2 * int(fg_idx.numel()))
                if bg_idx.numel() > max_bg:
                    perm = torch.randperm(bg_idx.numel(), device=device)[:max_bg]
                    bg_idx = bg_idx[perm]
                keep_idx = torch.cat([fg_idx, bg_idx], dim=0)
            else:
                keep_idx = torch.arange(min(12, all_boxes.size(0)), device=device)

            if keep_idx.numel() == 0:
                roi_boxes.append(torch.zeros((0, 4), device=device))
                continue
            roi_boxes.append(all_boxes[keep_idx])
            roi_targets.append(targets_i[keep_idx])

        cat_targets = torch.cat(roi_targets, dim=0) if roi_targets else torch.zeros((0, self.num_classes), device=device)
        return roi_boxes, cat_targets

    def forward_train(
        self,
        images: Sequence[torch.Tensor],
        gt_boxes_list: Sequence[torch.Tensor],
        gt_labels_list: Sequence[torch.Tensor],
        contrastive_weight: float = 0.15,
        contrastive_temp: float = 0.10,
        diversity_weight: float = 0.02,
        focal_gamma: float = 1.5,
        pos_weight: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        device = next(self.roi_extractor.parameters()).device
        batch_imgs, metas = letterbox_batch([im.to(device) for im in images], img_size=self.img_size)
        fpn_feats, prop_boxes, prop_logits = self._run_yolo_backbone(batch_imgs)
        img_shapes = [(self.img_size, self.img_size)] * len(images)

        # 1. Classification loss strictly on real YOLO proposals (exact train-infer alignment)
        prop_rois, base_logits, prop_targets = self._build_proposal_targets(
            prop_boxes, prop_logits, gt_boxes_list, gt_labels_list, metas
        )
        h_prop = self.roi_extractor(fpn_feats, prop_rois, img_shapes)
        refined_logits, aux_prop = self.graph_bank(h_prop, base_logits)

        # 2. Contrastive + Hard Top-1 EMA on clean GT + matched FG + hard BG RoIs
        con_rois, con_targets = self._build_contrastive_rois_and_targets(
            prop_boxes, gt_boxes_list, gt_labels_list, metas
        )
        h_con = self.roi_extractor(fpn_feats, con_rois, img_shapes)
        dummy_base = h_con.new_zeros((h_con.size(0), self.num_classes))
        _, aux_con = self.graph_bank(h_con, dummy_base)

        losses = self.graph_bank.compute_losses(
            refined_logits=refined_logits,
            aux=aux_prop,
            targets=prop_targets,
            contrastive_weight=contrastive_weight,
            contrastive_temp=contrastive_temp,
            diversity_weight=diversity_weight,
            focal_gamma=focal_gamma,
            pos_weight=pos_weight,
            con_aux=aux_con,
            con_targets=con_targets,
        )
        if self.training:
            self.graph_bank.update_ema(aux_con["z"], con_targets)
        return losses

    @torch.no_grad()
    def forward_infer(
        self,
        images: Sequence[torch.Tensor],
        score_thresh: float = 0.05,
        nms_iou: float = 0.60,
        max_det: int = 300,
    ) -> List[Dict[str, torch.Tensor]]:
        """Run inference returning multi-label detections per image in original pixel coordinates."""
        was_training = self.training
        self.eval()
        device = next(self.roi_extractor.parameters()).device
        batch_imgs, metas = letterbox_batch([im.to(device) for im in images], img_size=self.img_size)
        fpn_feats, prop_boxes, prop_logits = self._run_yolo_backbone(batch_imgs)
        img_shapes = [(self.img_size, self.img_size)] * len(images)

        h = self.roi_extractor(fpn_feats, prop_boxes, img_shapes)
        cat_base = torch.cat(prop_logits, dim=0) if prop_logits else torch.zeros((0, self.num_classes), device=device)
        refined_logits, _ = self.graph_bank(h, cat_base)
        probs_all = torch.sigmoid(refined_logits)

        outputs: List[Dict[str, torch.Tensor]] = []
        offset = 0
        for i, pb in enumerate(prop_boxes):
            n_i = pb.size(0)
            probs_i = probs_all[offset : offset + n_i]
            offset += n_i

            if n_i == 0:
                outputs.append(
                    {
                        "boxes": torch.zeros((0, 4), device=device),
                        "scores": torch.zeros((0,), device=device),
                        "labels": torch.zeros((0,), dtype=torch.long, device=device),
                    }
                )
                continue

            orig_boxes = unscale_boxes_from_letterbox(pb, metas[i])
            # Multi-label emission: every (box, class) with prob >= score_thresh becomes a detection
            box_idx, cls_idx = torch.nonzero(probs_i >= score_thresh, as_tuple=True)
            if box_idx.numel() == 0:
                outputs.append(
                    {
                        "boxes": torch.zeros((0, 4), device=device),
                        "scores": torch.zeros((0,), device=device),
                        "labels": torch.zeros((0,), dtype=torch.long, device=device),
                    }
                )
                continue

            det_boxes = orig_boxes[box_idx]
            det_scores = probs_i[box_idx, cls_idx]
            det_labels = cls_idx + 1  # 1-based COCO index convention

            keep = batched_nms(det_boxes, det_scores, det_labels, iou_threshold=nms_iou)[:max_det]
            outputs.append(
                {
                    "boxes": det_boxes[keep],
                    "scores": det_scores[keep],
                    "labels": det_labels[keep],
                }
            )

        if was_training:
            self.train()
        return outputs

    @torch.no_grad()
    def benchmark_stats(self, device: torch.device, warmup: int = 3, runs: int = 10) -> Dict[str, Any]:
        """Measure Params(M), Trainable Params(M), optional GFLOPs, and FPS."""
        was_training = self.training
        self.eval()
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        dummy_img = [torch.rand(3, self.img_size, self.img_size, device=device)]
        gflops: Optional[float] = None
        try:
            import thop  # type: ignore

            batch_t, _ = letterbox_batch(dummy_img, img_size=self.img_size)
            macs, _ = thop.profile(self.yolo_model, inputs=(batch_t,), verbose=False)
            gflops = float(macs * 2.0 / 1e9)
        except Exception:
            gflops = None

        for _ in range(warmup):
            _ = self.forward_infer(dummy_img, score_thresh=0.1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = self.forward_infer(dummy_img, score_thresh=0.1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = max(1e-6, time.perf_counter() - t0)
        fps = float(runs / elapsed)

        if was_training:
            self.train()
        return {
            "params_M": round(total_params / 1e6, 3),
            "trainable_params_M": round(trainable_params / 1e6, 3),
            "gflops": round(gflops, 3) if gflops is not None else None,
            "fps": round(fps, 2),
        }
