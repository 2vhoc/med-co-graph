"""Stage-2 training, evaluation, and ensembling pipeline for CropGraphClassifier."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import box_iou, nms
from torchvision.transforms import functional as TF
from tqdm.auto import tqdm

from engine.async_drive_sync import AsyncDriveSync
from engine.coco_metrics import evaluate_coco_metrics, save_coco_predictions
from models.crop_graph_classifier import CropGraphClassifier, crop_boxes_from_pil
from models.graph_bank import build_cooccurrence_graph_from_coco


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _atomic_json_save(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


class ImageProposalCropDataset(Dataset):
    """Image-grouped dataset decoding each X-ray image once per epoch for all candidate boxes."""

    def __init__(
        self,
        images_dir: str | Path,
        coco_gt_json: str | Path,
        proposals_json: str | Path,
        train: bool = True,
        crop_size: int = 224,
        global_size: int = 224,
        context_scale: float = 1.35,
        hflip_prob: float = 0.5,
        jitter_prob: float = 0.4,
        max_fg_props: int = 12,
        max_bg_props: int = 18,
        eval_max_proposals_per_img: int = 150,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.coco_gt_json = Path(coco_gt_json)
        self.proposals_json = Path(proposals_json)
        self.train = bool(train)
        self.crop_size = int(crop_size)
        self.global_size = int(global_size)
        self.context_scale = float(context_scale)
        self.hflip_prob = float(hflip_prob)
        self.jitter_prob = float(jitter_prob)
        self.max_fg_props = int(max_fg_props)
        self.max_bg_props = int(max_bg_props)
        self.eval_max_proposals_per_img = int(eval_max_proposals_per_img)

        gt_dict = json.loads(self.coco_gt_json.read_text(encoding="utf-8"))
        self.categories = sorted(gt_dict.get("categories", []), key=lambda c: c["id"])
        self.num_classes = len(self.categories)
        self.cat_id_to_idx: Dict[int, int] = {int(c["id"]): idx for idx, c in enumerate(self.categories)}
        self.idx_to_cat_id: Dict[int, int] = {idx: int(c["id"]) for idx, c in enumerate(self.categories)}
        self.class_names: List[str] = [str(c["name"]) for c in self.categories]

        self.images: List[Dict[str, Any]] = list(gt_dict.get("images", []))
        self.gt_by_img: Dict[int, List[Tuple[List[float], int]]] = defaultdict(list)
        for ann in gt_dict.get("annotations", []):
            if ann.get("iscrowd", 0) != 0:
                continue
            cid = int(ann["category_id"])
            if cid not in self.cat_id_to_idx:
                continue
            bx, by, bw, bh = [float(v) for v in ann["bbox"]]
            if bw <= 1.0 or bh <= 1.0:
                continue
            self.gt_by_img[int(ann["image_id"])].append(([bx, by, bx + bw, by + bh], self.cat_id_to_idx[cid]))

        raw_props = json.loads(self.proposals_json.read_text(encoding="utf-8"))
        self.props_by_img: Dict[int, List[Tuple[List[float], int, float]]] = defaultdict(list)
        for p in raw_props:
            cid = int(p["category_id"])
            if cid not in self.cat_id_to_idx:
                continue
            bx, by, bw, bh = [float(v) for v in p["bbox"]]
            if bw <= 1.0 or bh <= 1.0:
                continue
            self.props_by_img[int(p["image_id"])].append(
                ([bx, by, bx + bw, by + bh], self.cat_id_to_idx[cid], float(p["score"]))
            )

        # Keep evaluation images strictly aligned; during training drop images with zero boxes at all
        if self.train:
            self.active_images = [
                rec
                for rec in self.images
                if len(self.gt_by_img.get(int(rec["id"]), [])) > 0
                or len(self.props_by_img.get(int(rec["id"]), [])) > 0
            ]
        else:
            self.active_images = self.images

    def __len__(self) -> int:
        return len(self.active_images)

    def _build_train_boxes(
        self,
        img_id: int,
        w_img: float,
        h_img: float,
        flipped: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gts_raw = self.gt_by_img.get(img_id, [])
        props_raw = self.props_by_img.get(img_id, [])

        def _maybe_flip(b: List[float]) -> List[float]:
            x1, y1, x2, y2 = b
            if flipped:
                return [w_img - x2, y1, w_img - x1, y2]
            return [x1, y1, x2, y2]

        gt_boxes_list = [_maybe_flip(b) for b, _ in gts_raw]
        gt_labels_list = [cls_idx for _, cls_idx in gts_raw]
        gt_boxes = (
            torch.tensor(gt_boxes_list, dtype=torch.float32)
            if gt_boxes_list
            else torch.zeros((0, 4), dtype=torch.float32)
        )
        gt_labels = (
            torch.tensor(gt_labels_list, dtype=torch.long)
            if gt_labels_list
            else torch.zeros((0,), dtype=torch.long)
        )

        selected_boxes: List[List[float]] = []
        selected_targets: List[torch.Tensor] = []

        # 1. Jittered GT boxes with multi-label targets
        for g_idx in range(gt_boxes.size(0)):
            x1, y1, x2, y2 = gt_boxes[g_idx].tolist()
            bw = max(4.0, x2 - x1)
            bh = max(4.0, y2 - y1)
            cx = 0.5 * (x1 + x2) + random.uniform(-0.10, 0.10) * bw
            cy = 0.5 * (y1 + y2) + random.uniform(-0.10, 0.10) * bh
            nw = bw * random.uniform(0.88, 1.12)
            nh = bh * random.uniform(0.88, 1.12)
            nx1 = float(np.clip(cx - 0.5 * nw, 0.0, w_img - 2.0))
            ny1 = float(np.clip(cy - 0.5 * nh, 0.0, h_img - 2.0))
            nx2 = float(np.clip(cx + 0.5 * nw, nx1 + 2.0, w_img))
            ny2 = float(np.clip(cy + 0.5 * nh, ny1 + 2.0, h_img))

            cand = torch.tensor([[nx1, ny1, nx2, ny2]], dtype=torch.float32)
            ious = box_iou(cand, gt_boxes).squeeze(0)
            tgt = torch.zeros((self.num_classes,), dtype=torch.float32)
            tgt[int(gt_labels[g_idx].item())] = 1.0
            for j in range(gt_boxes.size(0)):
                if float(ious[j].item()) >= 0.50:
                    tgt[int(gt_labels[j].item())] = 1.0
            selected_boxes.append([nx1, ny1, nx2, ny2])
            selected_targets.append(tgt)

        # 2. Real Stage-1 YOLO proposals split into FG (IoU >= 0.50) and Hard BG (IoU < 0.30)
        if props_raw:
            prop_sorted = sorted(props_raw, key=lambda item: -item[2])
            p_boxes_t = torch.tensor([_maybe_flip(p[0]) for p in prop_sorted], dtype=torch.float32)
            if gt_boxes.size(0) > 0:
                ious_mat = box_iou(p_boxes_t, gt_boxes)  # (P, G)
                max_ious = ious_mat.max(dim=1).values
            else:
                ious_mat = torch.zeros((p_boxes_t.size(0), 0), dtype=torch.float32)
                max_ious = torch.zeros((p_boxes_t.size(0),), dtype=torch.float32)

            fg_indices: List[int] = []
            bg_indices: List[int] = []
            for i in range(p_boxes_t.size(0)):
                m_iou = float(max_ious[i].item())
                if m_iou >= 0.50:
                    fg_indices.append(i)
                elif m_iou < 0.30:
                    bg_indices.append(i)

            for i in fg_indices[: self.max_fg_props]:
                tgt = torch.zeros((self.num_classes,), dtype=torch.float32)
                for j in range(gt_boxes.size(0)):
                    if float(ious_mat[i, j].item()) >= 0.50:
                        tgt[int(gt_labels[j].item())] = 1.0
                if tgt.sum().item() > 0:
                    selected_boxes.append(p_boxes_t[i].tolist())
                    selected_targets.append(tgt)

            n_pos = len(selected_boxes)
            bg_quota = min(self.max_bg_props, max(6, int(2.5 * max(1, n_pos))))
            if bg_indices:
                # Half hardest FPs by confidence, half random FPs across score range
                n_hard = min(len(bg_indices), bg_quota // 2)
                chosen_bg = list(bg_indices[:n_hard])
                rem = bg_indices[n_hard:]
                if rem and len(chosen_bg) < bg_quota:
                    chosen_bg.extend(random.sample(rem, min(len(rem), bg_quota - len(chosen_bg))))
                zero_tgt = torch.zeros((self.num_classes,), dtype=torch.float32)
                for i in chosen_bg:
                    selected_boxes.append(p_boxes_t[i].tolist())
                    selected_targets.append(zero_tgt)

        if not selected_boxes:
            return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0, self.num_classes), dtype=torch.float32)
        return torch.tensor(selected_boxes, dtype=torch.float32), torch.stack(selected_targets, dim=0)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.active_images[idx]
        img_id = int(rec["id"])
        img_path = self.images_dir / rec["file_name"]
        with Image.open(img_path) as im:
            img = im.convert("RGB")
        w_img, h_img = float(img.size[0]), float(img.size[1])

        if self.train:
            flipped = random.random() < self.hflip_prob
            if flipped:
                img = TF.hflip(img)
            if random.random() < self.jitter_prob:
                img = ImageEnhance.Contrast(img).enhance(random.uniform(0.9, 1.15))
                img = ImageEnhance.Brightness(img).enhance(random.uniform(0.9, 1.1))

            boxes_t, targets_t = self._build_train_boxes(img_id, w_img, h_img, flipped)
            crops_t, global_t, geo_t = crop_boxes_from_pil(
                img,
                boxes_t,
                context_scale=self.context_scale,
                crop_size=self.crop_size,
                global_size=self.global_size,
            )
            return {
                "image_id": img_id,
                "global_img": global_t,
                "crops": crops_t,
                "geo_feats": geo_t,
                "targets": targets_t,
            }

        props = sorted(self.props_by_img.get(img_id, []), key=lambda item: -item[2])[: self.eval_max_proposals_per_img]
        if props:
            boxes_t = torch.tensor([p[0] for p in props], dtype=torch.float32)
            cls_t = torch.tensor([p[1] for p in props], dtype=torch.long)
            scores_t = torch.tensor([p[2] for p in props], dtype=torch.float32)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            cls_t = torch.zeros((0,), dtype=torch.long)
            scores_t = torch.zeros((0,), dtype=torch.float32)

        crops_t, global_t, geo_t = crop_boxes_from_pil(
            img,
            boxes_t,
            context_scale=self.context_scale,
            crop_size=self.crop_size,
            global_size=self.global_size,
        )
        return {
            "image_id": img_id,
            "global_img": global_t,
            "crops": crops_t,
            "geo_feats": geo_t,
            "boxes": boxes_t,
            "cls_idx": cls_t,
            "p_det": scores_t,
        }


def crop_collate_fn(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate image-grouped crops into a unified batch with crop->image index mapping."""
    global_imgs = torch.stack([b["global_img"] for b in batch], dim=0)
    crops_list: List[torch.Tensor] = []
    geo_list: List[torch.Tensor] = []
    idx_list: List[torch.Tensor] = []
    is_train = "targets" in batch[0]

    targets_list: List[torch.Tensor] = []
    boxes_list: List[torch.Tensor] = []
    cls_list: List[torch.Tensor] = []
    p_det_list: List[torch.Tensor] = []
    img_id_list: List[torch.Tensor] = []

    for img_idx, b in enumerate(batch):
        m = int(b["crops"].size(0))
        if m == 0:
            continue
        crops_list.append(b["crops"])
        geo_list.append(b["geo_feats"])
        idx_list.append(torch.full((m,), img_idx, dtype=torch.long))
        if is_train:
            targets_list.append(b["targets"])
        else:
            boxes_list.append(b["boxes"])
            cls_list.append(b["cls_idx"])
            p_det_list.append(b["p_det"])
            img_id_list.append(torch.full((m,), int(b["image_id"]), dtype=torch.long))

    c_shape = batch[0]["crops"].shape[1:]
    out: Dict[str, Any] = {
        "global_imgs": global_imgs,
        "crops": torch.cat(crops_list, dim=0) if crops_list else torch.zeros((0, *c_shape), dtype=torch.float32),
        "geo_feats": torch.cat(geo_list, dim=0) if geo_list else torch.zeros((0, 8), dtype=torch.float32),
        "crop_img_idx": torch.cat(idx_list, dim=0) if idx_list else torch.zeros((0,), dtype=torch.long),
    }
    if is_train:
        num_c = batch[0]["targets"].size(1)
        out["targets"] = torch.cat(targets_list, dim=0) if targets_list else torch.zeros((0, num_c), dtype=torch.float32)
    else:
        out["boxes"] = torch.cat(boxes_list, dim=0) if boxes_list else torch.zeros((0, 4), dtype=torch.float32)
        out["cls_idx"] = torch.cat(cls_list, dim=0) if cls_list else torch.zeros((0,), dtype=torch.long)
        out["p_det"] = torch.cat(p_det_list, dim=0) if p_det_list else torch.zeros((0,), dtype=torch.float32)
        out["image_ids"] = torch.cat(img_id_list, dim=0) if img_id_list else torch.zeros((0,), dtype=torch.long)
    return out


def _forward_chunked_crops(
    model: CropGraphClassifier,
    crops: torch.Tensor,
    global_imgs: torch.Tensor,
    crop_img_idx: torch.Tensor,
    geo_feats: torch.Tensor,
    crop_chunk_size: int = 128,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run CropGraphClassifier encoder/GraphBank with global_imgs encoded once and crops chunked safely."""
    if crops.size(0) == 0:
        return crops.new_zeros((0, model.num_classes)), crops.new_zeros((0,))

    f_global_all = model.encoder(global_imgs)
    logits_parts: List[torch.Tensor] = []
    bg_parts: List[torch.Tensor] = []
    m = crops.size(0)
    for start in range(0, m, crop_chunk_size):
        end = min(m, start + crop_chunk_size)
        f_crop = model.encoder(crops[start:end])
        f_global = f_global_all[crop_img_idx[start:end]]
        f_geo = model.geo_mlp(geo_feats[start:end])
        h = model.fusion(torch.cat([f_crop, f_global, f_geo], dim=-1))
        logits, aux = model.classify_fused(h)
        logits_parts.append(logits)
        bg = aux.get("bg_logit")
        bg_parts.append(bg if bg is not None else logits.new_full((logits.size(0),), -10.0))

    return torch.cat(logits_parts, dim=0), torch.cat(bg_parts, dim=0)


def _resolve_amp_dtype(device: torch.device) -> torch.dtype:
    """Use bfloat16 only on Ampere+ (sm_80+); Turing/Volta (e.g. T4) requires float16."""
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


@torch.no_grad()
def predict_scored_proposals(
    model: CropGraphClassifier,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
    crop_chunk_size: int = 64,
    eval_hflip_tta: bool = False,
) -> Dict[str, np.ndarray]:
    """Extract Stage-2 probabilities (p_gb, p_bg) aligned 1-to-1 with every Stage-1 proposal."""
    model.eval()
    img_ids_all: List[np.ndarray] = []
    boxes_all: List[np.ndarray] = []
    cls_all: List[np.ndarray] = []
    p_det_all: List[np.ndarray] = []
    p_gb_all: List[np.ndarray] = []
    p_bg_all: List[np.ndarray] = []

    amp_dtype = _resolve_amp_dtype(device)

    for batch in tqdm(loader, desc="[Eval] Stage-2 Crops", leave=False):
        if batch["crops"].size(0) == 0:
            continue
        crops = batch["crops"].to(device, non_blocking=True)
        global_imgs = batch["global_imgs"].to(device, non_blocking=True)
        crop_img_idx = batch["crop_img_idx"].to(device, non_blocking=True)
        geo_feats = batch["geo_feats"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
            logits, bg_logits = _forward_chunked_crops(
                model, crops, global_imgs, crop_img_idx, geo_feats, crop_chunk_size=crop_chunk_size
            )
            p_gb_t = torch.sigmoid(logits.float())
            p_bg_t = torch.sigmoid(bg_logits.float()) if bg_logits is not None else torch.zeros_like(p_gb_t[:, 0])

            if eval_hflip_tta:
                crops_f = torch.flip(crops, dims=[-1])
                global_f = torch.flip(global_imgs, dims=[-1])
                geo_f = geo_feats.clone()
                geo_f[:, 0] = 1.0 - geo_f[:, 0]
                logits_f, bg_logits_f = _forward_chunked_crops(
                    model, crops_f, global_f, crop_img_idx, geo_f, crop_chunk_size=crop_chunk_size
                )
                p_gb_t = 0.5 * (p_gb_t + torch.sigmoid(logits_f.float()))
                if bg_logits_f is not None:
                    p_bg_t = 0.5 * (p_bg_t + torch.sigmoid(bg_logits_f.float()))

        p_gb = p_gb_t.cpu().numpy()
        p_bg = p_bg_t.cpu().numpy()

        img_ids_all.append(batch["image_ids"].numpy())
        boxes_all.append(batch["boxes"].numpy())
        cls_all.append(batch["cls_idx"].numpy())
        p_det_all.append(batch["p_det"].numpy())
        p_gb_all.append(p_gb)
        p_bg_all.append(p_bg)

    if not img_ids_all:
        num_c = model.num_classes
        return {
            "image_ids": np.zeros((0,), dtype=np.int64),
            "boxes": np.zeros((0, 4), dtype=np.float32),
            "cls_idx": np.zeros((0,), dtype=np.int64),
            "p_det": np.zeros((0,), dtype=np.float32),
            "p_gb": np.zeros((0, num_c), dtype=np.float32),
            "p_bg": np.zeros((0,), dtype=np.float32),
        }

    return {
        "image_ids": np.concatenate(img_ids_all, axis=0),
        "boxes": np.concatenate(boxes_all, axis=0),
        "cls_idx": np.concatenate(cls_all, axis=0),
        "p_det": np.concatenate(p_det_all, axis=0),
        "p_gb": np.concatenate(p_gb_all, axis=0),
        "p_bg": np.concatenate(p_bg_all, axis=0),
    }


def _fast_coco_map50(coco_gt: COCO, preds: List[Dict[str, Any]]) -> float:
    """Fast in-memory COCO mAP@0.5 computation without disk roundtrip overhead."""
    if not preds:
        return 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(preds)
        coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
        coco_eval.params.iouThrs = np.array([0.50])
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
    return float(max(0.0, coco_eval.stats[1])) * 100.0


def build_fused_predictions(
    scored: Dict[str, np.ndarray],
    idx_to_cat_id: Dict[int, int],
    w_cls: float = 0.45,
    gamma_bg: float = 0.25,
    rescue_thresh: Optional[float] = None,
    rescue_min_pdet: float = 0.15,
    nms_iou: float = 0.60,
    max_det: int = 300,
    min_score: float = 0.005,
) -> List[Dict[str, Any]]:
    """Fuse Stage-1 proposal scores with Stage-2 GraphBank probabilities and optional multi-label rescue."""
    img_ids = scored["image_ids"]
    if len(img_ids) == 0:
        return []

    boxes = scored["boxes"]
    cls_idx = scored["cls_idx"]
    p_det = np.clip(scored["p_det"], 1e-6, 1.0)
    p_gb = np.clip(scored["p_gb"], 1e-6, 1.0)
    p_fg = np.clip(1.0 - scored["p_bg"], 1e-6, 1.0)
    num_classes = p_gb.shape[1]

    row_p_gb = p_gb[np.arange(len(cls_idx)), cls_idx]
    stage2_cls = np.clip(row_p_gb * (p_fg ** gamma_bg), 1e-6, 1.0)
    fused_scores = (p_det ** (1.0 - w_cls)) * (stage2_cls ** w_cls)

    by_img: Dict[int, List[int]] = defaultdict(list)
    for i, iid in enumerate(img_ids.tolist()):
        by_img[iid].append(i)

    coco_preds: List[Dict[str, Any]] = []
    for iid, indices in by_img.items():
        b_list: List[List[float]] = []
        s_list: List[float] = []
        c_list: List[int] = []

        for i in indices:
            sc = float(fused_scores[i])
            if sc >= min_score:
                b_list.append(boxes[i].tolist())
                s_list.append(sc)
                c_list.append(int(cls_idx[i]))

        # Optional multi-label co-occurrence rescue on confident candidate regions
        if rescue_thresh is not None and len(b_list) > 0:
            existing_by_cls: Dict[int, List[List[float]]] = defaultdict(list)
            for box_xyxy, cl in zip(b_list, c_list):
                existing_by_cls[cl].append(box_xyxy)

            for i in indices:
                if float(p_det[i]) < rescue_min_pdet:
                    continue
                fg_factor = float(p_fg[i] ** gamma_bg)
                box_xyxy = boxes[i].tolist()
                orig_c = int(cls_idx[i])
                for c2 in range(num_classes):
                    if c2 == orig_c:
                        continue
                    s2 = float(p_gb[i, c2] * fg_factor)
                    if s2 < rescue_thresh:
                        continue
                    cand_score = float((float(p_det[i]) ** (1.0 - w_cls)) * (s2 ** w_cls))
                    if cand_score < min_score:
                        continue
                    existing = existing_by_cls.get(c2, [])
                    if existing:
                        ious = box_iou(
                            torch.tensor([box_xyxy], dtype=torch.float32),
                            torch.tensor(existing, dtype=torch.float32),
                        )
                        if float(ious.max().item()) >= 0.50:
                            continue
                    b_list.append(box_xyxy)
                    s_list.append(cand_score)
                    c_list.append(c2)
                    existing_by_cls[c2].append(box_xyxy)

        if not b_list:
            continue

        b_t = torch.tensor(b_list, dtype=torch.float32)
        s_t = torch.tensor(s_list, dtype=torch.float32)
        c_t = torch.tensor(c_list, dtype=torch.long)

        # Per-class NMS (prevents deleting overlapping multi-label co-occurring diseases!)
        keep_indices: List[int] = []
        for c in torch.unique(c_t).tolist():
            mask = torch.nonzero(c_t == c, as_tuple=False).squeeze(1)
            keep_local = nms(b_t[mask], s_t[mask], nms_iou)
            keep_indices.extend(mask[keep_local].tolist())

        keep_t = torch.tensor(keep_indices, dtype=torch.long)
        order = torch.argsort(s_t[keep_t], descending=True)[:max_det]
        final_idx = keep_t[order].tolist()

        for k in final_idx:
            x1, y1, x2, y2 = b_list[k]
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            if w <= 1.0 or h <= 1.0:
                continue
            coco_preds.append(
                {
                    "image_id": int(iid),
                    "category_id": idx_to_cat_id[int(c_list[k])],
                    "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                    "score": round(float(s_list[k]), 6),
                }
            )
    return coco_preds


def search_fusion_hyperparams(
    scored_val: Dict[str, np.ndarray],
    val_gt_json: Path,
    idx_to_cat_id: Dict[int, int],
    nms_iou: float = 0.60,
    max_det: int = 300,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Tune global (w_cls, gamma_bg, rescue_thresh) cleanly on Val mAP@0.5."""
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(val_gt_json))

    best_map50 = -1.0
    best_cfg: Dict[str, Any] = {"w_cls": 0.45, "gamma_bg": 0.25, "rescue_thresh": None}
    best_preds: List[Dict[str, Any]] = []

    for w_cls in (0.25, 0.35, 0.40, 0.45, 0.50, 0.55, 0.65):
        for gamma_bg in (0.0, 0.25, 0.50, 0.75):
            preds = build_fused_predictions(
                scored_val,
                idx_to_cat_id=idx_to_cat_id,
                w_cls=w_cls,
                gamma_bg=gamma_bg,
                rescue_thresh=None,
                nms_iou=nms_iou,
                max_det=max_det,
            )
            m50 = _fast_coco_map50(coco_gt, preds)
            if m50 > best_map50:
                best_map50 = m50
                best_cfg = {"w_cls": w_cls, "gamma_bg": gamma_bg, "rescue_thresh": None}
                best_preds = preds

    # Check if multi-label co-occurrence rescue improves Val mAP@0.5 further
    base_w = best_cfg["w_cls"]
    base_g = best_cfg["gamma_bg"]
    for rescue_thr in (0.55, 0.65, 0.75):
        preds_r = build_fused_predictions(
            scored_val,
            idx_to_cat_id=idx_to_cat_id,
            w_cls=base_w,
            gamma_bg=base_g,
            rescue_thresh=rescue_thr,
            nms_iou=nms_iou,
            max_det=max_det,
        )
        m50_r = _fast_coco_map50(coco_gt, preds_r)
        if m50_r > best_map50 + 1e-4:
            best_map50 = m50_r
            best_cfg = {"w_cls": base_w, "gamma_bg": base_g, "rescue_thresh": rescue_thr}
            best_preds = preds_r

    best_cfg["val_map50_fast"] = round(best_map50, 2)
    return best_cfg, best_preds


@torch.no_grad()
def run_crop_warm_start(
    model: CropGraphClassifier,
    train_loader: DataLoader,
    device: torch.device,
    max_batches: int = 80,
    seed: int = 42,
) -> Dict[int, int]:
    """K-Means warm-start for all GraphBank morphology prototypes before Epoch 1."""
    was_training = model.training
    model.eval()
    merged: Dict[int, List[torch.Tensor]] = defaultdict(list)

    for b_idx, batch in enumerate(tqdm(train_loader, desc="[Warm-Start] Extracting Crops", leave=False)):
        if b_idx >= max_batches:
            break
        if batch["crops"].size(0) == 0:
            continue
        crops = batch["crops"].to(device, non_blocking=True)
        global_imgs = batch["global_imgs"].to(device, non_blocking=True)
        crop_img_idx = batch["crop_img_idx"].to(device, non_blocking=True)
        geo_feats = batch["geo_feats"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)

        f_global_all = model.encoder(global_imgs)
        # Process in chunks to avoid memory spikes on large batches
        h_parts: List[torch.Tensor] = []
        m = crops.size(0)
        for s in range(0, m, 128):
            e = min(m, s + 128)
            f_c = model.encoder(crops[s:e])
            f_g = f_global_all[crop_img_idx[s:e]]
            f_geo = model.geo_mlp(geo_feats[s:e])
            h_parts.append(model.fusion(torch.cat([f_c, f_g, f_geo], dim=-1)))
        h = torch.cat(h_parts, dim=0).cpu()
        node_targets = model.graph_bank.build_node_targets(targets).cpu()

        for v in range(model.graph_bank.num_nodes):
            mask = node_targets[:, v] > 0.5
            if mask.any():
                # Cap per node to avoid excessive memory during K-Means
                cur = len(merged[v])
                if cur < 2000:
                    merged[v].extend(h[mask][: max(0, 2000 - cur)].unbind(0))

    features_by_node = {v: torch.stack(vecs, dim=0) for v, vecs in merged.items() if len(vecs) > 0}
    counts = model.graph_bank.warm_start_from_features(features_by_node, seed=seed)
    if was_training:
        model.train()
    return counts


@torch.no_grad()
def _benchmark_crop_model(model: CropGraphClassifier, crop_size: int, device: torch.device) -> Dict[str, Any]:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    model.eval()
    gflops: Optional[float] = None
    dummy_crops = torch.rand(12, 3, crop_size, crop_size, device=device)
    dummy_global = torch.rand(1, 3, crop_size, crop_size, device=device)
    dummy_idx = torch.zeros((12,), dtype=torch.long, device=device)
    dummy_geo = torch.rand(12, 8, device=device)

    try:
        import thop  # type: ignore

        macs, _ = thop.profile(model, inputs=(dummy_crops, dummy_global, dummy_idx, dummy_geo), verbose=False)
        gflops = float(macs * 2.0 / 1e9)
    except Exception:
        gflops = None

    for _ in range(3):
        _ = model(dummy_crops, dummy_global, dummy_idx, dummy_geo)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(15):
        _ = model(dummy_crops, dummy_global, dummy_idx, dummy_geo)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    fps = float(15.0 / max(1e-6, time.perf_counter() - t0))

    return {
        "params_M": round(total_params / 1e6, 3),
        "trainable_params_M": round(trainable_params / 1e6, 3),
        "gflops_12crops": round(gflops, 3) if gflops is not None else None,
        "fps_12crops": round(fps, 2),
    }


def _resolve_resume_path(resume_arg: Optional[str], output_dir: Path, drive_dir: Optional[Path]) -> Optional[Path]:
    if not resume_arg or resume_arg.lower() == "none":
        return None
    if resume_arg.lower() == "auto":
        local_ckpt = output_dir / "checkpoints" / "last.pt"
        if local_ckpt.exists():
            return local_ckpt
        if drive_dir is not None:
            drive_ckpt = drive_dir / "checkpoints" / "last.pt"
            if drive_ckpt.exists():
                local_ckpt.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(drive_ckpt, local_ckpt)
                return local_ckpt
        return None
    p = Path(resume_arg)
    return p if p.exists() else None


def blend_scored_npz_paths(
    npz_paths: Sequence[Path],
    weights: Optional[Sequence[float]],
    val_gt_json: Path,
    test_gt_json: Path,
    out_dir: Path,
    nms_iou: float = 0.60,
    max_det: int = 300,
    score_thresh_pr: float = 0.25,
) -> Dict[str, Any]:
    """Blend multiple CropGraphClassifier `scored_best.npz` experts on Val and apply blindly to Test."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_val = json.loads(val_gt_json.read_text(encoding="utf-8"))
    cats = sorted(gt_val["categories"], key=lambda c: c["id"])
    idx_to_cat_id = {idx: int(c["id"]) for idx, c in enumerate(cats)}

    w_list = list(weights) if weights else [1.0 / len(npz_paths)] * len(npz_paths)
    w_arr = np.array(w_list, dtype=np.float64)
    w_arr = w_arr / max(1e-8, w_arr.sum())

    def _load_and_blend(split_name: str) -> Dict[str, np.ndarray]:
        items = [dict(np.load(p / "scored_proposals" / f"{split_name}_scored_best.npz")) for p in npz_paths]
        base = items[0]
        p_gb_blend = np.zeros_like(base["p_gb"], dtype=np.float64)
        p_bg_blend = np.zeros_like(base["p_bg"], dtype=np.float64)
        for item, wt in zip(items, w_arr):
            if len(item["image_ids"]) != len(base["image_ids"]):
                raise ValueError(f"Mismatched proposal counts across experts in {split_name}")
            p_gb_blend += wt * item["p_gb"].astype(np.float64)
            p_bg_blend += wt * item["p_bg"].astype(np.float64)
        return {
            "image_ids": base["image_ids"],
            "boxes": base["boxes"],
            "cls_idx": base["cls_idx"],
            "p_det": base["p_det"],
            "p_gb": p_gb_blend.astype(np.float32),
            "p_bg": p_bg_blend.astype(np.float32),
        }

    scored_val = _load_and_blend("val")
    scored_test = _load_and_blend("test")

    fusion_cfg, val_preds = search_fusion_hyperparams(
        scored_val, val_gt_json, idx_to_cat_id, nms_iou=nms_iou, max_det=max_det
    )
    test_preds = build_fused_predictions(
        scored_test,
        idx_to_cat_id=idx_to_cat_id,
        w_cls=float(fusion_cfg["w_cls"]),
        gamma_bg=float(fusion_cfg["gamma_bg"]),
        rescue_thresh=fusion_cfg["rescue_thresh"],
        nms_iou=nms_iou,
        max_det=max_det,
    )

    val_pred_path = out_dir / "val_preds_best.json"
    test_pred_path = out_dir / "test_preds_best.json"
    save_coco_predictions(val_preds, val_pred_path)
    save_coco_predictions(test_preds, test_pred_path)

    val_metrics = evaluate_coco_metrics(val_gt_json, val_pred_path, score_thresh_pr=score_thresh_pr, iou_thresh_pr=0.50)
    test_metrics = evaluate_coco_metrics(test_gt_json, test_pred_path, score_thresh_pr=score_thresh_pr, iou_thresh_pr=0.50)

    summary = {
        "experts": [str(p) for p in npz_paths],
        "expert_weights": [round(float(w), 4) for w in w_arr.tolist()],
        "fusion_cfg": fusion_cfg,
        "val": val_metrics,
        "test": test_metrics,
    }
    _atomic_json_save(summary, out_dir / "blend_summary.json")
    print(
        f"[Blend] Val mAP@0.5={val_metrics['mAP_50']} (mAP@0.5:0.95={val_metrics['mAP_50_95']}) | "
        f"Test mAP@0.5={test_metrics['mAP_50']} (mAP@0.5:0.95={test_metrics['mAP_50_95']}) | fusion={fusion_cfg}",
        flush=True,
    )
    return summary


def train_crop_graph(
    data_root: Path,
    proposals_dir: Path,
    output_dir: Path,
    backbone: str = "convnext_small.fb_in22k_ft_in1k",
    epochs: int = 15,
    patience: int = 5,
    batch_size: int = 8,
    num_workers: int = 2,
    crop_size: int = 224,
    global_size: int = 224,
    context_scale: float = 1.35,
    lr_backbone: float = 5e-5,
    lr_head: float = 3e-4,
    weight_decay: float = 1e-2,
    contrastive_weight: float = 0.15,
    diversity_weight: float = 0.02,
    bg_loss_weight: float = 0.50,
    focal_gamma: float = 1.5,
    warm_start_batches: int = 80,
    grad_clip: float = 5.0,
    nms_iou: float = 0.60,
    max_det: int = 300,
    score_thresh_pr: float = 0.25,
    seed: int = 42,
    resume: str = "auto",
    drive_dir: Optional[Path] = None,
    pretrained: bool = True,
    use_dummy_backbone: bool = False,
    grad_checkpoint: bool = False,
    use_graph_bank: bool = True,
    crop_chunk_size: int = 64,
    eval_hflip_tta: bool = False,
    eval_only: bool = False,
    checkpoint_path: Optional[Path] = None,
    train_coco_override: Optional[Path] = None,
    val_coco_override: Optional[Path] = None,
    test_coco_override: Optional[Path] = None,
    train_images_override: Optional[Path] = None,
    val_images_override: Optional[Path] = None,
    test_images_override: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train or evaluate Stage-2 CropGraphClassifier with K-Means warm-start and async Drive backup."""
    set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = _resolve_amp_dtype(device)

    train_coco = train_coco_override or (data_root / "annotations" / "train_coco.json")
    val_coco = val_coco_override or (data_root / "annotations" / "val_coco.json")
    test_coco = test_coco_override or (data_root / "annotations" / "test_coco.json")

    train_img_dir = train_images_override or (data_root / "train_data" / "train")
    val_img_dir = val_images_override or (data_root / "train_data" / "train")
    test_img_dir = test_images_override or (data_root / "test_data" / "test")

    train_props = proposals_dir / "train_proposals.json"
    val_props = proposals_dir / "val_wbf_preds.json"
    test_props = proposals_dir / "test_wbf_preds.json"

    val_ds = ImageProposalCropDataset(
        images_dir=val_img_dir,
        coco_gt_json=val_coco,
        proposals_json=val_props,
        train=False,
        crop_size=crop_size,
        global_size=global_size,
        context_scale=context_scale,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(2, batch_size // 2),
        shuffle=False,
        num_workers=num_workers,
        collate_fn=crop_collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    test_loader = None
    if test_coco.exists() and test_props.exists():
        test_ds = ImageProposalCropDataset(
            images_dir=test_img_dir,
            coco_gt_json=test_coco,
            proposals_json=test_props,
            train=False,
            crop_size=crop_size,
            global_size=global_size,
            context_scale=context_scale,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=max(2, batch_size // 2),
            shuffle=False,
            num_workers=num_workers,
            collate_fn=crop_collate_fn,
            pin_memory=(device.type == "cuda"),
        )

    graph_spec = build_cooccurrence_graph_from_coco(
        coco_json_path=train_coco,
        cat_id_to_idx=val_ds.cat_id_to_idx,
        class_names=val_ds.class_names,
        overlap_iou=0.30,
        max_composite_nodes=16,
        min_pair_count=2 if use_dummy_backbone else 5,
        include_background=True,
        image_level_weight=0.15,
    )
    graph_spec.save_json(output_dir / "cooccurrence_graph.json")

    use_graph_bank_flag = bool(use_graph_bank)
    ckpt_peek: Optional[Dict[str, Any]] = None
    if eval_only:
        if checkpoint_path is None or not Path(checkpoint_path).exists():
            raise FileNotFoundError(f"Checkpoint not found for --eval-only: {checkpoint_path}")
        ckpt_peek = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if "use_graph_bank" in ckpt_peek:
            use_graph_bank_flag = bool(ckpt_peek["use_graph_bank"])

    model = CropGraphClassifier(
        graph_spec=graph_spec,
        backbone_name=backbone,
        pretrained=pretrained,
        feat_dim=256 if use_dummy_backbone else 512,
        num_prototypes=5,
        proj_dim=64 if use_dummy_backbone else 256,
        gnn_dim=64 if use_dummy_backbone else 128,
        num_heads=4,
        gnn_layers=2,
        ema_momentum=0.99,
        proto_temp=0.10,
        dropout=0.25,
        drop_path_rate=0.2,
        use_dummy_backbone=use_dummy_backbone,
        grad_checkpoint=grad_checkpoint,
        use_graph_bank=use_graph_bank_flag,
    ).to(device)

    if eval_only:
        assert ckpt_peek is not None
        ckpt = ckpt_peek
        model.load_state_dict(ckpt["model_state"])
        scored_val = predict_scored_proposals(
            model,
            val_loader,
            device,
            use_amp=use_amp,
            crop_chunk_size=crop_chunk_size,
            eval_hflip_tta=eval_hflip_tta,
        )
        fusion_cfg, val_preds = search_fusion_hyperparams(
            scored_val, val_coco, val_ds.idx_to_cat_id, nms_iou=nms_iou, max_det=max_det
        )
        (output_dir / "scored_proposals").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output_dir / "scored_proposals" / "val_scored_best.npz", **scored_val)
        val_pred_path = output_dir / "coco_preds" / "val_preds_best.json"
        save_coco_predictions(val_preds, val_pred_path)
        val_metrics = evaluate_coco_metrics(val_coco, val_pred_path, score_thresh_pr=score_thresh_pr)

        test_metrics = None
        if test_loader is not None:
            scored_test = predict_scored_proposals(
                model,
                test_loader,
                device,
                use_amp=use_amp,
                crop_chunk_size=crop_chunk_size,
                eval_hflip_tta=eval_hflip_tta,
            )
            np.savez_compressed(output_dir / "scored_proposals" / "test_scored_best.npz", **scored_test)
            test_preds = build_fused_predictions(
                scored_test,
                idx_to_cat_id=val_ds.idx_to_cat_id,
                w_cls=float(fusion_cfg["w_cls"]),
                gamma_bg=float(fusion_cfg["gamma_bg"]),
                rescue_thresh=fusion_cfg["rescue_thresh"],
                nms_iou=nms_iou,
                max_det=max_det,
            )
            test_pred_path = output_dir / "coco_preds" / "test_preds_best.json"
            save_coco_predictions(test_preds, test_pred_path)
            test_metrics = evaluate_coco_metrics(test_coco, test_pred_path, score_thresh_pr=score_thresh_pr)

        model_stats = _benchmark_crop_model(model, crop_size=crop_size, device=device)
        summary = {
            "backbone": backbone,
            "eval_only": True,
            "checkpoint": str(checkpoint_path),
            "fusion_cfg": fusion_cfg,
            "model_stats": model_stats,
            "val": val_metrics,
            "test": test_metrics,
        }
        _atomic_json_save(summary, output_dir / "stage2_crop_graph_summary.json")
        return summary

    train_ds = ImageProposalCropDataset(
        images_dir=train_img_dir,
        coco_gt_json=train_coco,
        proposals_json=train_props,
        train=True,
        crop_size=crop_size,
        global_size=global_size,
        context_scale=context_scale,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=crop_collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    backbone_params = list(model.encoder.parameters())
    head_params = [
        p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr_backbone},
            {"params": head_params, "lr": lr_head},
        ],
        weight_decay=weight_decay,
    )
    total_steps = max(1, epochs * max(1, len(train_loader)))
    warmup_steps = min(max(1, len(train_loader)), total_steps // 5)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    syncer = AsyncDriveSync(drive_dir) if drive_dir else None

    start_epoch = 1
    best_map50 = -1.0
    best_fusion_cfg: Dict[str, Any] = {"w_cls": 0.45, "gamma_bg": 0.25, "rescue_thresh": None}
    no_improve_epochs = 0
    history: List[Dict[str, Any]] = []

    resume_ckpt_path = _resolve_resume_path(resume, output_dir, drive_dir)
    if resume_ckpt_path is not None:
        print(f"[Resume] Loading CropGraph checkpoint from {resume_ckpt_path}", flush=True)
        ckpt = torch.load(resume_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        if "scaler_state" in ckpt and scaler.is_enabled():
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_map50 = float(ckpt.get("best_map50", -1.0))
        best_fusion_cfg = dict(ckpt.get("best_fusion_cfg", best_fusion_cfg))
        no_improve_epochs = int(ckpt.get("no_improve_epochs", 0))
        history = list(ckpt.get("history", []))
    else:
        if use_graph_bank_flag:
            counts = run_crop_warm_start(model, train_loader, device=device, max_batches=warm_start_batches, seed=seed)
            print(f"[Warm-Start] Initialized prototypes across {len(counts)}/{graph_spec.num_nodes} nodes", flush=True)
        else:
            print("[Warm-Start] Skipped (--no-graph-bank)", flush=True)

    (output_dir / "scored_proposals").mkdir(parents=True, exist_ok=True)
    (output_dir / "coco_preds").mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics").mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        ep_losses: Dict[str, List[float]] = defaultdict(list)

        pbar = tqdm(train_loader, desc=f"[Stage-2 CropGraph {backbone}] Epoch {epoch}/{epochs}", leave=False)
        for batch in pbar:
            if batch["crops"].size(0) == 0:
                continue
            crops = batch["crops"].to(device, non_blocking=True)
            global_imgs = batch["global_imgs"].to(device, non_blocking=True)
            crop_img_idx = batch["crop_img_idx"].to(device, non_blocking=True)
            geo_feats = batch["geo_feats"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits, aux = model(crops, global_imgs, crop_img_idx, geo_feats)
                loss_dict = model.compute_head_losses(
                    logits,
                    aux,
                    targets,
                    contrastive_weight=contrastive_weight,
                    diversity_weight=diversity_weight,
                    focal_gamma=focal_gamma,
                    delta_reg_weight=0.0,
                    bg_loss_weight=bg_loss_weight,
                )

            if scaler.is_enabled():
                scale_before = scaler.get_scale()
                scaler.scale(loss_dict["loss_total"]).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale_before:
                    scheduler.step()
            else:
                loss_dict["loss_total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                scheduler.step()

            model.update_ema(aux["z"], targets)

            for k in ("loss_total", "loss_cls", "loss_con", "loss_div", "loss_bg"):
                ep_losses[k].append(float(loss_dict[k].item()))

        # Check prototype intra-node similarity health
        if model.graph_bank is not None:
            with torch.no_grad():
                pn = torch.nn.functional.normalize(model.graph_bank.prototypes, dim=-1)
                sim_mat = torch.bmm(pn, pn.transpose(1, 2))
                eye = torch.eye(pn.size(1), device=pn.device, dtype=torch.bool).unsqueeze(0)
                mean_intra_cos = float(sim_mat.masked_select(~eye).mean().item())
        else:
            mean_intra_cos = 0.0

        scored_val = predict_scored_proposals(
            model,
            val_loader,
            device=device,
            use_amp=use_amp,
            crop_chunk_size=crop_chunk_size,
            eval_hflip_tta=eval_hflip_tta,
        )
        fusion_cfg, val_preds = search_fusion_hyperparams(
            scored_val, val_coco, val_ds.idx_to_cat_id, nms_iou=nms_iou, max_det=max_det
        )
        ep_pred_path = output_dir / "coco_preds" / f"val_preds_epoch_{epoch:03d}.json"
        save_coco_predictions(val_preds, ep_pred_path)
        val_metrics = evaluate_coco_metrics(val_coco, ep_pred_path, score_thresh_pr=score_thresh_pr)

        # Compute FG vs BG probability diagnostics on Val
        ep_rec = {
            "epoch": epoch,
            "loss_total": round(float(np.mean(ep_losses["loss_total"])) if ep_losses["loss_total"] else 0.0, 4),
            "loss_cls": round(float(np.mean(ep_losses["loss_cls"])) if ep_losses["loss_cls"] else 0.0, 4),
            "loss_con": round(float(np.mean(ep_losses["loss_con"])) if ep_losses["loss_con"] else 0.0, 4),
            "loss_bg": round(float(np.mean(ep_losses["loss_bg"])) if ep_losses["loss_bg"] else 0.0, 4),
            "mean_intra_cos": round(mean_intra_cos, 4),
            "mean_p_bg_val": round(float(scored_val["p_bg"].mean()) if len(scored_val["p_bg"]) else 0.0, 4),
            "fusion_cfg": fusion_cfg,
            "val": val_metrics,
        }
        history.append(ep_rec)
        _atomic_json_save(ep_rec, output_dir / "metrics" / f"val_metrics_epoch_{epoch:03d}.json")
        _atomic_json_save(history, output_dir / "history.json")

        val_m50 = float(val_metrics["mAP_50"])
        is_best = val_m50 > best_map50
        if is_best:
            best_map50 = val_m50
            best_fusion_cfg = fusion_cfg
            no_improve_epochs = 0
            save_coco_predictions(val_preds, output_dir / "coco_preds" / "val_preds_best.json")
            _atomic_json_save({"val": val_metrics, "fusion_cfg": best_fusion_cfg}, output_dir / "metrics" / "val_metrics_best.json")
            np.savez_compressed(output_dir / "scored_proposals" / "val_scored_best.npz", **scored_val)
            _atomic_torch_save(
                {
                    "epoch": epoch,
                    "backbone": backbone,
                    "use_graph_bank": use_graph_bank_flag,
                    "model_state": model.state_dict(),
                    "best_map50": best_map50,
                    "best_fusion_cfg": best_fusion_cfg,
                },
                output_dir / "checkpoints" / "best.pt",
            )
        else:
            no_improve_epochs += 1

        _atomic_torch_save(
            {
                "epoch": epoch,
                "backbone": backbone,
                "use_graph_bank": use_graph_bank_flag,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict() if scaler.is_enabled() else None,
                "best_map50": best_map50,
                "best_fusion_cfg": best_fusion_cfg,
                "no_improve_epochs": no_improve_epochs,
                "history": history,
            },
            output_dir / "checkpoints" / "last.pt",
        )

        print(
            f"[Epoch {epoch:02d}/{epochs}] loss={ep_rec['loss_total']:.4f} (cls={ep_rec['loss_cls']:.4f}, "
            f"con={ep_rec['loss_con']:.4f}, bg={ep_rec['loss_bg']:.4f}) | intra_cos={mean_intra_cos:.3f} | "
            f"Val mAP@0.5={val_m50:.2f} (best={best_map50:.2f}) P={val_metrics['precision_pct']}% R={val_metrics['recall_pct']}% | "
            f"w={fusion_cfg['w_cls']} g_bg={fusion_cfg['gamma_bg']} rescue={fusion_cfg['rescue_thresh']}",
            flush=True,
        )

        if syncer is not None:
            syncer.enqueue(
                output_dir,
                [
                    "checkpoints/last.pt",
                    "checkpoints/best.pt",
                    "history.json",
                    "coco_preds/val_preds_best.json",
                    "scored_proposals/val_scored_best.npz",
                    "metrics/val_metrics_best.json",
                ],
            )

        if patience > 0 and no_improve_epochs >= patience:
            print(f"[EarlyStop] No Val mAP@0.5 improvement for {patience} epochs.", flush=True)
            break

    # Final Held-Out Test evaluation using best.pt and Val-selected best_fusion_cfg
    best_ckpt_path = output_dir / "checkpoints" / "best.pt"
    if best_ckpt_path.exists():
        best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state"])
        best_fusion_cfg = dict(best_ckpt.get("best_fusion_cfg", best_fusion_cfg))

    best_val_metrics = json.loads((output_dir / "metrics" / "val_metrics_best.json").read_text(encoding="utf-8"))["val"]
    test_metrics = None
    if test_loader is not None:
        scored_test = predict_scored_proposals(
            model,
            test_loader,
            device=device,
            use_amp=use_amp,
            crop_chunk_size=crop_chunk_size,
            eval_hflip_tta=eval_hflip_tta,
        )
        np.savez_compressed(output_dir / "scored_proposals" / "test_scored_best.npz", **scored_test)
        test_preds = build_fused_predictions(
            scored_test,
            idx_to_cat_id=val_ds.idx_to_cat_id,
            w_cls=float(best_fusion_cfg["w_cls"]),
            gamma_bg=float(best_fusion_cfg["gamma_bg"]),
            rescue_thresh=best_fusion_cfg.get("rescue_thresh"),
            nms_iou=nms_iou,
            max_det=max_det,
        )
        test_pred_path = output_dir / "coco_preds" / "test_preds_best.json"
        save_coco_predictions(test_preds, test_pred_path)
        test_metrics = evaluate_coco_metrics(test_coco, test_pred_path, score_thresh_pr=score_thresh_pr)
        _atomic_json_save({"test": test_metrics, "fusion_cfg": best_fusion_cfg}, output_dir / "metrics" / "test_metrics_best.json")

    model_stats = _benchmark_crop_model(model, crop_size=crop_size, device=device)
    summary = {
        "stage": "2_crop_graphbank" if use_graph_bank_flag else "2_crop_no_bank",
        "use_graph_bank": use_graph_bank_flag,
        "backbone": backbone,
        "best_pt": str(best_ckpt_path),
        "best_fusion_cfg": best_fusion_cfg,
        "model_stats": model_stats,
        "val": best_val_metrics,
        "test": test_metrics,
        "graph_summary": {
            "num_nodes": graph_spec.num_nodes,
            "num_diseases": graph_spec.num_classes,
            "composite_pairs": [
                {
                    "pair": [graph_spec.class_names[a], graph_spec.class_names[b]],
                    "count": int(graph_spec.pair_counts.get(f"{a},{b}", 0)),
                }
                for a, b in graph_spec.composite_pairs
            ],
        },
        "history": history,
    }
    _atomic_json_save(summary, output_dir / "stage2_crop_graph_summary.json")

    if syncer is not None:
        syncer.enqueue(
            output_dir,
            [
                "checkpoints/best.pt",
                "checkpoints/last.pt",
                "stage2_crop_graph_summary.json",
                "coco_preds/val_preds_best.json",
                "coco_preds/test_preds_best.json",
                "scored_proposals/val_scored_best.npz",
                "scored_proposals/test_scored_best.npz",
                "metrics/val_metrics_best.json",
                "metrics/test_metrics_best.json",
            ],
        )
        syncer.close(timeout=300.0)

    print(
        f"[Done] CropGraph ({backbone}): Val mAP@0.5={best_val_metrics['mAP_50']} | "
        f"Test mAP@0.5={test_metrics['mAP_50'] if test_metrics else 'N/A'}",
        flush=True,
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train, evaluate, or blend Stage-2 CropGraphClassifier.")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--proposals-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--drive-dir", type=str, default=None)
    parser.add_argument("--backbone", type=str, default="convnext_small.fb_in22k_ft_in1k")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--crop-size", type=int, default=224)
    parser.add_argument("--global-size", type=int, default=224)
    parser.add_argument("--context-scale", type=float, default=1.35)
    parser.add_argument("--lr-backbone", type=float, default=5e-5)
    parser.add_argument("--lr-head", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--focal-gamma", type=float, default=1.25)
    parser.add_argument("--bg-loss-weight", type=float, default=0.40)
    parser.add_argument("--warm-start-batches", type=int, default=80)
    parser.add_argument("--resume", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--no-graph-bank", action="store_true")
    parser.add_argument("--crop-chunk-size", type=int, default=64)
    parser.add_argument("--eval-hflip-tta", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--blend-dirs", nargs="+", default=None, help="Blend multiple finished expert output dirs.")
    parser.add_argument("--blend-weights", nargs="*", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root) if args.data_root else None
    out_dir = Path(args.output_dir)

    if args.blend_dirs:
        if data_root is None:
            raise ValueError("--data-root is required when --blend-dirs is set")
        blend_scored_npz_paths(
            npz_paths=[Path(p) for p in args.blend_dirs],
            weights=args.blend_weights,
            val_gt_json=data_root / "annotations" / "val_coco.json",
            test_gt_json=data_root / "annotations" / "test_coco.json",
            out_dir=out_dir,
        )
        return

    if data_root is None or args.proposals_dir is None:
        raise ValueError("--data-root and --proposals-dir are required unless --blend-dirs is set")

    train_crop_graph(
        data_root=data_root,
        proposals_dir=Path(args.proposals_dir),
        output_dir=out_dir,
        backbone=args.backbone,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        crop_size=args.crop_size,
        global_size=args.global_size,
        context_scale=args.context_scale,
        lr_backbone=args.lr_backbone,
        lr_head=args.lr_head,
        weight_decay=args.weight_decay,
        bg_loss_weight=args.bg_loss_weight,
        focal_gamma=args.focal_gamma,
        warm_start_batches=args.warm_start_batches,
        seed=args.seed,
        resume=args.resume,
        drive_dir=Path(args.drive_dir) if args.drive_dir else None,
        grad_checkpoint=args.grad_checkpoint,
        use_graph_bank=not args.no_graph_bank,
        crop_chunk_size=args.crop_chunk_size,
        eval_hflip_tta=args.eval_hflip_tta,
        eval_only=args.eval_only,
        checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
    )


if __name__ == "__main__":
    main()
