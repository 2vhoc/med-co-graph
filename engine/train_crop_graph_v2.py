"""Train, evaluate, or blend Stage-2 CropGraphClassifierV2 (Residual Dual-Branch + C_AB + Spatial Graph)."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from pycocotools.coco import COCO
from torch.utils.data import DataLoader
from torchvision.ops import box_iou, nms
from tqdm import tqdm

from engine.async_drive_sync import AsyncDriveSync
from engine.coco_metrics import evaluate_coco_metrics, save_coco_predictions
from engine.train_crop_graph import (
    ImageProposalCropDataset,
    _atomic_json_save,
    _atomic_torch_save,
    _fast_coco_map50,
    _resolve_amp_dtype,
    _resolve_resume_path,
    set_seed,
)
from models.crop_graph_v2 import CropGraphClassifierV2
from models.graph_bank import build_cooccurrence_graph_from_coco


def _normalize_boxes(boxes_xyxy: torch.Tensor, w_img: float, h_img: float) -> torch.Tensor:
    if boxes_xyxy.numel() == 0:
        return torch.zeros((0, 4), dtype=torch.float32)
    w_safe = max(1.0, float(w_img))
    h_safe = max(1.0, float(h_img))
    out = boxes_xyxy.clone().to(dtype=torch.float32)
    out[:, [0, 2]] = (out[:, [0, 2]] / w_safe).clamp(0.0, 1.0)
    out[:, [1, 3]] = (out[:, [1, 3]] / h_safe).clamp(0.0, 1.0)
    return out


class ImageProposalCropDatasetV2(ImageProposalCropDataset):
    """Extends ImageProposalCropDataset with normalized box coordinates `boxes_norm` for spatial attention."""

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        import random

        from PIL import Image, ImageEnhance
        from torchvision.transforms import functional as TF

        from models.crop_graph_classifier import crop_boxes_from_pil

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
            boxes_norm_t = _normalize_boxes(boxes_t, w_img, h_img)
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
                "boxes_norm": boxes_norm_t,
                "targets": targets_t,
            }

        props = sorted(self.props_by_img.get(img_id, []), key=lambda item: -item[2])[
            : self.eval_max_proposals_per_img
        ]
        if props:
            boxes_t = torch.tensor([p[0] for p in props], dtype=torch.float32)
            cls_t = torch.tensor([p[1] for p in props], dtype=torch.long)
            scores_t = torch.tensor([p[2] for p in props], dtype=torch.float32)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            cls_t = torch.zeros((0,), dtype=torch.long)
            scores_t = torch.zeros((0,), dtype=torch.float32)

        boxes_norm_t = _normalize_boxes(boxes_t, w_img, h_img)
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
            "boxes_norm": boxes_norm_t,
            "boxes": boxes_t,
            "cls_idx": cls_t,
            "p_det": scores_t,
        }


def crop_collate_fn_v2(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    global_imgs = torch.stack([b["global_img"] for b in batch], dim=0)
    crops_list: List[torch.Tensor] = []
    geo_list: List[torch.Tensor] = []
    bnorm_list: List[torch.Tensor] = []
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
        bnorm_list.append(b["boxes_norm"])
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
        "boxes_norm": torch.cat(bnorm_list, dim=0) if bnorm_list else torch.zeros((0, 4), dtype=torch.float32),
        "crop_img_idx": torch.cat(idx_list, dim=0) if idx_list else torch.zeros((0,), dtype=torch.long),
    }
    if is_train:
        num_c = batch[0]["targets"].size(1)
        out["targets"] = (
            torch.cat(targets_list, dim=0) if targets_list else torch.zeros((0, num_c), dtype=torch.float32)
        )
    else:
        out["boxes"] = torch.cat(boxes_list, dim=0) if boxes_list else torch.zeros((0, 4), dtype=torch.float32)
        out["cls_idx"] = torch.cat(cls_list, dim=0) if cls_list else torch.zeros((0,), dtype=torch.long)
        out["p_det"] = torch.cat(p_det_list, dim=0) if p_det_list else torch.zeros((0,), dtype=torch.float32)
        out["image_ids"] = torch.cat(img_id_list, dim=0) if img_id_list else torch.zeros((0,), dtype=torch.long)
    return out


def _forward_chunked_crops_v2(
    model: CropGraphClassifierV2,
    crops: torch.Tensor,
    global_imgs: torch.Tensor,
    crop_img_idx: torch.Tensor,
    geo_feats: torch.Tensor,
    boxes_norm: torch.Tensor,
    crop_chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunk the heavy visual crop encoder while preserving full per-image spatial cross-region attention."""
    num_comp = len(model.graph_spec.composite_pairs) if model.graph_bank is not None else 0
    if crops.size(0) == 0:
        return (
            crops.new_zeros((0, model.num_classes)),
            crops.new_zeros((0,)),
            crops.new_zeros((0, num_comp)),
        )

    f_global_all = model.encoder(global_imgs)
    h_parts: List[torch.Tensor] = []
    m = crops.size(0)
    for start in range(0, m, crop_chunk_size):
        end = min(m, start + crop_chunk_size)
        f_crop = model.encoder(crops[start:end])
        f_global = f_global_all[crop_img_idx[start:end]]
        f_geo = model.geo_mlp(geo_feats[start:end])
        h_parts.append(model.fusion(torch.cat([f_crop, f_global, f_geo], dim=-1)))
    h = torch.cat(h_parts, dim=0)

    logits, aux = model.apply_spatial_and_classify(h, boxes_norm=boxes_norm, crop_img_idx=crop_img_idx)
    bg_logit = aux.get("bg_logit")
    if bg_logit is None:
        bg_logit = logits.new_full((logits.size(0),), -10.0)
    comp_logits = aux.get("comp_logits")
    if comp_logits is None:
        comp_logits = logits.new_zeros((logits.size(0), num_comp))
    return logits, bg_logit, comp_logits


def _flip_boxes_norm(boxes_norm: torch.Tensor) -> torch.Tensor:
    out = boxes_norm.clone()
    x1 = 1.0 - boxes_norm[:, 2]
    x2 = 1.0 - boxes_norm[:, 0]
    out[:, 0] = x1
    out[:, 2] = x2
    return out


@torch.no_grad()
def predict_scored_proposals_v2(
    model: CropGraphClassifierV2,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
    crop_chunk_size: int = 64,
    eval_hflip_tta: bool = False,
) -> Dict[str, np.ndarray]:
    model.eval()
    comp_pairs = list(model.graph_spec.composite_pairs) if model.graph_bank is not None else []
    num_comp = len(comp_pairs)
    comp_pairs_arr = (
        np.array(comp_pairs, dtype=np.int64) if num_comp > 0 else np.zeros((0, 2), dtype=np.int64)
    )

    img_ids_all: List[np.ndarray] = []
    boxes_all: List[np.ndarray] = []
    cls_all: List[np.ndarray] = []
    p_det_all: List[np.ndarray] = []
    p_gb_all: List[np.ndarray] = []
    p_bg_all: List[np.ndarray] = []
    p_comp_all: List[np.ndarray] = []
    amp_dtype = _resolve_amp_dtype(device)

    for batch in tqdm(loader, desc="[Eval v2] Stage-2 Crops", leave=False):
        if batch["crops"].size(0) == 0:
            continue
        crops = batch["crops"].to(device, non_blocking=True)
        global_imgs = batch["global_imgs"].to(device, non_blocking=True)
        crop_img_idx = batch["crop_img_idx"].to(device, non_blocking=True)
        geo_feats = batch["geo_feats"].to(device, non_blocking=True)
        boxes_norm = batch["boxes_norm"].to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")
        ):
            logits, bg_logits, comp_logits = _forward_chunked_crops_v2(
                model, crops, global_imgs, crop_img_idx, geo_feats, boxes_norm, crop_chunk_size=crop_chunk_size
            )
            p_gb_t = torch.sigmoid(logits.float())
            p_bg_t = torch.sigmoid(bg_logits.float())
            p_comp_t = torch.sigmoid(comp_logits.float()) if num_comp > 0 else p_gb_t.new_zeros((p_gb_t.size(0), 0))

            if eval_hflip_tta:
                crops_f = torch.flip(crops, dims=[-1])
                global_f = torch.flip(global_imgs, dims=[-1])
                geo_f = geo_feats.clone()
                geo_f[:, 0] = 1.0 - geo_f[:, 0]
                bnorm_f = _flip_boxes_norm(boxes_norm)
                logits_f, bg_f, comp_f = _forward_chunked_crops_v2(
                    model, crops_f, global_f, crop_img_idx, geo_f, bnorm_f, crop_chunk_size=crop_chunk_size
                )
                p_gb_t = 0.5 * (p_gb_t + torch.sigmoid(logits_f.float()))
                p_bg_t = 0.5 * (p_bg_t + torch.sigmoid(bg_f.float()))
                if num_comp > 0:
                    p_comp_t = 0.5 * (p_comp_t + torch.sigmoid(comp_f.float()))

        img_ids_all.append(batch["image_ids"].numpy())
        boxes_all.append(batch["boxes"].numpy())
        cls_all.append(batch["cls_idx"].numpy())
        p_det_all.append(batch["p_det"].numpy())
        p_gb_all.append(p_gb_t.cpu().numpy())
        p_bg_all.append(p_bg_t.cpu().numpy())
        p_comp_all.append(p_comp_t.cpu().numpy())

    if not img_ids_all:
        num_c = model.num_classes
        return {
            "image_ids": np.zeros((0,), dtype=np.int64),
            "boxes": np.zeros((0, 4), dtype=np.float32),
            "cls_idx": np.zeros((0,), dtype=np.int64),
            "p_det": np.zeros((0,), dtype=np.float32),
            "p_gb": np.zeros((0, num_c), dtype=np.float32),
            "p_bg": np.zeros((0,), dtype=np.float32),
            "p_comp": np.zeros((0, num_comp), dtype=np.float32),
            "composite_pairs": comp_pairs_arr,
        }

    return {
        "image_ids": np.concatenate(img_ids_all, axis=0),
        "boxes": np.concatenate(boxes_all, axis=0),
        "cls_idx": np.concatenate(cls_all, axis=0),
        "p_det": np.concatenate(p_det_all, axis=0),
        "p_gb": np.concatenate(p_gb_all, axis=0),
        "p_bg": np.concatenate(p_bg_all, axis=0),
        "p_comp": np.concatenate(p_comp_all, axis=0),
        "composite_pairs": comp_pairs_arr,
    }


def build_fused_predictions_v2(
    scored: Dict[str, np.ndarray],
    idx_to_cat_id: Dict[int, int],
    w_cls: float = 0.50,
    gamma_bg: float = 0.0,
    rescue_thresh: Optional[float] = None,
    comp_rescue_thresh: Optional[float] = None,
    rescue_min_pdet: float = 0.15,
    nms_iou: float = 0.60,
    max_det: int = 300,
    min_score: float = 0.005,
) -> List[Dict[str, Any]]:
    """Fuse Stage-1 detector scores with Stage-2 GraphBank v2 probabilities + P(C_AB) rescue."""
    img_ids = scored["image_ids"]
    if len(img_ids) == 0:
        return []

    boxes = scored["boxes"]
    cls_idx = scored["cls_idx"]
    p_det = np.clip(scored["p_det"], 1e-6, 1.0)
    p_gb = np.clip(scored["p_gb"], 1e-6, 1.0)
    p_fg = np.clip(1.0 - scored["p_bg"], 1e-6, 1.0)
    p_comp = scored.get("p_comp")
    comp_pairs = scored.get("composite_pairs")
    num_classes = p_gb.shape[1]

    # Pre-index composite pairs by member class
    comp_by_cls: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    if p_comp is not None and comp_pairs is not None and len(comp_pairs) > 0 and p_comp.shape[1] == len(comp_pairs):
        for k, pair in enumerate(comp_pairs.tolist()):
            a, b = int(pair[0]), int(pair[1])
            comp_by_cls[a].append((k, b))
            comp_by_cls[b].append((k, a))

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
        existing_by_cls: Dict[int, List[List[float]]] = defaultdict(list)

        for i in indices:
            sc = float(fused_scores[i])
            if sc >= min_score:
                bx = boxes[i].tolist()
                cl = int(cls_idx[i])
                b_list.append(bx)
                s_list.append(sc)
                c_list.append(cl)
                existing_by_cls[cl].append(bx)

        if (rescue_thresh is not None or comp_rescue_thresh is not None) and len(b_list) > 0:
            def _try_add(box_xyxy: List[float], c2: int, cand_score: float) -> None:
                if cand_score < min_score:
                    return
                existing = existing_by_cls.get(c2, [])
                if existing:
                    ious = box_iou(
                        torch.tensor([box_xyxy], dtype=torch.float32),
                        torch.tensor(existing, dtype=torch.float32),
                    )
                    if float(ious.max().item()) >= 0.50:
                        return
                b_list.append(box_xyxy)
                s_list.append(cand_score)
                c_list.append(c2)
                existing_by_cls[c2].append(box_xyxy)

            for i in indices:
                if float(p_det[i]) < rescue_min_pdet:
                    continue
                fg_factor = float(p_fg[i] ** gamma_bg)
                box_xyxy = boxes[i].tolist()
                orig_c = int(cls_idx[i])

                # 1. Direct P(C_AB) composite rescue (Upgrade 4)
                if comp_rescue_thresh is not None and comp_by_cls.get(orig_c):
                    for k, other_c in comp_by_cls[orig_c]:
                        pc = float(p_comp[i, k]) * fg_factor
                        if pc >= comp_rescue_thresh:
                            s2_eff = float(np.clip(0.5 * (float(p_gb[i, other_c]) + float(p_comp[i, k])) * fg_factor, 1e-6, 1.0))
                            cand_score = float((float(p_det[i]) ** (1.0 - w_cls)) * (s2_eff ** w_cls))
                            _try_add(box_xyxy, other_c, cand_score)

                # 2. Standard single-class co-occurrence rescue
                if rescue_thresh is not None:
                    for c2 in range(num_classes):
                        if c2 == orig_c:
                            continue
                        s2 = float(p_gb[i, c2] * fg_factor)
                        if s2 < rescue_thresh:
                            continue
                        cand_score = float((float(p_det[i]) ** (1.0 - w_cls)) * (s2 ** w_cls))
                        _try_add(box_xyxy, c2, cand_score)

        if not b_list:
            continue

        b_t = torch.tensor(b_list, dtype=torch.float32)
        s_t = torch.tensor(s_list, dtype=torch.float32)
        c_t = torch.tensor(c_list, dtype=torch.long)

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


def search_fusion_hyperparams_v2(
    scored_val: Dict[str, np.ndarray],
    val_gt_json: Path,
    idx_to_cat_id: Dict[int, int],
    nms_iou: float = 0.60,
    max_det: int = 300,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(val_gt_json))

    best_map50 = -1.0
    best_cfg: Dict[str, Any] = {
        "w_cls": 0.50,
        "gamma_bg": 0.0,
        "rescue_thresh": None,
        "comp_rescue_thresh": None,
    }
    best_preds: List[Dict[str, Any]] = []

    for w_cls in (0.25, 0.35, 0.40, 0.45, 0.50, 0.55, 0.65):
        for gamma_bg in (0.0, 0.25, 0.50, 0.75):
            preds = build_fused_predictions_v2(
                scored_val,
                idx_to_cat_id=idx_to_cat_id,
                w_cls=w_cls,
                gamma_bg=gamma_bg,
                rescue_thresh=None,
                comp_rescue_thresh=None,
                nms_iou=nms_iou,
                max_det=max_det,
            )
            m50 = _fast_coco_map50(coco_gt, preds)
            if m50 > best_map50:
                best_map50 = m50
                best_cfg = {
                    "w_cls": w_cls,
                    "gamma_bg": gamma_bg,
                    "rescue_thresh": None,
                    "comp_rescue_thresh": None,
                }
                best_preds = preds

    base_w = best_cfg["w_cls"]
    base_g = best_cfg["gamma_bg"]

    # Check standard single-class rescue
    for rescue_thr in (0.55, 0.65, 0.75):
        preds_r = build_fused_predictions_v2(
            scored_val,
            idx_to_cat_id=idx_to_cat_id,
            w_cls=base_w,
            gamma_bg=base_g,
            rescue_thresh=rescue_thr,
            comp_rescue_thresh=None,
            nms_iou=nms_iou,
            max_det=max_det,
        )
        m50_r = _fast_coco_map50(coco_gt, preds_r)
        if m50_r > best_map50 + 1e-4:
            best_map50 = m50_r
            best_cfg = {
                "w_cls": base_w,
                "gamma_bg": base_g,
                "rescue_thresh": rescue_thr,
                "comp_rescue_thresh": None,
            }
            best_preds = preds_r

    # Check P(C_AB) composite rescue (alone and combined with best single-class rescue)
    p_comp = scored_val.get("p_comp")
    if p_comp is not None and p_comp.ndim == 2 and p_comp.shape[1] > 0:
        cand_single_list = [None, best_cfg["rescue_thresh"]] if best_cfg["rescue_thresh"] is not None else [None]
        for s_thr in cand_single_list:
            for c_thr in (0.30, 0.40, 0.50, 0.60, 0.70):
                preds_c = build_fused_predictions_v2(
                    scored_val,
                    idx_to_cat_id=idx_to_cat_id,
                    w_cls=base_w,
                    gamma_bg=base_g,
                    rescue_thresh=s_thr,
                    comp_rescue_thresh=c_thr,
                    nms_iou=nms_iou,
                    max_det=max_det,
                )
                m50_c = _fast_coco_map50(coco_gt, preds_c)
                if m50_c > best_map50 + 1e-4:
                    best_map50 = m50_c
                    best_cfg = {
                        "w_cls": base_w,
                        "gamma_bg": base_g,
                        "rescue_thresh": s_thr,
                        "comp_rescue_thresh": c_thr,
                    }
                    best_preds = preds_c

    best_cfg["val_map50_fast"] = round(best_map50, 2)
    return best_cfg, best_preds


@torch.no_grad()
def run_crop_warm_start_v2(
    model: CropGraphClassifierV2,
    train_loader: DataLoader,
    device: torch.device,
    max_batches: int = 80,
    seed: int = 42,
) -> Dict[int, int]:
    assert model.graph_bank is not None
    was_training = model.training
    model.eval()
    merged: Dict[int, List[torch.Tensor]] = defaultdict(list)

    for b_idx, batch in enumerate(tqdm(train_loader, desc="[Warm-Start v2] Extracting Crops", leave=False)):
        if b_idx >= max_batches:
            break
        if batch["crops"].size(0) == 0:
            continue
        crops = batch["crops"].to(device, non_blocking=True)
        global_imgs = batch["global_imgs"].to(device, non_blocking=True)
        crop_img_idx = batch["crop_img_idx"].to(device, non_blocking=True)
        geo_feats = batch["geo_feats"].to(device, non_blocking=True)
        boxes_norm = batch["boxes_norm"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)

        f_global_all = model.encoder(global_imgs)
        h_parts: List[torch.Tensor] = []
        m = crops.size(0)
        for s in range(0, m, 128):
            e = min(m, s + 128)
            f_c = model.encoder(crops[s:e])
            f_g = f_global_all[crop_img_idx[s:e]]
            f_geo = model.geo_mlp(geo_feats[s:e])
            h_parts.append(model.fusion(torch.cat([f_c, f_g, f_geo], dim=-1)))
        h = torch.cat(h_parts, dim=0)
        if model.spatial_graph is not None:
            h = model.spatial_graph(h, boxes_norm=boxes_norm, crop_img_idx=crop_img_idx)
        h_cpu = h.cpu()
        node_targets = model.graph_bank.build_node_targets(targets).cpu()

        for v in range(model.graph_bank.num_nodes):
            mask = node_targets[:, v] > 0.5
            if mask.any():
                cur = len(merged[v])
                if cur < 2000:
                    merged[v].extend(h_cpu[mask][: max(0, 2000 - cur)].unbind(0))

    features_by_node = {v: torch.stack(vecs, dim=0) for v, vecs in merged.items() if len(vecs) > 0}
    counts = model.graph_bank.warm_start_from_features(features_by_node, seed=seed)
    if was_training:
        model.train()
    return counts


@torch.no_grad()
def _benchmark_crop_model_v2(
    model: CropGraphClassifierV2,
    crop_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    model.eval()
    gflops: Optional[float] = None
    dummy_crops = torch.rand(12, 3, crop_size, crop_size, device=device)
    dummy_global = torch.rand(1, 3, crop_size, crop_size, device=device)
    dummy_idx = torch.zeros((12,), dtype=torch.long, device=device)
    dummy_geo = torch.rand(12, 8, device=device)
    dummy_bnorm = torch.tensor(
        [[0.1, 0.1, 0.4, 0.4]] * 12, dtype=torch.float32, device=device
    )

    try:
        import thop  # type: ignore

        macs, _ = thop.profile(
            model, inputs=(dummy_crops, dummy_global, dummy_idx, dummy_geo, dummy_bnorm), verbose=False
        )
        gflops = float(macs * 2.0 / 1e9)
    except Exception:
        gflops = None

    for _ in range(3):
        _ = model(dummy_crops, dummy_global, dummy_idx, dummy_geo, dummy_bnorm)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(15):
        _ = model(dummy_crops, dummy_global, dummy_idx, dummy_geo, dummy_bnorm)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    fps = float(15.0 / max(1e-6, time.perf_counter() - t0))

    return {
        "params_M": round(total_params / 1e6, 3),
        "trainable_params_M": round(trainable_params / 1e6, 3),
        "gflops_12crops": round(gflops, 3) if gflops is not None else None,
        "fps_12crops": round(fps, 2),
    }


def blend_scored_npz_paths_v2(
    npz_paths: Sequence[Path],
    weights: Optional[Sequence[float]],
    val_gt_json: Path,
    test_gt_json: Path,
    out_dir: Path,
    nms_iou: float = 0.60,
    max_det: int = 300,
    score_thresh_pr: float = 0.25,
) -> Dict[str, Any]:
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
        has_comp = (
            "p_comp" in base
            and base["p_comp"].ndim == 2
            and base["p_comp"].shape[1] > 0
            and all("p_comp" in it and it["p_comp"].shape == base["p_comp"].shape for it in items)
        )
        p_comp_blend = np.zeros_like(base["p_comp"], dtype=np.float64) if has_comp else None

        for item, wt in zip(items, w_arr):
            if len(item["image_ids"]) != len(base["image_ids"]):
                raise ValueError(f"Mismatched proposal counts across experts in {split_name}")
            p_gb_blend += wt * item["p_gb"].astype(np.float64)
            p_bg_blend += wt * item["p_bg"].astype(np.float64)
            if p_comp_blend is not None:
                p_comp_blend += wt * item["p_comp"].astype(np.float64)

        out = {
            "image_ids": base["image_ids"],
            "boxes": base["boxes"],
            "cls_idx": base["cls_idx"],
            "p_det": base["p_det"],
            "p_gb": p_gb_blend.astype(np.float32),
            "p_bg": p_bg_blend.astype(np.float32),
            "p_comp": (
                p_comp_blend.astype(np.float32)
                if p_comp_blend is not None
                else np.zeros((len(base["image_ids"]), 0), dtype=np.float32)
            ),
            "composite_pairs": (
                base["composite_pairs"]
                if ("composite_pairs" in base and has_comp)
                else np.zeros((0, 2), dtype=np.int64)
            ),
        }
        return out

    scored_val = _load_and_blend("val")
    scored_test = _load_and_blend("test")

    fusion_cfg, val_preds = search_fusion_hyperparams_v2(
        scored_val, val_gt_json, idx_to_cat_id, nms_iou=nms_iou, max_det=max_det
    )
    test_preds = build_fused_predictions_v2(
        scored_test,
        idx_to_cat_id=idx_to_cat_id,
        w_cls=float(fusion_cfg["w_cls"]),
        gamma_bg=float(fusion_cfg["gamma_bg"]),
        rescue_thresh=fusion_cfg.get("rescue_thresh"),
        comp_rescue_thresh=fusion_cfg.get("comp_rescue_thresh"),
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
        "version": "v2",
        "experts": [str(p) for p in npz_paths],
        "expert_weights": [round(float(w), 4) for w in w_arr.tolist()],
        "fusion_cfg": fusion_cfg,
        "val": val_metrics,
        "test": test_metrics,
    }
    _atomic_json_save(summary, out_dir / "blend_summary.json")
    print(
        f"[Blend v2] Val mAP@0.5={val_metrics['mAP_50']} ({val_metrics['mAP_50_95']}) | "
        f"Test mAP@0.5={test_metrics['mAP_50']} ({test_metrics['mAP_50_95']}) | fusion={fusion_cfg}",
        flush=True,
    )
    return summary


def train_crop_graph_v2(
    data_root: Path,
    proposals_dir: Path,
    output_dir: Path,
    backbone: str = "convnext_base.fb_in22k_ft_in1k_384",
    epochs: int = 12,
    patience: int = 4,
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
    bg_loss_weight: float = 0.40,
    comp_loss_weight: float = 0.50,
    comp_pos_weight: float = 2.0,
    focal_gamma: float = 1.25,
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
) -> Dict[str, Any]:
    set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = _resolve_amp_dtype(device)

    train_coco = data_root / "annotations" / "train_coco.json"
    val_coco = data_root / "annotations" / "val_coco.json"
    test_coco = data_root / "annotations" / "test_coco.json"
    train_img_dir = data_root / "train_data" / "train"
    val_img_dir = data_root / "train_data" / "train"
    test_img_dir = data_root / "test_data" / "test"

    train_props = proposals_dir / "train_proposals.json"
    val_props = proposals_dir / "val_wbf_preds.json"
    test_props = proposals_dir / "test_wbf_preds.json"

    val_ds = ImageProposalCropDatasetV2(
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
        collate_fn=crop_collate_fn_v2,
        pin_memory=(device.type == "cuda"),
    )

    test_loader = None
    if test_coco.exists() and test_props.exists():
        test_ds = ImageProposalCropDatasetV2(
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
            collate_fn=crop_collate_fn_v2,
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

    model = CropGraphClassifierV2(
        graph_spec=graph_spec,
        backbone_name=backbone,
        pretrained=pretrained,
        feat_dim=256 if use_dummy_backbone else 512,
        num_prototypes=5,
        proj_dim=64 if use_dummy_backbone else 256,
        gnn_dim=64 if use_dummy_backbone else 128,
        spatial_attn_dim=64 if use_dummy_backbone else 192,
        num_heads=4,
        gnn_layers=2,
        ema_momentum=0.99,
        proto_temp=0.10,
        proto_score_temp=0.25,
        dropout=0.25,
        drop_path_rate=0.2,
        use_dummy_backbone=use_dummy_backbone,
        grad_checkpoint=grad_checkpoint,
        use_graph_bank=use_graph_bank,
    ).to(device)

    train_ds = ImageProposalCropDatasetV2(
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
        collate_fn=crop_collate_fn_v2,
        pin_memory=(device.type == "cuda"),
    )

    backbone_params = list(model.encoder.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad]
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
    best_fusion_cfg: Dict[str, Any] = {
        "w_cls": 0.50,
        "gamma_bg": 0.0,
        "rescue_thresh": None,
        "comp_rescue_thresh": None,
    }
    no_improve_epochs = 0
    history: List[Dict[str, Any]] = []

    resume_ckpt_path = _resolve_resume_path(resume, output_dir, drive_dir)
    if resume_ckpt_path is not None:
        print(f"[Resume v2] Loading checkpoint from {resume_ckpt_path}", flush=True)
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
        if use_graph_bank:
            counts = run_crop_warm_start_v2(model, train_loader, device=device, max_batches=warm_start_batches, seed=seed)
            print(f"[Warm-Start v2] Initialized prototypes across {len(counts)}/{graph_spec.num_nodes} nodes", flush=True)
        else:
            print("[Warm-Start v2] Skipped (--no-graph-bank)", flush=True)

    (output_dir / "scored_proposals").mkdir(parents=True, exist_ok=True)
    (output_dir / "coco_preds").mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics").mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        ep_losses: Dict[str, List[float]] = defaultdict(list)

        pbar = tqdm(train_loader, desc=f"[Stage-2 v2 {'GB' if use_graph_bank else 'NoBank'} {backbone}] Ep {epoch}/{epochs}", leave=False)
        for batch in pbar:
            if batch["crops"].size(0) == 0:
                continue
            crops = batch["crops"].to(device, non_blocking=True)
            global_imgs = batch["global_imgs"].to(device, non_blocking=True)
            crop_img_idx = batch["crop_img_idx"].to(device, non_blocking=True)
            geo_feats = batch["geo_feats"].to(device, non_blocking=True)
            boxes_norm = batch["boxes_norm"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits, aux = model(crops, global_imgs, crop_img_idx, geo_feats, boxes_norm=boxes_norm)
                loss_dict = model.compute_head_losses(
                    logits,
                    aux,
                    targets,
                    contrastive_weight=contrastive_weight,
                    diversity_weight=diversity_weight,
                    focal_gamma=focal_gamma,
                    bg_loss_weight=bg_loss_weight,
                    comp_loss_weight=comp_loss_weight,
                    comp_pos_weight=comp_pos_weight,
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

            for k in ("loss_total", "loss_cls", "loss_comp", "loss_con", "loss_div", "loss_bg"):
                ep_losses[k].append(float(loss_dict[k].item()))

        if model.graph_bank is not None:
            with torch.no_grad():
                g_gnn = float(model.graph_bank.gamma_gnn.mean().item())
                g_proto = float(model.graph_bank.gamma_proto.mean().item())
                a_ab = (
                    float(torch.nn.functional.softplus(model.graph_bank.comp_alpha_raw).mean().item())
                    if model.graph_bank.comp_alpha_raw is not None
                    else 0.0
                )
        else:
            g_gnn, g_proto, a_ab = 0.0, 0.0, 0.0

        scored_val = predict_scored_proposals_v2(
            model,
            val_loader,
            device=device,
            use_amp=use_amp,
            crop_chunk_size=crop_chunk_size,
            eval_hflip_tta=eval_hflip_tta,
        )
        fusion_cfg, val_preds = search_fusion_hyperparams_v2(
            scored_val, val_coco, val_ds.idx_to_cat_id, nms_iou=nms_iou, max_det=max_det
        )
        ep_pred_path = output_dir / "coco_preds" / f"val_preds_epoch_{epoch:03d}.json"
        save_coco_predictions(val_preds, ep_pred_path)
        val_metrics = evaluate_coco_metrics(val_coco, ep_pred_path, score_thresh_pr=score_thresh_pr)

        ep_rec = {
            "epoch": epoch,
            "loss_total": round(float(np.mean(ep_losses["loss_total"])) if ep_losses["loss_total"] else 0.0, 4),
            "loss_cls": round(float(np.mean(ep_losses["loss_cls"])) if ep_losses["loss_cls"] else 0.0, 4),
            "loss_comp": round(float(np.mean(ep_losses["loss_comp"])) if ep_losses["loss_comp"] else 0.0, 4),
            "loss_con": round(float(np.mean(ep_losses["loss_con"])) if ep_losses["loss_con"] else 0.0, 4),
            "loss_bg": round(float(np.mean(ep_losses["loss_bg"])) if ep_losses["loss_bg"] else 0.0, 4),
            "mean_gamma_gnn": round(g_gnn, 4),
            "mean_gamma_proto": round(g_proto, 4),
            "mean_alpha_ab": round(a_ab, 4),
            "fusion_cfg": fusion_cfg,
            "val": val_metrics,
        }
        history.append(ep_rec)
        _atomic_json_save(ep_rec, output_dir / "metrics" / f"val_metrics_epoch_{epoch:03d}.json")
        _atomic_json_save(history, output_dir / "history.json")

        val_m50 = float(val_metrics["mAP_50"])
        if val_m50 > best_map50:
            best_map50 = val_m50
            best_fusion_cfg = fusion_cfg
            no_improve_epochs = 0
            save_coco_predictions(val_preds, output_dir / "coco_preds" / "val_preds_best.json")
            _atomic_json_save({"val": val_metrics, "fusion_cfg": best_fusion_cfg}, output_dir / "metrics" / "val_metrics_best.json")
            np.savez_compressed(output_dir / "scored_proposals" / "val_scored_best.npz", **scored_val)
            _atomic_torch_save(
                {
                    "epoch": epoch,
                    "version": "v2",
                    "backbone": backbone,
                    "use_graph_bank": use_graph_bank,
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
                "version": "v2",
                "backbone": backbone,
                "use_graph_bank": use_graph_bank,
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
            f"[Ep {epoch:02d}/{epochs}] loss={ep_rec['loss_total']:.4f} (cls={ep_rec['loss_cls']:.4f} "
            f"comp={ep_rec['loss_comp']:.4f} con={ep_rec['loss_con']:.4f} bg={ep_rec['loss_bg']:.4f}) | "
            f"g_gnn={g_gnn:.3f} g_proto={g_proto:.3f} a_ab={a_ab:.3f} | "
            f"Val mAP@0.5={val_m50:.2f} (best={best_map50:.2f}) P={val_metrics['precision_pct']}% R={val_metrics['recall_pct']}% | "
            f"w={fusion_cfg['w_cls']} g_bg={fusion_cfg['gamma_bg']} r={fusion_cfg['rescue_thresh']} cr={fusion_cfg['comp_rescue_thresh']}",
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
            print(f"[EarlyStop v2] No Val mAP@0.5 improvement for {patience} epochs.", flush=True)
            break

    best_ckpt_path = output_dir / "checkpoints" / "best.pt"
    if best_ckpt_path.exists():
        best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state"])
        best_fusion_cfg = dict(best_ckpt.get("best_fusion_cfg", best_fusion_cfg))

    best_val_metrics = json.loads((output_dir / "metrics" / "val_metrics_best.json").read_text(encoding="utf-8"))["val"]
    test_metrics = None
    if test_loader is not None:
        scored_test = predict_scored_proposals_v2(
            model,
            test_loader,
            device=device,
            use_amp=use_amp,
            crop_chunk_size=crop_chunk_size,
            eval_hflip_tta=eval_hflip_tta,
        )
        np.savez_compressed(output_dir / "scored_proposals" / "test_scored_best.npz", **scored_test)
        test_preds = build_fused_predictions_v2(
            scored_test,
            idx_to_cat_id=val_ds.idx_to_cat_id,
            w_cls=float(best_fusion_cfg["w_cls"]),
            gamma_bg=float(best_fusion_cfg["gamma_bg"]),
            rescue_thresh=best_fusion_cfg.get("rescue_thresh"),
            comp_rescue_thresh=best_fusion_cfg.get("comp_rescue_thresh"),
            nms_iou=nms_iou,
            max_det=max_det,
        )
        test_pred_path = output_dir / "coco_preds" / "test_preds_best.json"
        save_coco_predictions(test_preds, test_pred_path)
        test_metrics = evaluate_coco_metrics(test_coco, test_pred_path, score_thresh_pr=score_thresh_pr)
        _atomic_json_save({"test": test_metrics, "fusion_cfg": best_fusion_cfg}, output_dir / "metrics" / "test_metrics_best.json")

    model_stats = _benchmark_crop_model_v2(model, crop_size=crop_size, device=device)
    summary = {
        "stage": "2_crop_graphbank_v2" if use_graph_bank else "2_crop_no_bank_v2",
        "version": "v2",
        "use_graph_bank": use_graph_bank,
        "backbone": backbone,
        "batch_size": batch_size,
        "lr_backbone": lr_backbone,
        "lr_head": lr_head,
        "comp_loss_weight": comp_loss_weight,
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
        f"[Done v2] {'GB' if use_graph_bank else 'NoBank'} ({backbone}): "
        f"Val mAP@0.5={best_val_metrics['mAP_50']} | Test mAP@0.5={test_metrics['mAP_50'] if test_metrics else 'N/A'}",
        flush=True,
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train or blend Stage-2 CropGraphClassifierV2.")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--proposals-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--drive-dir", type=str, default=None)
    parser.add_argument("--backbone", type=str, default="convnext_base.fb_in22k_ft_in1k_384")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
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
    parser.add_argument("--comp-loss-weight", type=float, default=0.50)
    parser.add_argument("--comp-pos-weight", type=float, default=2.0)
    parser.add_argument("--warm-start-batches", type=int, default=80)
    parser.add_argument("--resume", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--no-graph-bank", action="store_true")
    parser.add_argument("--crop-chunk-size", type=int, default=64)
    parser.add_argument("--eval-hflip-tta", action="store_true")
    parser.add_argument("--blend-dirs", nargs="+", default=None)
    parser.add_argument("--blend-weights", nargs="*", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root) if args.data_root else None
    out_dir = Path(args.output_dir)

    if args.blend_dirs:
        if data_root is None:
            raise ValueError("--data-root is required when --blend-dirs is set")
        blend_scored_npz_paths_v2(
            npz_paths=[Path(p) for p in args.blend_dirs],
            weights=args.blend_weights,
            val_gt_json=data_root / "annotations" / "val_coco.json",
            test_gt_json=data_root / "annotations" / "test_coco.json",
            out_dir=out_dir,
        )
        return

    if data_root is None or args.proposals_dir is None:
        raise ValueError("--data-root and --proposals-dir are required unless --blend-dirs is set")

    train_crop_graph_v2(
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
        comp_loss_weight=args.comp_loss_weight,
        comp_pos_weight=args.comp_pos_weight,
        focal_gamma=args.focal_gamma,
        warm_start_batches=args.warm_start_batches,
        seed=args.seed,
        resume=args.resume,
        drive_dir=Path(args.drive_dir) if args.drive_dir else None,
        grad_checkpoint=args.grad_checkpoint,
        use_graph_bank=not args.no_graph_bank,
        crop_chunk_size=args.crop_chunk_size,
        eval_hflip_tta=args.eval_hflip_tta,
    )


if __name__ == "__main__":
    main()
