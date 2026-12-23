"""COCO JSON export and metric evaluation (mAP@0.5, mAP@0.5:0.95, AP/disease, P/R)."""

from __future__ import annotations

import contextlib
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_iou


def save_coco_predictions(predictions: List[Dict[str, Any]], out_path: str | Path) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(predictions, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def _xywh_to_xyxy_tensor(boxes: List[List[float]]) -> torch.Tensor:
    if not boxes:
        return torch.zeros((0, 4), dtype=torch.float32)
    t = torch.tensor(boxes, dtype=torch.float32)
    t[:, 2] = t[:, 0] + t[:, 2]
    t[:, 3] = t[:, 1] + t[:, 3]
    return t


def _compute_pr_at_threshold(
    coco_gt_dict: Dict[str, Any],
    preds: List[Dict[str, Any]],
    score_thresh: float = 0.25,
    iou_thresh: float = 0.50,
) -> Dict[str, float]:
    gts_by_img_cls: Dict[tuple[int, int], List[List[float]]] = defaultdict(list)
    total_gt = 0
    for ann in coco_gt_dict.get("annotations", []):
        if ann.get("iscrowd", 0) != 0:
            continue
        gts_by_img_cls[(int(ann["image_id"]), int(ann["category_id"]))].append([float(v) for v in ann["bbox"]])
        total_gt += 1

    preds_filtered = [p for p in preds if float(p["score"]) >= score_thresh]
    preds_by_img_cls: Dict[tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
    for p in preds_filtered:
        preds_by_img_cls[(int(p["image_id"]), int(p["category_id"]))].append(p)

    tp = 0
    fp = 0
    matched_gt = 0

    all_keys = set(gts_by_img_cls.keys()) | set(preds_by_img_cls.keys())
    for key in all_keys:
        gt_boxes = _xywh_to_xyxy_tensor(gts_by_img_cls.get(key, []))
        pred_items = sorted(preds_by_img_cls.get(key, []), key=lambda x: -float(x["score"]))
        if not pred_items:
            continue
        if gt_boxes.size(0) == 0:
            fp += len(pred_items)
            continue

        pred_boxes = _xywh_to_xyxy_tensor([[float(v) for v in p["bbox"]] for p in pred_items])
        ious = box_iou(pred_boxes, gt_boxes)
        used_gt = set()
        for pi in range(pred_boxes.size(0)):
            best_iou = 0.0
            best_gi = -1
            for gi in range(gt_boxes.size(0)):
                if gi in used_gt:
                    continue
                val = float(ious[pi, gi].item())
                if val >= iou_thresh and val > best_iou:
                    best_iou = val
                    best_gi = gi
            if best_gi >= 0:
                used_gt.add(best_gi)
                tp += 1
                matched_gt += 1
            else:
                fp += 1

    fn = max(0, total_gt - matched_gt)
    precision = (100.0 * tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = (100.0 * tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision_pct": round(precision, 2),
        "recall_pct": round(recall, 2),
        "f1_pct": round(f1, 2),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
    }


def evaluate_coco_metrics(
    gt_json_path: str | Path,
    pred_json_path: str | Path,
    score_thresh_pr: float = 0.25,
    iou_thresh_pr: float = 0.50,
) -> Dict[str, Any]:
    """Compute mAP@0.5, mAP@0.5:0.95, AP per disease, and Precision/Recall (%)."""
    gt_dict = json.loads(Path(gt_json_path).read_text(encoding="utf-8"))
    preds = json.loads(Path(pred_json_path).read_text(encoding="utf-8"))
    categories = sorted(gt_dict.get("categories", []), key=lambda c: c["id"])

    pr_stats = _compute_pr_at_threshold(
        gt_dict, preds, score_thresh=score_thresh_pr, iou_thresh=iou_thresh_pr
    )

    if len(preds) == 0:
        return {
            "mAP_50": 0.0,
            "mAP_50_95": 0.0,
            "AP50_per_class": {c["name"]: 0.0 for c in categories},
            "AP50_95_per_class": {c["name"]: 0.0 for c in categories},
            "num_predictions": 0,
            **pr_stats,
        }

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(gt_json_path))
        coco_dt = coco_gt.loadRes(str(pred_json_path))
        coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    stats = coco_eval.stats
    map_50_95 = float(max(0.0, stats[0]))
    map_50 = float(max(0.0, stats[1]))

    # precision shape: (T=10 IoU thresholds, R=101 recall thresholds, K=categories, A=areas, M=maxDets)
    prec = coco_eval.eval["precision"]
    iou_thrs = coco_eval.params.iouThrs
    iou50_idx = int(np.argmin(np.abs(iou_thrs - 0.50)))

    ap50_per_class: Dict[str, float] = {}
    ap50_95_per_class: Dict[str, float] = {}
    cat_ids = coco_eval.params.catIds
    cat_id_to_name = {int(c["id"]): c["name"] for c in categories}

    for k_idx, cid in enumerate(cat_ids):
        name = cat_id_to_name.get(int(cid), str(cid))
        p_all = prec[:, :, k_idx, 0, -1]
        valid_all = p_all[p_all > -1]
        ap_all = float(valid_all.mean()) if valid_all.size > 0 else 0.0

        p_50 = prec[iou50_idx, :, k_idx, 0, -1]
        valid_50 = p_50[p_50 > -1]
        ap_50 = float(valid_50.mean()) if valid_50.size > 0 else 0.0

        ap50_per_class[name] = round(ap_50 * 100.0, 2)
        ap50_95_per_class[name] = round(ap_all * 100.0, 2)

    return {
        "mAP_50": round(map_50 * 100.0, 2),
        "mAP_50_95": round(map_50_95 * 100.0, 2),
        "AP50_per_class": ap50_per_class,
        "AP50_95_per_class": ap50_95_per_class,
        "num_predictions": len(preds),
        **pr_stats,
    }
