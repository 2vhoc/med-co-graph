"""COCO & Clinical X-ray Evaluation Engine.

Decouples model inference (saving standard `predictions_coco.json`) from metric computation
(`eval_summary.json`) so external models (YOLO26, DINO, Baseline) can be evaluated identically.
"""

from __future__ import annotations

import contextlib
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader
from torchvision.ops import box_iou
from tqdm.auto import tqdm

from models.detector import XRayNetBankDetector


@torch.no_grad()
def run_inference_to_coco(
    model: XRayNetBankDetector,
    data_loader: DataLoader,
    label_to_cat_id: Dict[int, int],
    device: torch.device,
    score_threshold: float = 0.05,
    output_json: Optional[str | Path] = None,
) -> List[dict]:
    """Run detector inference and return/save standard COCO detection results JSON."""
    was_training = model.training
    model.eval()
    results: List[dict] = []

    for images, targets in tqdm(data_loader, desc="[Eval] Inference", leave=False, dynamic_ncols=True):
        images_dev = [img.to(device) for img in images]
        outputs = model(images_dev)
        for out, tgt in zip(outputs, targets):
            img_id = int(tgt["image_id"].item())
            boxes = out["boxes"].detach().cpu().numpy()
            scores = out["scores"].detach().cpu().numpy()
            labels = out["labels"].detach().cpu().numpy()
            for box, score, lbl in zip(boxes, scores, labels):
                if float(score) < score_threshold or int(lbl) == 0:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box]
                w = max(0.0, x2 - x1)
                h = max(0.0, y2 - y1)
                if w <= 0.0 or h <= 0.0:
                    continue
                cat_id = int(label_to_cat_id[int(lbl)])
                results.append(
                    {
                        "image_id": img_id,
                        "category_id": cat_id,
                        "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                        "score": round(float(score), 6),
                    }
                )

    if was_training:
        model.train()

    if output_json is not None:
        out_p = Path(output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def _xywh_to_xyxy(boxes: List[List[float]]) -> torch.Tensor:
    if not boxes:
        return torch.zeros((0, 4), dtype=torch.float32)
    arr = torch.tensor(boxes, dtype=torch.float32)
    arr[:, 2] = arr[:, 0] + arr[:, 2]
    arr[:, 3] = arr[:, 1] + arr[:, 3]
    return arr


def _compute_clinical_metrics(
    coco_gt_dict: dict,
    preds_list: List[dict],
    iou_thresh: float = 0.5,
    conf_thresh: float = 0.30,
) -> Dict[str, Any]:
    """Compute confusion matrix, localized misclassification rate, F1, ECE, PR & FROC curves."""
    categories = sorted(coco_gt_dict["categories"], key=lambda c: c["id"])
    cat_id_to_idx = {c["id"]: i + 1 for i, c in enumerate(categories)}
    class_names = ["Background"] + [c["name"] for c in categories]
    num_classes = len(class_names)

    gts_by_img: Dict[int, List[dict]] = defaultdict(list)
    for ann in coco_gt_dict.get("annotations", []):
        gts_by_img[int(ann["image_id"])].append(ann)

    preds_by_img: Dict[int, List[dict]] = defaultdict(list)
    for pred in preds_list:
        preds_by_img[int(pred["image_id"])].append(pred)

    all_img_ids = [int(im["id"]) for im in coco_gt_dict["images"]]
    num_images = max(1, len(all_img_ids))

    # 1. Localized-box Misclassification & Confusion Matrix at conf_thresh
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    total_gt = 0
    localized_gt = 0
    localized_correct_cls = 0
    localized_misclassified = 0
    missed_gt = 0
    bg_false_positives = 0

    matched_scores: List[float] = []
    matched_correct: List[int] = []

    for img_id in all_img_ids:
        gt_anns = gts_by_img.get(img_id, [])
        img_preds = [p for p in preds_by_img.get(img_id, []) if float(p["score"]) >= conf_thresh]
        img_preds.sort(key=lambda p: p["score"], reverse=True)

        gt_boxes = _xywh_to_xyxy([a["bbox"] for a in gt_anns])
        gt_cls = [cat_id_to_idx[int(a["category_id"])] for a in gt_anns]
        pred_boxes = _xywh_to_xyxy([p["bbox"] for p in img_preds])
        pred_cls = [cat_id_to_idx[int(p["category_id"])] for p in img_preds]
        pred_scores = [float(p["score"]) for p in img_preds]

        total_gt += len(gt_anns)
        gt_matched_any = [False] * len(gt_anns)
        pred_matched_any = [False] * len(img_preds)

        if len(gt_anns) > 0 and len(img_preds) > 0:
            ious = box_iou(pred_boxes, gt_boxes).numpy()  # (P, G)
            # Class-agnostic localization check: best prediction overlapping each GT
            for g_idx in range(len(gt_anns)):
                best_p = int(np.argmax(ious[:, g_idx]))
                if ious[best_p, g_idx] >= iou_thresh:
                    localized_gt += 1
                    gt_matched_any[g_idx] = True
                    pred_matched_any[best_p] = True
                    p_c = pred_cls[best_p]
                    g_c = gt_cls[g_idx]
                    cm[g_c, p_c] += 1
                    matched_scores.append(pred_scores[best_p])
                    if p_c == g_c:
                        localized_correct_cls += 1
                        matched_correct.append(1)
                    else:
                        localized_misclassified += 1
                        matched_correct.append(0)
                else:
                    missed_gt += 1
                    cm[gt_cls[g_idx], 0] += 1

            for p_idx in range(len(img_preds)):
                if not pred_matched_any[p_idx] and ious[p_idx].max() < iou_thresh:
                    bg_false_positives += 1
                    cm[0, pred_cls[p_idx]] += 1
                    matched_scores.append(pred_scores[p_idx])
                    matched_correct.append(0)
        else:
            for g_c in gt_cls:
                missed_gt += 1
                cm[g_c, 0] += 1
            for p_idx, p_c in enumerate(pred_cls):
                bg_false_positives += 1
                cm[0, p_c] += 1
                matched_scores.append(pred_scores[p_idx])
                matched_correct.append(0)

    # Per-class Precision, Recall, F1 (excluding Background index 0)
    per_class_metrics = {}
    f1_list, prec_list, rec_list = [], [], []
    for c_idx in range(1, num_classes):
        tp = int(cm[c_idx, c_idx])
        fp = int(cm[:, c_idx].sum() - tp)
        fn = int(cm[c_idx, :].sum() - tp)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec) / max(1e-8, prec + rec)
        per_class_metrics[class_names[c_idx]] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": int(cm[c_idx, :].sum()),
        }
        if cm[c_idx, :].sum() > 0:
            prec_list.append(prec)
            rec_list.append(rec)
            f1_list.append(f1)

    # Expected Calibration Error (10 bins)
    ece = 0.0
    if matched_scores:
        scores_np = np.asarray(matched_scores, dtype=np.float64)
        corr_np = np.asarray(matched_correct, dtype=np.float64)
        bins = np.linspace(0.0, 1.0, 11)
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (scores_np >= lo) & (scores_np < hi if hi < 1.0 else scores_np <= hi)
            if mask.any():
                ece += float(mask.mean() * abs(corr_np[mask].mean() - scores_np[mask].mean()))

    # 2. FROC & Macro Precision-Recall across thresholds
    thresholds = np.round(np.linspace(0.05, 0.95, 19), 3).tolist()
    froc_points = []
    macro_pr_points = []
    for thr in thresholds:
        tp_total = 0
        fp_total = 0
        for img_id in all_img_ids:
            gt_anns = gts_by_img.get(img_id, [])
            img_preds = [p for p in preds_by_img.get(img_id, []) if float(p["score"]) >= thr]
            img_preds.sort(key=lambda p: p["score"], reverse=True)

            gt_boxes = _xywh_to_xyxy([a["bbox"] for a in gt_anns])
            gt_cls = [cat_id_to_idx[int(a["category_id"])] for a in gt_anns]
            used_gt = set()

            if len(gt_anns) > 0 and len(img_preds) > 0:
                pred_boxes = _xywh_to_xyxy([p["bbox"] for p in img_preds])
                ious = box_iou(pred_boxes, gt_boxes).numpy()
                for p_idx, pred in enumerate(img_preds):
                    p_c = cat_id_to_idx[int(pred["category_id"])]
                    best_g = -1
                    best_iou = iou_thresh
                    for g_idx, g_c in enumerate(gt_cls):
                        if g_idx not in used_gt and g_c == p_c and ious[p_idx, g_idx] >= best_iou:
                            best_iou = float(ious[p_idx, g_idx])
                            best_g = g_idx
                    if best_g >= 0:
                        used_gt.add(best_g)
                        tp_total += 1
                    else:
                        fp_total += 1
            else:
                fp_total += len(img_preds)

        sens = tp_total / max(1, total_gt)
        fp_per_img = fp_total / num_images
        prec_thr = tp_total / max(1, tp_total + fp_total)
        froc_points.append({"threshold": thr, "sensitivity": round(sens, 4), "fp_per_image": round(fp_per_img, 4)})
        macro_pr_points.append({"threshold": thr, "precision": round(prec_thr, 4), "recall": round(sens, 4)})

    return {
        "class_names": class_names,
        "confusion_matrix": cm.tolist(),
        "total_gt_lesions": int(total_gt),
        "localized_gt_lesions": int(localized_gt),
        "localized_cls_accuracy": round(localized_correct_cls / max(1, localized_gt), 4),
        "localized_misclassification_rate": round(localized_misclassified / max(1, localized_gt), 4),
        "missed_gt_rate": round(missed_gt / max(1, total_gt), 4),
        "bg_fp_per_image": round(bg_false_positives / num_images, 4),
        "macro_precision": round(float(np.mean(prec_list)) if prec_list else 0.0, 4),
        "macro_recall": round(float(np.mean(rec_list)) if rec_list else 0.0, 4),
        "macro_f1": round(float(np.mean(f1_list)) if f1_list else 0.0, 4),
        "ece": round(ece, 4),
        "per_class_clf": per_class_metrics,
        "froc_curve": froc_points,
        "pr_curve": macro_pr_points,
    }


def compute_coco_and_clinical_metrics(
    gt_coco_json: str | Path,
    predictions_coco_json: str | Path,
    model_name: str = "Model",
    output_summary_json: Optional[str | Path] = None,
    iou_eval_threshold: float = 0.5,
    conf_thresh: float = 0.30,
) -> Dict[str, Any]:
    """Evaluate a saved `predictions_coco.json` against ground-truth COCO JSON."""
    gt_dict = json.loads(Path(gt_coco_json).read_text(encoding="utf-8"))
    preds_list = json.loads(Path(predictions_coco_json).read_text(encoding="utf-8"))

    # Standard COCO evaluation
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        coco_gt = COCO(str(gt_coco_json))
        if len(preds_list) > 0:
            coco_dt = coco_gt.loadRes(preds_list)
            coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()
            stats = [float(s) for s in coco_eval.stats]
            precision_arr = coco_eval.eval["precision"]  # (T, R, K, A, M)
        else:
            stats = [0.0] * 12
            precision_arr = None

    categories = sorted(gt_dict["categories"], key=lambda c: c["id"])
    per_class_ap50: Dict[str, float] = {}
    per_class_ap50_95: Dict[str, float] = {}
    for k_idx, cat in enumerate(categories):
        if precision_arr is None:
            per_class_ap50[cat["name"]] = 0.0
            per_class_ap50_95[cat["name"]] = 0.0
            continue
        # T=0 corresponds to IoU=0.50; A=0 is all areas; M=2 is maxDets=100
        p50 = precision_arr[0, :, k_idx, 0, 2]
        p_all = precision_arr[:, :, k_idx, 0, 2]
        v50 = p50[p50 > -1]
        v_all = p_all[p_all > -1]
        per_class_ap50[cat["name"]] = round(float(v50.mean()) if v50.size else 0.0, 4)
        per_class_ap50_95[cat["name"]] = round(float(v_all.mean()) if v_all.size else 0.0, 4)

    clinical = _compute_clinical_metrics(
        gt_dict, preds_list, iou_thresh=iou_eval_threshold, conf_thresh=conf_thresh
    )

    summary: Dict[str, Any] = {
        "model_name": model_name,
        "gt_coco_json": str(gt_coco_json),
        "predictions_coco_json": str(predictions_coco_json),
        "coco_metrics": {
            "mAP_50_95": round(stats[0], 4),
            "mAP_50": round(stats[1], 4),
            "mAP_75": round(stats[2], 4),
            "mAP_small": round(stats[3], 4),
            "mAP_medium": round(stats[4], 4),
            "mAP_large": round(stats[5], 4),
            "AR_100": round(stats[8], 4),
        },
        "per_class_ap50": per_class_ap50,
        "per_class_ap50_95": per_class_ap50_95,
        "clinical_metrics": clinical,
    }

    if output_summary_json is not None:
        out_p = Path(output_summary_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


@torch.no_grad()
def export_roi_diagnostics(
    model: XRayProtoDetector,
    data_loader: DataLoader,
    class_names: Sequence[str],
    device: torch.device,
    output_json: str | Path,
    max_rois: int = 800,
) -> dict:
    """Export RoI embeddings before/after Network Bank + prototype vectors for t-SNE plots."""
    model.eval()
    h_list, h_ref_list, z_list = [], [], []
    gt_list, pred_list, alpha_list, iou_list = [], [], [], []
    collected = 0

    # Deterministic Johnson-Lindenstrauss projection (1024 -> 64) preserves pairwise geometry
    proj_mat: Optional[torch.Tensor] = None
    for images, targets in tqdm(data_loader, desc="[Eval] Inference", leave=False, dynamic_ncols=True):
        images_dev = [img.to(device) for img in images]
        targets_dev = [{k: v.to(device) for k, v in t.items()} for t in targets]
        batch = model.extract_candidate_rois(images_dev, targets_dev, max_per_image=32)
        h = batch["h"]
        if h.numel() == 0:
            continue
        if proj_mat is None:
            gen = torch.Generator(device="cpu").manual_seed(0)
            in_dim = h.size(1)
            out_dim = min(64, in_dim)
            proj_mat = (torch.randn(in_dim, out_dim, generator=gen) / np.sqrt(out_dim)).to(device)
        logits, h_refined, meta = model.classify_from_roi_features(h)
        preds = logits.argmax(dim=-1)

        h_list.append(torch.matmul(h, proj_mat).cpu().numpy())
        h_ref_list.append(torch.matmul(h_refined, proj_mat).cpu().numpy())
        z_list.append(meta["z"].cpu().numpy())
        gt_list.append(batch["gt_labels"].cpu().numpy())
        pred_list.append(preds.cpu().numpy())
        alpha_list.append(meta["alpha"].cpu().numpy())
        iou_list.append(batch["max_ious"].cpu().numpy())

        collected += h.size(0)
        if collected >= max_rois:
            break

    payload: Dict[str, Any] = {
        "class_names": list(class_names),
        "mode": model.mode,
    }
    if h_list:
        payload.update(
            {
                "h_raw_slice": np.concatenate(h_list, axis=0)[:max_rois].round(5).tolist(),
                "h_refined_slice": np.concatenate(h_ref_list, axis=0)[:max_rois].round(5).tolist(),
                "z_proj": np.concatenate(z_list, axis=0)[:max_rois].round(5).tolist(),
                "gt_labels": np.concatenate(gt_list, axis=0)[:max_rois].tolist(),
                "pred_labels": np.concatenate(pred_list, axis=0)[:max_rois].tolist(),
                "alpha_values": np.concatenate(alpha_list, axis=0)[:max_rois].round(4).tolist(),
                "max_ious": np.concatenate(iou_list, axis=0)[:max_rois].round(4).tolist(),
            }
        )
    else:
        payload.update({"z_proj": [], "gt_labels": [], "pred_labels": [], "alpha_values": [], "max_ious": []})

    if model.mode == "bank" and model.bank is not None:
        b_cls, b_sub = model.bank.get_normalized_banks()
        payload["class_bank"] = b_cls.detach().cpu().numpy().round(5).tolist()
        payload["sub_bank"] = b_sub.detach().cpu().numpy().round(5).tolist()
        payload["bank_include_background"] = bool(model.bank.include_background)

    out_p = Path(output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def evaluate_model(
    model: XRayNetBankDetector,
    data_loader: DataLoader,
    gt_coco_json: str | Path,
    label_to_cat_id: Dict[int, int],
    class_names: Sequence[str],
    output_dir: str | Path,
    model_name: str,
    device: torch.device,
    score_threshold: float = 0.05,
    iou_eval_threshold: float = 0.5,
    export_diagnostics: bool = True,
) -> Dict[str, Any]:
    """Run inference, compute all COCO & clinical metrics, and save reusable JSON artifacts."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / "predictions_coco.json"
    summary_path = out_dir / "eval_summary.json"
    diag_path = out_dir / "roi_diagnostics.json"

    run_inference_to_coco(
        model=model,
        data_loader=data_loader,
        label_to_cat_id=label_to_cat_id,
        device=device,
        score_threshold=score_threshold,
        output_json=preds_path,
    )
    summary = compute_coco_and_clinical_metrics(
        gt_coco_json=gt_coco_json,
        predictions_coco_json=preds_path,
        model_name=model_name,
        output_summary_json=summary_path,
        iou_eval_threshold=iou_eval_threshold,
    )
    if export_diagnostics:
        export_roi_diagnostics(
            model=model,
            data_loader=data_loader,
            class_names=class_names,
            device=device,
            output_json=diag_path,
        )
    return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Compute standardized COCO & Clinical X-ray metrics from predictions_coco.json"
    )
    parser.add_argument("--gt", required=True, help="Ground-truth COCO JSON path")
    parser.add_argument("--preds", required=True, help="Predictions COCO JSON path")
    parser.add_argument("--name", default="Model", help="Display model name for paper tables/plots")
    parser.add_argument("--out", required=True, help="Output eval_summary.json path")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--conf", type=float, default=0.30)
    args = parser.parse_args()

    summary = compute_coco_and_clinical_metrics(
        gt_coco_json=args.gt,
        predictions_coco_json=args.preds,
        model_name=args.name,
        output_summary_json=args.out,
        iou_eval_threshold=args.iou,
        conf_thresh=args.conf,
    )
    print(json.dumps(summary["coco_metrics"], indent=2))
    print(
        f"Localized Cls Acc: {summary['clinical_metrics']['localized_cls_accuracy']:.4f} | "
        f"MisCls Rate: {summary['clinical_metrics']['localized_misclassification_rate']:.4f} | "
        f"Macro F1: {summary['clinical_metrics']['macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()

