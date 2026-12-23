"""Multi-Scale + Horizontal-Flip TTA + Weighted Boxes Fusion (WBF) proposal extractor.

Supports 1 or more Ultralytics YOLO checkpoints and outputs standard COCO proposal JSONs
alongside COCO detection metrics and Oracle ceiling analysis.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_iou

from engine.coco_metrics import evaluate_coco_metrics, save_coco_predictions


def compute_oracle_audit(
    gt_json_path: Path,
    pred_json_path: Path,
    iou_thresh: float = 0.50,
) -> Dict[str, float]:
    """Compute proposal recall and Oracle mAP@0.5 ceiling with frozen boxes."""
    gt_dict = json.loads(gt_json_path.read_text(encoding="utf-8"))
    preds = json.loads(pred_json_path.read_text(encoding="utf-8"))

    gts_by_img: Dict[int, List[Tuple[int, List[float]]]] = defaultdict(list)
    total_gt = 0
    for ann in gt_dict.get("annotations", []):
        if ann.get("iscrowd", 0) != 0:
            continue
        x, y, w, h = [float(v) for v in ann["bbox"]]
        if w <= 1.0 or h <= 1.0:
            continue
        gts_by_img[int(ann["image_id"])].append((int(ann["category_id"]), [x, y, x + w, y + h]))
        total_gt += 1

    preds_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for p in preds:
        preds_by_img[int(p["image_id"])].append(p)

    recalled_agnostic = 0
    recalled_same_cls = 0
    oracle_preds: List[Dict[str, Any]] = []

    for img_id, gts in gts_by_img.items():
        gt_cats = torch.tensor([g[0] for g in gts], dtype=torch.long)
        gt_boxes = torch.tensor([g[1] for g in gts], dtype=torch.float32)

        img_preds = preds_by_img.get(img_id, [])
        if not img_preds:
            continue

        p_boxes = torch.tensor(
            [[p["bbox"][0], p["bbox"][1], p["bbox"][0] + p["bbox"][2], p["bbox"][1] + p["bbox"][3]] for p in img_preds],
            dtype=torch.float32,
        )
        p_cats = torch.tensor([int(p["category_id"]) for p in img_preds], dtype=torch.long)

        ious = box_iou(gt_boxes, p_boxes)  # (G, P)
        max_agnostic = ious.max(dim=1).values
        recalled_agnostic += int((max_agnostic >= iou_thresh).sum().item())

        same_cls_mask = gt_cats.unsqueeze(1) == p_cats.unsqueeze(0)
        ious_same = ious.masked_fill(~same_cls_mask, 0.0)
        max_same = ious_same.max(dim=1).values
        recalled_same_cls += int((max_same >= iou_thresh).sum().item())

        # Assign Oracle score = 1.0 if proposal matches a same-class GT at IoU >= 0.5 else 0.0
        p_max_same = ious_same.max(dim=0).values
        for p, max_iou_val in zip(img_preds, p_max_same.tolist()):
            if max_iou_val >= iou_thresh:
                oracle_preds.append(
                    {
                        "image_id": int(p["image_id"]),
                        "category_id": int(p["category_id"]),
                        "bbox": list(p["bbox"]),
                        "score": 1.0,
                    }
                )

    oracle_map50 = 0.0
    if oracle_preds:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=True) as tmp:
            json.dump(oracle_preds, tmp)
            tmp.flush()
            with contextlib.redirect_stdout(io.StringIO()):
                coco_gt = COCO(str(gt_json_path))
                coco_dt = coco_gt.loadRes(tmp.name)
                coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
                coco_eval.evaluate()
                coco_eval.accumulate()
                coco_eval.summarize()
                oracle_map50 = float(max(0.0, coco_eval.stats[1])) * 100.0

    denom = max(1, total_gt)
    return {
        "total_gt": int(total_gt),
        "num_proposals": int(len(preds)),
        "class_agnostic_recall_50_pct": round(100.0 * recalled_agnostic / denom, 2),
        "same_class_recall_50_pct": round(100.0 * recalled_same_cls / denom, 2),
        "oracle_perfect_cls_map50": round(oracle_map50, 2),
    }


def _collect_single_view_preds(
    model: Any,
    img_records: List[Dict[str, Any]],
    images_dir: Path,
    imgsz: int,
    hflip: bool,
    conf: float,
    nms_iou: float,
    batch: int,
) -> Dict[int, Tuple[List[List[float]], List[float], List[int]]]:
    """Run one inference view across a split and return normalized [0,1] boxes/scores/labels by image_id."""
    per_img: Dict[int, Tuple[List[List[float]], List[float], List[int]]] = {}
    for start in range(0, len(img_records), batch):
        chunk = img_records[start : start + batch]
        inputs: List[Any] = []
        sizes: List[Tuple[int, int]] = []
        for rec in chunk:
            p = images_dir / rec["file_name"]
            if hflip:
                with Image.open(p) as im:
                    rgb = im.convert("RGB")
                    sizes.append(rgb.size)
                    inputs.append(ImageOps.mirror(rgb))
            else:
                with Image.open(p) as im:
                    sizes.append(im.size)
                inputs.append(str(p))

        results = model.predict(
            inputs,
            imgsz=imgsz,
            conf=conf,
            iou=nms_iou,
            max_det=300,
            batch=batch,
            verbose=False,
        )

        for rec, (w_img, h_img), res in zip(chunk, sizes, results):
            img_id = int(rec["id"])
            boxes_norm: List[List[float]] = []
            scores_list: List[float] = []
            labels_list: List[int] = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.detach().cpu().numpy()
                scores = res.boxes.conf.detach().cpu().numpy()
                clses = res.boxes.cls.detach().cpu().numpy()
                for box, sc, cl in zip(xyxy, scores, clses):
                    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                    if hflip:
                        x1, x2 = float(w_img) - x2, float(w_img) - x1
                    nx1 = float(np.clip(x1 / max(1.0, float(w_img)), 0.0, 1.0))
                    ny1 = float(np.clip(y1 / max(1.0, float(h_img)), 0.0, 1.0))
                    nx2 = float(np.clip(x2 / max(1.0, float(w_img)), 0.0, 1.0))
                    ny2 = float(np.clip(y2 / max(1.0, float(h_img)), 0.0, 1.0))
                    if nx2 <= nx1 + 1e-4 or ny2 <= ny1 + 1e-4:
                        continue
                    boxes_norm.append([nx1, ny1, nx2, ny2])
                    scores_list.append(float(np.clip(float(sc), 0.0, 1.0)))
                    labels_list.append(int(cl))
            per_img[img_id] = (boxes_norm, scores_list, labels_list)
    return per_img


def _save_view_json(
    view_preds: Dict[int, Tuple[List[List[float]], List[float], List[int]]],
    img_records: List[Dict[str, Any]],
    images_dir: Path,
    cls_idx_to_cat_id: Dict[int, int],
    out_path: Path,
) -> Path:
    """Save a single view's predictions as standard pixel-space COCO JSON."""
    coco_preds: List[Dict[str, Any]] = []
    for rec in img_records:
        img_id = int(rec["id"])
        w_img = float(rec.get("width", 1024))
        h_img = float(rec.get("height", 1024))
        if w_img <= 1 or h_img <= 1:
            with Image.open(images_dir / rec["file_name"]) as im:
                w_img, h_img = float(im.size[0]), float(im.size[1])
        boxes_n, scores, clses = view_preds.get(img_id, ([], [], []))
        for b, sc, cl in zip(boxes_n, scores, clses):
            if int(cl) not in cls_idx_to_cat_id:
                continue
            x1 = float(np.clip(b[0] * w_img, 0.0, w_img))
            y1 = float(np.clip(b[1] * h_img, 0.0, h_img))
            x2 = float(np.clip(b[2] * w_img, 0.0, w_img))
            y2 = float(np.clip(b[3] * h_img, 0.0, h_img))
            bw, bh = x2 - x1, y2 - y1
            if bw <= 1.0 or bh <= 1.0:
                continue
            coco_preds.append(
                {
                    "image_id": img_id,
                    "category_id": cls_idx_to_cat_id[int(cl)],
                    "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                    "score": round(float(sc), 6),
                }
            )
    return save_coco_predictions(coco_preds, out_path)


def fuse_coco_jsons_wbf(
    json_paths: Sequence[Path],
    view_weights: Sequence[float],
    coco_gt_path: Path,
    images_dir: Path,
    pred_out_path: Path,
    wbf_iou: float = 0.55,
    skip_box_thr: float = 0.005,
    conf_type: str = "avg",
    max_det: int = 150,
    score_thresh_pr: float = 0.25,
    evaluate: bool = True,
) -> Dict[str, Any]:
    """Fuse multiple COCO prediction JSONs via WBF and evaluate COCO + Oracle metrics."""
    from ensemble_boxes import weighted_boxes_fusion

    if len(json_paths) != len(view_weights):
        raise ValueError(f"Mismatched weights ({len(view_weights)}) vs JSONs ({len(json_paths)})")

    gt_dict = json.loads(coco_gt_path.read_text(encoding="utf-8"))
    categories = sorted(gt_dict["categories"], key=lambda c: c["id"])
    cat_id_to_cls_idx = {int(cat["id"]): idx for idx, cat in enumerate(categories)}
    cls_idx_to_cat_id = {idx: int(cat["id"]) for idx, cat in enumerate(categories)}
    img_records = gt_dict["images"]

    img_wh: Dict[int, Tuple[float, float]] = {}
    for rec in img_records:
        img_id = int(rec["id"])
        w_img = float(rec.get("width", 1024))
        h_img = float(rec.get("height", 1024))
        if w_img <= 1 or h_img <= 1:
            with Image.open(images_dir / rec["file_name"]) as im:
                w_img, h_img = float(im.size[0]), float(im.size[1])
        img_wh[img_id] = (w_img, h_img)

    view_maps: List[Dict[int, Tuple[List[List[float]], List[float], List[int]]]] = []
    for jp in json_paths:
        preds = json.loads(Path(jp).read_text(encoding="utf-8"))
        vmap: Dict[int, Tuple[List[List[float]], List[float], List[int]]] = defaultdict(lambda: ([], [], []))
        for p in preds:
            iid = int(p["image_id"])
            cid = int(p["category_id"])
            if iid not in img_wh or cid not in cat_id_to_cls_idx:
                continue
            w_img, h_img = img_wh[iid]
            bx, by, bw, bh = [float(v) for v in p["bbox"]]
            nx1 = float(np.clip(bx / max(1.0, w_img), 0.0, 1.0))
            ny1 = float(np.clip(by / max(1.0, h_img), 0.0, 1.0))
            nx2 = float(np.clip((bx + bw) / max(1.0, w_img), 0.0, 1.0))
            ny2 = float(np.clip((by + bh) / max(1.0, h_img), 0.0, 1.0))
            if nx2 <= nx1 + 1e-4 or ny2 <= ny1 + 1e-4:
                continue
            sc = float(np.clip(float(p["score"]), 0.0, 1.0))
            b_l, s_l, c_l = vmap[iid]
            b_l.append([nx1, ny1, nx2, ny2])
            s_l.append(sc)
            c_l.append(cat_id_to_cls_idx[cid])
        view_maps.append(vmap)

    coco_preds: List[Dict[str, Any]] = []
    for rec in img_records:
        img_id = int(rec["id"])
        w_img, h_img = img_wh[img_id]
        boxes_list, scores_list, labels_list = [], [], []
        for vmap in view_maps:
            b, s, l = vmap.get(img_id, ([], [], []))
            boxes_list.append(b)
            scores_list.append(s)
            labels_list.append(l)
        if all(len(b) == 0 for b in boxes_list):
            continue
        fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
            boxes_list,
            scores_list,
            labels_list,
            weights=list(view_weights),
            iou_thr=wbf_iou,
            skip_box_thr=skip_box_thr,
            conf_type=conf_type,
        )
        order = np.argsort(-fused_scores)[:max_det]
        for idx in order:
            c_int = int(fused_labels[idx])
            if c_int not in cls_idx_to_cat_id:
                continue
            bx1, by1, bx2, by2 = [float(v) for v in fused_boxes[idx]]
            x1 = float(np.clip(bx1 * w_img, 0.0, w_img))
            y1 = float(np.clip(by1 * h_img, 0.0, h_img))
            x2 = float(np.clip(bx2 * w_img, 0.0, w_img))
            y2 = float(np.clip(by2 * h_img, 0.0, h_img))
            bw, bh = x2 - x1, y2 - y1
            if bw <= 1.0 or bh <= 1.0:
                continue
            coco_preds.append(
                {
                    "image_id": img_id,
                    "category_id": cls_idx_to_cat_id[c_int],
                    "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                    "score": round(float(fused_scores[idx]), 6),
                }
            )

    save_coco_predictions(coco_preds, pred_out_path)
    out: Dict[str, Any] = {"pred_path": str(pred_out_path), "num_predictions": len(coco_preds)}
    if evaluate:
        out["metrics"] = evaluate_coco_metrics(
            gt_json_path=coco_gt_path,
            pred_json_path=pred_out_path,
            score_thresh_pr=score_thresh_pr,
            iou_thresh_pr=0.50,
        )
        out["oracle"] = compute_oracle_audit(coco_gt_path, pred_out_path, iou_thresh=0.50)
    return out


def extract_wbf_split(
    models: Sequence[Any],
    model_weights: Sequence[float],
    coco_gt_path: Path,
    images_dir: Path,
    pred_out_path: Path,
    scales: Sequence[int],
    use_hflip: bool = True,
    conf: float = 0.005,
    nms_iou: float = 0.65,
    wbf_iou: float = 0.55,
    skip_box_thr: float = 0.005,
    conf_type: str = "avg",
    max_det: int = 150,
    batch: int = 8,
    score_thresh_pr: float = 0.25,
    evaluate: bool = True,
    export_views_dir: Optional[Path] = None,
    split_label: str = "val",
) -> Dict[str, Any]:
    """Run multi-model multi-scale HFlip TTA + WBF on one dataset split."""
    from ensemble_boxes import weighted_boxes_fusion

    gt_dict = json.loads(coco_gt_path.read_text(encoding="utf-8"))
    categories = sorted(gt_dict["categories"], key=lambda c: c["id"])
    cls_idx_to_cat_id = {idx: int(cat["id"]) for idx, cat in enumerate(categories)}
    img_records = gt_dict["images"]

    views: List[Tuple[float, Dict[int, Tuple[List[List[float]], List[float], List[int]]]]] = []
    view_paths: List[str] = []
    flip_flags = [False, True] if use_hflip else [False]
    view_idx = 0
    for model, m_w in zip(models, model_weights):
        for scale in scales:
            for hflip in flip_flags:
                view_preds = _collect_single_view_preds(
                    model=model,
                    img_records=img_records,
                    images_dir=images_dir,
                    imgsz=int(scale),
                    hflip=hflip,
                    conf=conf,
                    nms_iou=nms_iou,
                    batch=batch,
                )
                if export_views_dir is not None:
                    tag = "hflip" if hflip else "orig"
                    vp = _save_view_json(
                        view_preds,
                        img_records,
                        images_dir,
                        cls_idx_to_cat_id,
                        export_views_dir / f"{split_label}_view{view_idx}_s{scale}_{tag}.json",
                    )
                    view_paths.append(str(vp))
                views.append((float(m_w), view_preds))
                view_idx += 1

    if export_views_dir is not None:
        return {"view_paths": view_paths}

    view_weights = [w for w, _ in views]
    coco_preds: List[Dict[str, Any]] = []

    for rec in img_records:
        img_id = int(rec["id"])
        w_img = float(rec.get("width", 1024))
        h_img = float(rec.get("height", 1024))
        if w_img <= 1 or h_img <= 1:
            with Image.open(images_dir / rec["file_name"]) as im:
                w_img, h_img = float(im.size[0]), float(im.size[1])

        boxes_list: List[List[List[float]]] = []
        scores_list: List[List[float]] = []
        labels_list: List[List[int]] = []
        for _, vmap in views:
            b, s, l = vmap.get(img_id, ([], [], []))
            boxes_list.append(b)
            scores_list.append(s)
            labels_list.append(l)

        if all(len(b) == 0 for b in boxes_list):
            continue

        fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
            boxes_list,
            scores_list,
            labels_list,
            weights=view_weights,
            iou_thr=wbf_iou,
            skip_box_thr=skip_box_thr,
            conf_type=conf_type,
        )

        # Sort descending and cap at max_det
        order = np.argsort(-fused_scores)[:max_det]
        for idx in order:
            c_int = int(fused_labels[idx])
            if c_int not in cls_idx_to_cat_id:
                continue
            bx1, by1, bx2, by2 = [float(v) for v in fused_boxes[idx]]
            x1 = float(np.clip(bx1 * w_img, 0.0, w_img))
            y1 = float(np.clip(by1 * h_img, 0.0, h_img))
            x2 = float(np.clip(bx2 * w_img, 0.0, w_img))
            y2 = float(np.clip(by2 * h_img, 0.0, h_img))
            bw = x2 - x1
            bh = y2 - y1
            if bw <= 1.0 or bh <= 1.0:
                continue
            coco_preds.append(
                {
                    "image_id": img_id,
                    "category_id": cls_idx_to_cat_id[c_int],
                    "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                    "score": round(float(fused_scores[idx]), 6),
                }
            )

    save_coco_predictions(coco_preds, pred_out_path)
    out: Dict[str, Any] = {"pred_path": str(pred_out_path), "num_predictions": len(coco_preds)}
    if evaluate:
        out["metrics"] = evaluate_coco_metrics(
            gt_json_path=coco_gt_path,
            pred_json_path=pred_out_path,
            score_thresh_pr=score_thresh_pr,
            iou_thresh_pr=0.50,
        )
        out["oracle"] = compute_oracle_audit(coco_gt_path, pred_out_path, iou_thresh=0.50)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract Stage-1 WBF-TTA proposals and evaluate COCO/Oracle metrics.")
    parser.add_argument("--weights", nargs="*", default=None, help="One or more Ultralytics .pt checkpoints.")
    parser.add_argument("--model-weights", nargs="*", type=float, default=None, help="WBF weights per checkpoint.")
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--scales", nargs="+", type=int, default=[1024, 1280])
    parser.add_argument("--train-scales", nargs="+", type=int, default=[1024])
    parser.add_argument("--no-hflip", action="store_true", help="Disable HFlip TTA on val/test.")
    parser.add_argument("--train-tta", action="store_true", help="Enable multi-scale/hflip TTA on train proposals too.")
    parser.add_argument("--export-views-only", action="store_true", help="Export per-view COCO JSONs without running WBF.")
    parser.add_argument("--fuse-val-jsons", nargs="*", default=None)
    parser.add_argument("--fuse-test-jsons", nargs="*", default=None)
    parser.add_argument("--fuse-train-jsons", nargs="*", default=None)
    parser.add_argument("--fuse-weights", nargs="*", type=float, default=None)
    parser.add_argument("--conf", type=float, default=0.005)
    parser.add_argument("--nms-iou", type=float, default=0.65)
    parser.add_argument("--wbf-iou", type=float, default=0.55)
    parser.add_argument("--skip-box-thr", type=float, default=0.005)
    parser.add_argument(
        "--conf-type",
        type=str,
        default="avg",
        choices=["avg", "max", "box_and_model_avg", "absent_model_aware_avg"],
    )
    parser.add_argument("--max-det", type=int, default=150)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--score-thresh-pr", type=float, default=0.25)
    parser.add_argument("--splits", nargs="+", default=["val", "test", "train"], choices=["val", "test", "train"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.fuse_val_jsons or args.fuse_test_jsons or args.fuse_train_jsons:
        summary: Dict[str, Any] = {"mode": "fuse_jsons", "wbf_iou": args.wbf_iou, "conf_type": args.conf_type}
        fuse_specs = [
            ("val", args.fuse_val_jsons, data_root / "annotations" / "val_coco.json", data_root / "train_data" / "train", out_dir / "val_wbf_preds.json"),
            ("test", args.fuse_test_jsons, data_root / "annotations" / "test_coco.json", data_root / "test_data" / "test", out_dir / "test_wbf_preds.json"),
            ("train", args.fuse_train_jsons, data_root / "annotations" / "train_coco.json", data_root / "train_data" / "train", out_dir / "train_proposals.json"),
        ]
        for sp, j_list, gt_json, img_dir, pred_path in fuse_specs:
            if not j_list:
                continue
            w_list = args.fuse_weights if args.fuse_weights else [1.0] * len(j_list)
            if len(w_list) != len(j_list):
                # Allow 2x len mismatch when train has single-view per model vs 2x hflip on val/test
                if len(j_list) * 2 == len(w_list):
                    w_list = [w_list[i * 2] for i in range(len(j_list))]
                else:
                    raise ValueError(f"--fuse-weights ({len(w_list)}) mismatch with {sp} JSONs ({len(j_list)})")
            res = fuse_coco_jsons_wbf(
                json_paths=[Path(p) for p in j_list],
                view_weights=w_list,
                coco_gt_path=gt_json,
                images_dir=img_dir,
                pred_out_path=pred_path,
                wbf_iou=args.wbf_iou,
                skip_box_thr=args.skip_box_thr,
                conf_type=args.conf_type,
                max_det=args.max_det,
                score_thresh_pr=args.score_thresh_pr,
                evaluate=True,
            )
            summary[sp] = res
            m = res.get("metrics", {})
            o = res.get("oracle", {})
            print(
                f"[WBF-Fuse] {sp}: mAP@0.5={m.get('mAP_50')} | mAP@0.5:0.95={m.get('mAP_50_95')} | "
                f"P={m.get('precision_pct')}% R={m.get('recall_pct')}% F1={m.get('f1_pct')}% | "
                f"Oracle mAP@0.5={o.get('oracle_perfect_cls_map50')} (AgnosticRec={o.get('class_agnostic_recall_50_pct')}%)",
                flush=True,
            )
        summary_path = out_dir / "wbf_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[WBF-Fuse] Saved summary to {summary_path}", flush=True)
        return

    if not args.weights:
        raise ValueError("--weights is required unless --fuse-val-jsons / --fuse-test-jsons / --fuse-train-jsons is set")

    from ultralytics import YOLO

    m_weights = args.model_weights if args.model_weights else [1.0] * len(args.weights)
    if len(m_weights) != len(args.weights):
        raise ValueError(f"--model-weights length ({len(m_weights)}) must match --weights length ({len(args.weights)})")

    models = [YOLO(str(w)) for w in args.weights]
    summary = {
        "weights": list(args.weights),
        "model_weights": list(m_weights),
        "scales": list(args.scales),
        "hflip": not args.no_hflip,
        "wbf_iou": args.wbf_iou,
        "conf_type": args.conf_type,
    }

    split_specs = {
        "val": (
            data_root / "annotations" / "val_coco.json",
            data_root / "train_data" / "train",
            out_dir / "val_wbf_preds.json",
            args.scales,
            not args.no_hflip,
        ),
        "test": (
            data_root / "annotations" / "test_coco.json",
            data_root / "test_data" / "test",
            out_dir / "test_wbf_preds.json",
            args.scales,
            not args.no_hflip,
        ),
        "train": (
            data_root / "annotations" / "train_coco.json",
            data_root / "train_data" / "train",
            out_dir / "train_proposals.json",
            args.scales if args.train_tta else args.train_scales,
            (not args.no_hflip) if args.train_tta else False,
        ),
    }

    views_dir = (out_dir / "views") if args.export_views_only else None
    for sp in args.splits:
        gt_json, img_dir, pred_path, sp_scales, sp_hflip = split_specs[sp]
        print(f"[WBF] Extracting {sp} (scales={sp_scales}, hflip={sp_hflip})...", flush=True)
        res = extract_wbf_split(
            models=models,
            model_weights=m_weights,
            coco_gt_path=gt_json,
            images_dir=img_dir,
            pred_out_path=pred_path,
            scales=sp_scales,
            use_hflip=sp_hflip,
            conf=args.conf,
            nms_iou=args.nms_iou,
            wbf_iou=args.wbf_iou,
            skip_box_thr=args.skip_box_thr,
            conf_type=args.conf_type,
            max_det=args.max_det,
            batch=args.batch,
            score_thresh_pr=args.score_thresh_pr,
            evaluate=True,
            export_views_dir=views_dir,
            split_label=sp,
        )
        summary[sp] = res
        if not args.export_views_only:
            m = res.get("metrics", {})
            o = res.get("oracle", {})
            print(
                f"[WBF] {sp}: mAP@0.5={m.get('mAP_50')} | mAP@0.5:0.95={m.get('mAP_50_95')} | "
                f"P={m.get('precision_pct')}% R={m.get('recall_pct')}% F1={m.get('f1_pct')}% | "
                f"Oracle mAP@0.5={o.get('oracle_perfect_cls_map50')} (AgnosticRec={o.get('class_agnostic_recall_50_pct')}%)",
                flush=True,
            )

    summary_path = out_dir / "wbf_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[WBF] Saved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
