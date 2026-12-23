"""Prepare Kaggle `ahmedhamada0/brain-tumor-detection` (Br35H-Mask-RCNN VIA format) into COCO + YOLO formats."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import yaml
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _index_split_images(root: Path) -> Dict[str, Path]:
    index: Dict[str, Path] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            index[p.name] = p
    return index


def _shape_to_xyxy(shape: Dict[str, Any]) -> Optional[List[float]]:
    name = str(shape.get("name", "")).lower()
    if name in {"polygon", "polyline"}:
        xs = shape.get("all_points_x") or []
        ys = shape.get("all_points_y") or []
        if not xs or not ys:
            return None
        return [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))]
    if name == "circle":
        cx = float(shape["cx"])
        cy = float(shape["cy"])
        r = abs(float(shape["r"]))
        return [cx - r, cy - r, cx + r, cy + r]
    if name == "ellipse":
        cx = float(shape["cx"])
        cy = float(shape["cy"])
        rx = abs(float(shape["rx"]))
        ry = abs(float(shape["ry"]))
        theta = float(shape.get("theta", 0.0))
        hx = math.sqrt((rx * math.cos(theta)) ** 2 + (ry * math.sin(theta)) ** 2)
        hy = math.sqrt((rx * math.sin(theta)) ** 2 + (ry * math.cos(theta)) ** 2)
        return [cx - hx, cy - hy, cx + hx, cy + hy]
    if name == "rect":
        x = float(shape["x"])
        y = float(shape["y"])
        w = float(shape["width"])
        h = float(shape["height"])
        return [x, y, x + w, y + h]
    return None


def _iter_via_entries(via_obj: Any) -> Iterable[Dict[str, Any]]:
    if isinstance(via_obj, dict):
        # Handle VIA Project wrapper vs raw annotation dict
        if "_via_img_metadata" in via_obj and isinstance(via_obj["_via_img_metadata"], dict):
            return via_obj["_via_img_metadata"].values()
        return via_obj.values()
    if isinstance(via_obj, list):
        return via_obj
    raise ValueError(f"Unsupported VIA JSON root type: {type(via_obj)}")


def _find_br35h_dirs(raw_root: Path) -> Tuple[Path, Dict[str, Path]]:
    """Locate Br35H-Mask-RCNN directory containing TRAIN / VAL / TEST subdirs."""
    candidates: List[Path] = []
    if raw_root.is_dir():
        candidates.append(raw_root)
    candidates.extend([p for p in raw_root.rglob("*") if p.is_dir()])

    for cand in candidates:
        subdirs = {c.name.upper(): c for c in cand.iterdir() if c.is_dir()}
        if "TRAIN" in subdirs and "VAL" in subdirs:
            return cand, subdirs
    raise FileNotFoundError(f"Could not find Br35H TRAIN/VAL directories under {raw_root}")


def _find_via_json(split_dir: Path, all_jsons: List[Path], split_key: str) -> Optional[Path]:
    local_jsons = sorted(split_dir.glob("*.json"))
    if local_jsons:
        # Prefer annotation*.json
        for p in local_jsons:
            if "annot" in p.name.lower():
                return p
        return local_jsons[0]
    for p in all_jsons:
        if split_key.lower() in p.name.lower():
            return p
    return None


def _parse_via_split(
    via_json: Path,
    img_index: Dict[str, Path],
    dest_dir: Path,
    prefix: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    raw_obj = json.loads(via_json.read_text(encoding="utf-8"))

    records: List[Dict[str, Any]] = []
    stats = {"missing_images": 0, "empty_region_images": 0, "invalid_shapes": 0, "total_boxes": 0}
    seen_files: set[str] = set()

    for entry in _iter_via_entries(raw_obj):
        if not isinstance(entry, dict) or "filename" not in entry:
            continue
        orig_name = Path(str(entry["filename"])).name
        if orig_name in seen_files:
            continue
        if orig_name not in img_index:
            stats["missing_images"] += 1
            continue
        seen_files.add(orig_name)

        src_path = img_index[orig_name]
        with Image.open(src_path) as im:
            w, h = im.size

        prefixed_name = f"{prefix}_{orig_name}"
        dst_path = dest_dir / prefixed_name
        if not dst_path.exists():
            os.symlink(src_path.resolve(), dst_path)

        regions_obj = entry.get("regions", {})
        if isinstance(regions_obj, dict):
            reg_iter = regions_obj.values()
        elif isinstance(regions_obj, list):
            reg_iter = regions_obj
        else:
            reg_iter = []

        boxes: List[List[float]] = []
        labels: List[int] = []
        for reg in reg_iter:
            if not isinstance(reg, dict):
                continue
            shape = reg.get("shape_attributes", {})
            if not isinstance(shape, dict):
                continue
            xyxy = _shape_to_xyxy(shape)
            if xyxy is None:
                stats["invalid_shapes"] += 1
                continue
            x1, y1, x2, y2 = xyxy
            x1 = max(0.0, min(float(w), x1))
            y1 = max(0.0, min(float(h), y1))
            x2 = max(0.0, min(float(w), x2))
            y2 = max(0.0, min(float(h), y2))
            if (x2 - x1) < 2.0 or (y2 - y1) < 2.0:
                stats["invalid_shapes"] += 1
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(1)

        if not boxes:
            stats["empty_region_images"] += 1

        stats["total_boxes"] += len(boxes)
        records.append(
            {
                "file_name": prefixed_name,
                "path": dst_path,
                "width": int(w),
                "height": int(h),
                "boxes": boxes,
                "labels": labels,
            }
        )

    return records, stats


def _to_coco_dict(records: List[Dict[str, Any]], class_names: List[str], base_dir: Path) -> Dict[str, Any]:
    categories = [{"id": i + 1, "name": name} for i, name in enumerate(class_names)]
    images: List[Dict[str, Any]] = []
    annotations: List[Dict[str, Any]] = []
    ann_id = 1
    for img_idx, rec in enumerate(records, start=1):
        rel = str(rec["path"].relative_to(base_dir))
        images.append(
            {
                "id": img_idx,
                "file_name": rel,
                "width": rec["width"],
                "height": rec["height"],
            }
        )
        for box, lbl in zip(rec["boxes"], rec["labels"]):
            x1, y1, x2, y2 = box
            bw = x2 - x1
            bh = y2 - y1
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_idx,
                    "category_id": int(lbl),
                    "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0,
                }
            )
            ann_id += 1
    return {"images": images, "annotations": annotations, "categories": categories}


def _export_yolo_split(records: List[Dict[str, Any]], yolo_root: Path, split: str) -> None:
    img_dir = yolo_root / "images" / split
    lbl_dir = yolo_root / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for rec in records:
        dst = img_dir / rec["file_name"]
        if not dst.exists():
            os.symlink(rec["path"].resolve(), dst)
        w, h = float(rec["width"]), float(rec["height"])
        lines = []
        for (x1, y1, x2, y2), lbl in zip(rec["boxes"], rec["labels"]):
            cx = ((x1 + x2) * 0.5) / w
            cy = ((y1 + y2) * 0.5) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            lines.append(f"{lbl - 1} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (lbl_dir / f"{Path(rec['file_name']).stem}.txt").write_text("\n".join(lines), encoding="utf-8")


def prepare_br35h_brain_tumor(
    out_dir: Path,
    raw_dir: Optional[Path] = None,
    kaggle_dataset: str = "ahmedhamada0/brain-tumor-detection",
    seed: int = 42,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if raw_dir is None:
        import kagglehub  # type: ignore

        print(f"[Prepare] Downloading Kaggle dataset `{kaggle_dataset}` via kagglehub...", flush=True)
        raw_root = Path(kagglehub.dataset_download(kaggle_dataset))
    else:
        raw_root = raw_dir

    print(f"[Prepare] Searching Br35H structure inside {raw_root}", flush=True)
    br_root, subdirs = _find_br35h_dirs(raw_root)
    all_jsons = sorted(br_root.glob("*.json"))

    train_json = _find_via_json(subdirs["TRAIN"], all_jsons, "train")
    val_json = _find_via_json(subdirs["VAL"], all_jsons, "val")
    test_dir = subdirs.get("TEST")
    test_json = _find_via_json(test_dir, all_jsons, "test") if test_dir else None

    if train_json is None or val_json is None:
        master = next((p for p in all_jsons if "all" in p.name.lower()), None)
        if master is not None:
            train_json = train_json or master
            val_json = val_json or master
            if test_dir is not None and test_json is None:
                test_json = master
    if train_json is None or val_json is None:
        raise FileNotFoundError(f"Could not find VIA train/val JSON annotations under {br_root}")

    train_img_out = out_dir / "train_data" / "train"
    test_img_out = out_dir / "test_data" / "test"

    train_recs, train_stats = _parse_via_split(train_json, _index_split_images(subdirs["TRAIN"]), train_img_out, "train")
    val_recs, val_stats = _parse_via_split(val_json, _index_split_images(subdirs["VAL"]), train_img_out, "val")

    fallback_test_split = False
    if test_dir is not None and test_json is not None:
        test_recs, test_stats = _parse_via_split(test_json, _index_split_images(test_dir), test_img_out, "test")
    else:
        test_recs, test_stats = [], {"missing_images": 0, "empty_region_images": 0, "invalid_shapes": 0, "total_boxes": 0}

    if not test_recs:
        fallback_test_split = True
        print("[Prepare] WARNING: TEST split has no VIA annotations; splitting VAL 50/50 deterministically.", flush=True)
        rng = np.random.default_rng(seed)
        idx = np.arange(len(val_recs))
        rng.shuffle(idx)
        mid = len(idx) // 2
        val_keep = [val_recs[i] for i in idx[:mid]]
        test_move = [val_recs[i] for i in idx[mid:]]
        test_img_out.mkdir(parents=True, exist_ok=True)
        test_recs = []
        for rec in test_move:
            src_real = rec["path"].resolve()
            new_dst = test_img_out / rec["file_name"]
            if not new_dst.exists():
                os.symlink(src_real, new_dst)
            test_recs.append({**rec, "path": new_dst})
        val_recs = val_keep

    class_names = ["tumor"]
    ann_dir = out_dir / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    train_coco = _to_coco_dict(train_recs, class_names, train_img_out)
    val_coco = _to_coco_dict(val_recs, class_names, train_img_out)
    test_coco = _to_coco_dict(test_recs, class_names, test_img_out)

    (ann_dir / "train_coco.json").write_text(json.dumps(train_coco, indent=2), encoding="utf-8")
    (ann_dir / "val_coco.json").write_text(json.dumps(val_coco, indent=2), encoding="utf-8")
    (ann_dir / "test_coco.json").write_text(json.dumps(test_coco, indent=2), encoding="utf-8")

    yolo_root = out_dir / "yolo_data"
    _export_yolo_split(train_recs, yolo_root, "train")
    _export_yolo_split(val_recs, yolo_root, "val")
    _export_yolo_split(test_recs, yolo_root, "test")

    data_yaml = {
        "path": str(yolo_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(class_names)},
    }
    (yolo_root / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    all_recs = train_recs + val_recs + test_recs
    widths = [r["width"] for r in all_recs]
    heights = [r["height"] for r in all_recs]
    summary = {
        "br35h_root": str(br_root),
        "classes": class_names,
        "fallback_test_split": fallback_test_split,
        "train_images": len(train_recs),
        "train_boxes": len(train_coco["annotations"]),
        "val_images": len(val_recs),
        "val_boxes": len(val_coco["annotations"]),
        "test_images": len(test_recs),
        "test_boxes": len(test_coco["annotations"]),
        "width_min_med_max": [int(min(widths)), int(np.median(widths)), int(max(widths))] if widths else [],
        "height_min_med_max": [int(min(heights)), int(np.median(heights)), int(max(heights))] if heights else [],
        "parse_stats": {"train": train_stats, "val": val_stats, "test": test_stats},
    }
    (out_dir / "prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Prepare] Summary:", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Br35H Brain Tumor Detection dataset.")
    parser.add_argument("--raw-dir", type=str, default=None)
    parser.add_argument("--kaggle-dataset", type=str, default="ahmedhamada0/brain-tumor-detection")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare_br35h_brain_tumor(
        out_dir=Path(args.out_dir),
        raw_dir=Path(args.raw_dir) if args.raw_dir else None,
        kaggle_dataset=args.kaggle_dataset,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
