"""Prepare Kaggle `pkdarabi/bone-fracture-detection-computer-vision-project` into COCO + YOLO formats."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml
from PIL import Image

from engine.overlap_metrics import build_overlap_clusters

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _load_data_yaml_names(data_yaml_path: Path) -> List[str]:
    cfg = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
    names = cfg["names"]
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names.keys(), key=lambda x: int(x))]
    if isinstance(names, list):
        return [str(v) for v in names]
    raise ValueError(f"Unsupported `names` format in {data_yaml_path}: {type(names)}")


def _find_dataset_root_and_splits(raw_root: Path) -> Tuple[Path, Path, Dict[str, Tuple[Path, Path]]]:
    yaml_files = sorted(raw_root.rglob("data.yaml"))
    if not yaml_files:
        raise FileNotFoundError(f"No data.yaml found under {raw_root}")

    for yf in yaml_files:
        base = yf.parent
        subdirs = {d.name.lower(): d for d in base.iterdir() if d.is_dir()}
        if "train" not in subdirs:
            continue
        val_dir = subdirs.get("valid") or subdirs.get("val")
        test_dir = subdirs.get("test")
        splits: Dict[str, Tuple[Path, Path]] = {}
        for sp_name, sp_dir in [("train", subdirs["train"]), ("val", val_dir), ("test", test_dir)]:
            if sp_dir is None:
                continue
            img_dir = sp_dir / "images"
            lbl_dir = sp_dir / "labels"
            if img_dir.is_dir() and lbl_dir.is_dir():
                splits[sp_name] = (img_dir, lbl_dir)
        if "train" in splits and "val" in splits:
            return base, yf, splits
    raise FileNotFoundError(f"Could not locate train/valid YOLO folders alongside data.yaml under {raw_root}")


def _parse_yolo_label_file(
    lbl_path: Path,
    img_w: int,
    img_h: int,
) -> Tuple[List[List[float]], List[int], int]:
    boxes: List[List[float]] = []
    cls_ids: List[int] = []
    dropped = 0
    if not lbl_path.exists():
        return boxes, cls_ids, dropped

    txt = lbl_path.read_text(encoding="utf-8").strip()
    if not txt:
        return boxes, cls_ids, dropped

    for line in txt.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        vals = [float(v) for v in parts[1:]]
        if len(vals) == 4:
            cx, cy, bw, bh = vals
            x1 = (cx - 0.5 * bw) * img_w
            y1 = (cy - 0.5 * bh) * img_h
            x2 = (cx + 0.5 * bw) * img_w
            y2 = (cy + 0.5 * bh) * img_h
        elif len(vals) >= 6 and len(vals) % 2 == 0:
            xs = [vals[i] * img_w for i in range(0, len(vals), 2)]
            ys = [vals[i] * img_h for i in range(1, len(vals), 2)]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        else:
            dropped += 1
            continue

        x1 = max(0.0, min(float(img_w), x1))
        y1 = max(0.0, min(float(img_h), y1))
        x2 = max(0.0, min(float(img_w), x2))
        y2 = max(0.0, min(float(img_h), y2))
        if (x2 - x1) < 2.0 or (y2 - y1) < 2.0:
            dropped += 1
            continue
        boxes.append([x1, y1, x2, y2])
        cls_ids.append(cid)
    return boxes, cls_ids, dropped


def _scan_split(
    img_dir: Path,
    lbl_dir: Path,
    dest_dir: Path,
    prefix: str,
) -> Tuple[List[Dict[str, Any]], int]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    dropped_boxes = 0
    img_files = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    for src_path in img_files:
        with Image.open(src_path) as im:
            w, h = im.size
        lbl_path = lbl_dir / f"{src_path.stem}.txt"
        boxes, cls_ids, d = _parse_yolo_label_file(lbl_path, w, h)
        dropped_boxes += d

        prefixed_name = f"{prefix}_{src_path.name}"
        dst_path = dest_dir / prefixed_name
        if not dst_path.exists():
            os.symlink(src_path.resolve(), dst_path)

        records.append(
            {
                "file_name": prefixed_name,
                "path": dst_path,
                "width": int(w),
                "height": int(h),
                "boxes": boxes,
                "raw_cls": cls_ids,
            }
        )
    return records, dropped_boxes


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


def prepare_bone_fracture(
    out_dir: Path,
    raw_dir: Optional[Path] = None,
    kaggle_dataset: str = "pkdarabi/bone-fracture-detection-computer-vision-project",
    seed: int = 42,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if raw_dir is None:
        import kagglehub  # type: ignore

        print(f"[Prepare] Downloading Kaggle dataset `{kaggle_dataset}` via kagglehub...", flush=True)
        raw_root = Path(kagglehub.dataset_download(kaggle_dataset))
    else:
        raw_root = raw_dir

    ds_root, data_yaml_path, splits = _find_dataset_root_and_splits(raw_root)
    raw_names = _load_data_yaml_names(data_yaml_path)

    train_img_out = out_dir / "train_data" / "train"
    test_img_out = out_dir / "test_data" / "test"

    train_recs, drop_tr = _scan_split(*splits["train"], train_img_out, "train")
    val_recs, drop_va = _scan_split(*splits["val"], train_img_out, "val")
    if "test" in splits:
        test_recs, drop_te = _scan_split(*splits["test"], test_img_out, "test")
        fallback_test = False
    else:
        fallback_test = True
        rng = np.random.default_rng(seed)
        idx = np.arange(len(val_recs))
        rng.shuffle(idx)
        mid = len(idx) // 2
        val_keep = [val_recs[i] for i in idx[:mid]]
        test_move = [val_recs[i] for i in idx[mid:]]
        test_img_out.mkdir(parents=True, exist_ok=True)
        test_recs = []
        for rec in test_move:
            new_dst = test_img_out / rec["file_name"]
            if not new_dst.exists():
                os.symlink(rec["path"].resolve(), new_dst)
            test_recs.append({**rec, "path": new_dst})
        val_recs = val_keep
        drop_te = 0

    raw_counts: Counter[int] = Counter()
    for rec in train_recs + val_recs + test_recs:
        for cid in rec["raw_cls"]:
            if 0 <= cid < len(raw_names):
                raw_counts[cid] += 1

    active_raw_ids = [cid for cid in range(len(raw_names)) if raw_counts[cid] > 0]
    dropped_empty_classes = [raw_names[cid] for cid in range(len(raw_names)) if raw_counts[cid] == 0]
    if dropped_empty_classes:
        print(f"[Prepare] Dropped empty classes (0 instances): {dropped_empty_classes}", flush=True)

    raw_to_coco_id = {raw_id: idx + 1 for idx, raw_id in enumerate(active_raw_ids)}
    class_names = [raw_names[raw_id] for raw_id in active_raw_ids]

    for rec in train_recs + val_recs + test_recs:
        filt_boxes: List[List[float]] = []
        filt_labels: List[int] = []
        for b, rc in zip(rec["boxes"], rec["raw_cls"]):
            if rc in raw_to_coco_id:
                filt_boxes.append(b)
                filt_labels.append(raw_to_coco_id[rc])
        rec["boxes"] = filt_boxes
        rec["labels"] = filt_labels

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
    per_class_boxes = {
        cname: {
            "train": sum(1 for r in train_recs for lbl in r["labels"] if lbl == i + 1),
            "val": sum(1 for r in val_recs for lbl in r["labels"] if lbl == i + 1),
            "test": sum(1 for r in test_recs for lbl in r["labels"] if lbl == i + 1),
        }
        for i, cname in enumerate(class_names)
    }

    summary = {
        "dataset_root": str(ds_root),
        "raw_classes": raw_names,
        "dropped_empty_classes": dropped_empty_classes,
        "classes": class_names,
        "fallback_test_split": fallback_test,
        "train_images": len(train_recs),
        "train_boxes": len(train_coco["annotations"]),
        "train_empty_images": sum(1 for r in train_recs if not r["boxes"]),
        "val_images": len(val_recs),
        "val_boxes": len(val_coco["annotations"]),
        "val_empty_images": sum(1 for r in val_recs if not r["boxes"]),
        "test_images": len(test_recs),
        "test_boxes": len(test_coco["annotations"]),
        "test_empty_images": sum(1 for r in test_recs if not r["boxes"]),
        "dropped_degenerate_boxes": {"train": drop_tr, "val": drop_va, "test": drop_te},
        "width_min_med_max": [int(min(widths)), int(np.median(widths)), int(max(widths))] if widths else [],
        "height_min_med_max": [int(min(heights)), int(np.median(heights)), int(max(heights))] if heights else [],
        "per_class_boxes": per_class_boxes,
        "overlap_clusters_50": {
            "train": len(build_overlap_clusters(train_coco, 0.50)),
            "val": len(build_overlap_clusters(val_coco, 0.50)),
            "test": len(build_overlap_clusters(test_coco, 0.50)),
        },
        "overlap_clusters_95": {
            "train": len(build_overlap_clusters(train_coco, 0.95)),
            "val": len(build_overlap_clusters(val_coco, 0.95)),
            "test": len(build_overlap_clusters(test_coco, 0.95)),
        },
    }
    (out_dir / "prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Prepare] Summary:", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Bone Fracture Kaggle dataset into COCO + YOLO.")
    parser.add_argument("--raw-dir", type=str, default=None)
    parser.add_argument(
        "--kaggle-dataset",
        type=str,
        default="pkdarabi/bone-fracture-detection-computer-vision-project",
    )
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare_bone_fracture(
        out_dir=Path(args.out_dir),
        raw_dir=Path(args.raw_dir) if args.raw_dir else None,
        kaggle_dataset=args.kaggle_dataset,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
