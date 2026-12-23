"""Prepare ChestX-Det10 (images from archive.zip + official JSONs) into COCO + YOLO formats."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import yaml
from PIL import Image

TRAIN_JSON_URL = "https://raw.githubusercontent.com/Deepwise-AILab/ChestX-Det10-Dataset/master/train.json"
TEST_JSON_URL = "https://raw.githubusercontent.com/Deepwise-AILab/ChestX-Det10-Dataset/master/test.json"


def _download_if_missing(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 100:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Prepare] Downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)


def _index_images(root: Path) -> Dict[str, Path]:
    index: Dict[str, Path] = {}
    for p in sorted(root.rglob("*.png")):
        index[p.name] = p
    return index


def _parse_chestx_records(
    raw_items: List[Dict[str, Any]],
    img_index: Dict[str, Path],
    class_to_id: Dict[str, int],
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    missing = 0
    for item in raw_items:
        fname = item["file_name"]
        if fname not in img_index:
            missing += 1
            continue
        img_path = img_index[fname]
        with Image.open(img_path) as im:
            w, h = im.size
        boxes: List[List[float]] = []
        labels: List[int] = []
        for sym, box in zip(item.get("syms", []), item.get("boxes", [])):
            if sym not in class_to_id:
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            x1 = max(0.0, min(float(w), x1))
            y1 = max(0.0, min(float(h), y1))
            x2 = max(0.0, min(float(w), x2))
            y2 = max(0.0, min(float(h), y2))
            if (x2 - x1) <= 1.0 or (y2 - y1) <= 1.0:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(class_to_id[sym])
        records.append(
            {
                "file_name": fname,
                "path": img_path,
                "width": w,
                "height": h,
                "boxes": boxes,
                "labels": labels,
            }
        )
    if missing:
        print(f"[Prepare] Warning: {missing} annotation records had no matching image file")
    return records


def _stratified_split(
    records: List[Dict[str, Any]],
    num_classes: int,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    y = np.zeros((len(records), num_classes), dtype=np.int64)
    for i, r in enumerate(records):
        for lbl in set(r["labels"]):
            y[i, lbl - 1] = 1

    target = y.sum(axis=0) * val_ratio
    val_count = np.zeros(num_classes, dtype=np.float64)
    assign = np.full(len(records), -1, dtype=np.int64)

    for c in np.argsort(y.sum(axis=0)):
        idx = [i for i in np.where(y[:, c] == 1)[0] if assign[i] == -1]
        rng.shuffle(idx)
        for i in idx:
            if val_count[c] < target[c]:
                assign[i] = 1
                val_count += y[i]
            else:
                assign[i] = 0

    rest = np.where(assign == -1)[0]
    rng.shuffle(rest)
    n_val_rest = int(round(len(rest) * val_ratio))
    assign[rest[:n_val_rest]] = 1
    assign[rest[n_val_rest:]] = 0

    train_recs = [r for r, a in zip(records, assign) if a == 0]
    val_recs = [r for r, a in zip(records, assign) if a == 1]
    return train_recs, val_recs


def _to_coco_dict(
    records: List[Dict[str, Any]],
    class_names: List[str],
    base_dir: Path,
) -> Dict[str, Any]:
    categories = [{"id": i + 1, "name": name} for i, name in enumerate(class_names)]
    images = []
    annotations = []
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


def prepare_chestx_det10(
    zip_path: Path,
    out_dir: Path,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / ".extracted"
    if not marker.exists():
        print(f"[Prepare] Extracting {zip_path} -> {out_dir}")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(out_dir)
        marker.touch()

    raw_dir = out_dir / "raw_annotations"
    raw_train_json = raw_dir / "train.json"
    raw_test_json = raw_dir / "test.json"
    _download_if_missing(TRAIN_JSON_URL, raw_train_json)
    _download_if_missing(TEST_JSON_URL, raw_test_json)

    train_raw = json.loads(raw_train_json.read_text(encoding="utf-8"))
    test_raw = json.loads(raw_test_json.read_text(encoding="utf-8"))

    class_names = sorted({sym for item in train_raw for sym in item.get("syms", [])})
    class_to_id = {name: i + 1 for i, name in enumerate(class_names)}
    print(f"[Prepare] Classes ({len(class_names)}): {class_names}")

    train_img_dir = out_dir / "train_data" / "train"
    test_img_dir = out_dir / "test_data" / "test"
    train_index = _index_images(train_img_dir if train_img_dir.exists() else out_dir)
    test_index = _index_images(test_img_dir if test_img_dir.exists() else out_dir)

    train_all = _parse_chestx_records(train_raw, train_index, class_to_id)
    test_recs = _parse_chestx_records(test_raw, test_index, class_to_id)
    train_recs, val_recs = _stratified_split(train_all, len(class_names), val_ratio=val_ratio, seed=seed)

    ann_dir = out_dir / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    train_coco = _to_coco_dict(train_recs, class_names, train_img_dir)
    val_coco = _to_coco_dict(val_recs, class_names, train_img_dir)
    test_coco = _to_coco_dict(test_recs, class_names, test_img_dir)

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

    summary = {
        "classes": class_names,
        "train_images": len(train_recs),
        "train_boxes": len(train_coco["annotations"]),
        "val_images": len(val_recs),
        "val_boxes": len(val_coco["annotations"]),
        "test_images": len(test_recs),
        "test_boxes": len(test_coco["annotations"]),
    }
    print("[Prepare] Summary:", json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare ChestX-Det10 dataset")
    parser.add_argument("--zip", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare_chestx_det10(Path(args.zip), Path(args.out_dir), val_ratio=args.val_ratio, seed=args.seed)


if __name__ == "__main__":
    main()
