"""Flexible COCO JSON adapter for folders of X-ray images + CSV/YOLO/VOC/COCO annotations."""

from __future__ import annotations

import csv
import json
import random
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _list_images(images_dir: Path) -> List[Path]:
    return sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _load_image_size(path: Path) -> Tuple[int, int]:
    with Image.open(path) as im:
        return im.size  # (width, height)


def _parse_csv_annotations(
    csv_path: Path,
    image_lookup: Dict[str, Tuple[int, int, int]],
    class_to_id: Dict[str, int],
) -> List[dict]:
    """Parse VinDr-CXR / RSNA-like CSV with either xyxy or xywh columns."""
    annotations: List[dict] = []
    ann_id = 1
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])
        img_col = next((c for c in ("file_name", "image_id", "filename", "image") if c in cols), None)
        cls_col = next((c for c in ("class_name", "label", "category", "class_id") if c in cols), None)
        if img_col is None or cls_col is None:
            raise ValueError(f"CSV {csv_path} missing image or class columns. Found: {sorted(cols)}")

        has_xyxy = {"x_min", "y_min", "x_max", "y_max"}.issubset(cols)
        has_xywh = {"x", "y", "w", "h"}.issubset(cols) or {"x", "y", "width", "height"}.issubset(cols)
        if not (has_xyxy or has_xywh):
            raise ValueError(f"CSV {csv_path} missing bbox columns (xyxy or xywh). Found: {sorted(cols)}")

        for row in reader:
            raw_img = row[img_col].strip()
            meta = image_lookup.get(raw_img) or image_lookup.get(Path(raw_img).stem)
            if meta is None:
                continue
            img_id, _, _ = meta
            cls_val = row[cls_col].strip()
            if cls_val == "" or cls_val.lower() in {"no finding", "normal", "none", "nan"}:
                continue
            if cls_val not in class_to_id:
                class_to_id[cls_val] = len(class_to_id) + 1
            cat_id = class_to_id[cls_val]

            if has_xyxy:
                x1, y1, x2, y2 = float(row["x_min"]), float(row["y_min"]), float(row["x_max"]), float(row["y_max"])
                w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
            else:
                x1 = float(row["x"])
                y1 = float(row["y"])
                w = float(row.get("w") or row["width"])
                h = float(row.get("h") or row["height"])

            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cat_id,
                    "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                    "area": round(w * h, 2),
                    "iscrowd": 0,
                }
            )
            ann_id += 1
    return annotations


def _parse_yolo_annotations(
    labels_dir: Path,
    images: List[dict],
    class_names: Optional[Sequence[str]],
) -> Tuple[List[dict], Dict[str, int]]:
    class_to_id: Dict[str, int] = {name: i + 1 for i, name in enumerate(class_names or [])}
    annotations: List[dict] = []
    ann_id = 1
    for img in images:
        stem = Path(img["file_name"]).stem
        txt_path = labels_dir / f"{stem}.txt"
        if not txt_path.exists():
            continue
        iw, ih = img["width"], img["height"]
        for line in txt_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            raw_cls = int(float(parts[0]))
            cx, cy, bw, bh = [float(v) for v in parts[1:5]]
            cls_name = class_names[raw_cls] if class_names and raw_cls < len(class_names) else f"class_{raw_cls}"
            if cls_name not in class_to_id:
                class_to_id[cls_name] = len(class_to_id) + 1
            w = max(1.0, bw * iw)
            h = max(1.0, bh * ih)
            x = max(0.0, cx * iw - w / 2.0)
            y = max(0.0, cy * ih - h / 2.0)
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img["id"],
                    "category_id": class_to_id[cls_name],
                    "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                    "area": round(w * h, 2),
                    "iscrowd": 0,
                }
            )
            ann_id += 1
    return annotations, class_to_id


def _parse_voc_annotations(
    xml_dir: Path,
    images: List[dict],
    class_to_id: Dict[str, int],
) -> List[dict]:
    annotations: List[dict] = []
    ann_id = 1
    for img in images:
        xml_path = xml_dir / f"{Path(img['file_name']).stem}.xml"
        if not xml_path.exists():
            continue
        root = ET.parse(xml_path).getroot()
        for obj in root.findall("object"):
            name = (obj.findtext("name") or "").strip()
            if not name:
                continue
            if name not in class_to_id:
                class_to_id[name] = len(class_to_id) + 1
            bnd = obj.find("bndbox")
            if bnd is None:
                continue
            x1 = float(bnd.findtext("xmin", "0"))
            y1 = float(bnd.findtext("ymin", "0"))
            x2 = float(bnd.findtext("xmax", "0"))
            y2 = float(bnd.findtext("ymax", "0"))
            w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img["id"],
                    "category_id": class_to_id[name],
                    "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                    "area": round(w * h, 2),
                    "iscrowd": 0,
                }
            )
            ann_id += 1
    return annotations


def build_coco_from_folder(
    images_dir: str | Path,
    output_json: str | Path,
    label_source: Optional[str | Path] = None,
    label_format: str = "unlabeled",
    class_names: Optional[Sequence[str]] = None,
) -> dict:
    """Build a standard COCO JSON file from an image folder + optional CSV/YOLO/VOC/COCO labels."""
    img_dir = Path(images_dir)
    img_paths = _list_images(img_dir)
    if not img_paths:
        raise FileNotFoundError(f"No images found in {img_dir}")

    if label_format == "coco" and label_source is not None:
        coco = json.loads(Path(label_source).read_text(encoding="utf-8"))
        Path(output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(output_json).write_text(json.dumps(coco, indent=2), encoding="utf-8")
        return coco

    images: List[dict] = []
    image_lookup: Dict[str, Tuple[int, int, int]] = {}
    for idx, p in enumerate(img_paths, start=1):
        w, h = _load_image_size(p)
        images.append({"id": idx, "file_name": p.name, "width": w, "height": h})
        image_lookup[p.name] = (idx, w, h)
        image_lookup[p.stem] = (idx, w, h)

    class_to_id: Dict[str, int] = {name: i + 1 for i, name in enumerate(class_names or [])}
    annotations: List[dict] = []

    if label_format == "csv" and label_source is not None:
        annotations = _parse_csv_annotations(Path(label_source), image_lookup, class_to_id)
    elif label_format == "yolo" and label_source is not None:
        annotations, class_to_id = _parse_yolo_annotations(Path(label_source), images, class_names)
    elif label_format == "voc" and label_source is not None:
        annotations = _parse_voc_annotations(Path(label_source), images, class_to_id)
    elif label_format != "unlabeled":
        raise ValueError(f"Unsupported label_format={label_format!r}")

    categories = [
        {"id": cid, "name": cname, "supercategory": "lesion"}
        for cname, cid in sorted(class_to_id.items(), key=lambda kv: kv[1])
    ]
    coco = {
        "info": {"description": f"Converted from {img_dir.name} ({label_format})", "version": "1.0"},
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(coco, indent=2), encoding="utf-8")
    return coco


def split_coco_dataset(
    coco_json_path: str | Path,
    train_out_json: str | Path,
    val_out_json: str | Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[dict, dict]:
    """Stratified image-level split of a COCO JSON into train_coco.json and val_coco.json."""
    coco = json.loads(Path(coco_json_path).read_text(encoding="utf-8"))
    images = coco["images"]
    annotations = coco["annotations"]

    img_to_anns: Dict[int, List[dict]] = defaultdict(list)
    for ann in annotations:
        img_to_anns[ann["image_id"]].append(ann)

    # Group images by primary (rarest) category so rare classes stay balanced across splits
    cat_counts: Dict[int, int] = defaultdict(int)
    for ann in annotations:
        cat_counts[ann["category_id"]] += 1

    buckets: Dict[int, List[dict]] = defaultdict(list)
    for img in images:
        anns = img_to_anns.get(img["id"], [])
        if not anns:
            buckets[0].append(img)
        else:
            rarest_cat = min((a["category_id"] for a in anns), key=lambda cid: cat_counts[cid])
            buckets[rarest_cat].append(img)

    rng = random.Random(seed)
    target_val = max(1, int(round(len(images) * val_ratio))) if len(images) >= 2 else 0
    val_ids = set()
    remaining_ids: List[int] = []
    for _, bucket_imgs in sorted(buckets.items()):
        shuffled = list(bucket_imgs)
        rng.shuffle(shuffled)
        n_val = int(round(len(shuffled) * val_ratio)) if len(shuffled) > 1 else 0
        for img in shuffled[:n_val]:
            val_ids.add(img["id"])
        for img in shuffled[n_val:]:
            remaining_ids.append(img["id"])

    # Adjust to hit exact 80/20 (1 - val_ratio / val_ratio) count across all images
    if len(val_ids) < target_val and remaining_ids:
        rng.shuffle(remaining_ids)
        need = target_val - len(val_ids)
        val_ids.update(remaining_ids[:need])
    elif len(val_ids) > target_val:
        val_list = sorted(val_ids)
        rng.shuffle(val_list)
        val_ids = set(val_list[:target_val])

    train_imgs = [im for im in images if im["id"] not in val_ids]
    val_imgs = [im for im in images if im["id"] in val_ids]
    train_anns = [a for a in annotations if a["image_id"] not in val_ids]
    val_anns = [a for a in annotations if a["image_id"] in val_ids]

    def _pack(imgs: Iterable[dict], anns: Iterable[dict], tag: str) -> dict:
        return {
            "info": {**coco.get("info", {}), "split": tag},
            "images": list(imgs),
            "annotations": list(anns),
            "categories": coco["categories"],
        }

    train_coco = _pack(train_imgs, train_anns, "train")
    val_coco = _pack(val_imgs, val_anns, "val")

    Path(train_out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(train_out_json).write_text(json.dumps(train_coco, indent=2), encoding="utf-8")
    Path(val_out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(val_out_json).write_text(json.dumps(val_coco, indent=2), encoding="utf-8")
    return train_coco, val_coco
