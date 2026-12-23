"""PyTorch Dataset and DataLoader builders for COCO-formatted X-ray object detection."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF


class CocoXrayDataset(Dataset):
    """Dataset reading standard COCO JSON alongside an image directory."""

    def __init__(
        self,
        images_dir: str | Path,
        coco_json_path: str | Path,
        train: bool = True,
        hflip_prob: float = 0.5,
        jitter_prob: float = 0.3,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.coco_json_path = Path(coco_json_path)
        self.train = train
        self.hflip_prob = hflip_prob
        self.jitter_prob = jitter_prob

        coco = json.loads(self.coco_json_path.read_text(encoding="utf-8"))
        self.images: List[dict] = coco["images"]
        self.categories: List[dict] = sorted(coco.get("categories", []), key=lambda c: c["id"])

        # Contiguous label mapping: category_id -> 1..C (0 reserved for Background)
        self.cat_id_to_label: Dict[int, int] = {
            cat["id"]: idx + 1 for idx, cat in enumerate(self.categories)
        }
        self.label_to_cat_id: Dict[int, int] = {v: k for k, v in self.cat_id_to_label.items()}
        self.label_to_name: Dict[int, str] = {0: "Background"}
        for cat in self.categories:
            self.label_to_name[self.cat_id_to_label[cat["id"]]] = cat["name"]

        self.anns_by_img: Dict[int, List[dict]] = defaultdict(list)
        for ann in coco.get("annotations", []):
            if ann.get("iscrowd", 0) == 0 and ann["bbox"][2] > 1.0 and ann["bbox"][3] > 1.0:
                self.anns_by_img[ann["image_id"]].append(ann)

    @property
    def num_classes(self) -> int:
        return len(self.categories) + 1  # foreground classes + background(0)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        img_meta = self.images[idx]
        img_id = int(img_meta["id"])
        img_path = self.images_dir / img_meta["file_name"]
        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        boxes: List[List[float]] = []
        labels: List[int] = []
        areas: List[float] = []
        iscrowd: List[int] = []

        for ann in self.anns_by_img.get(img_id, []):
            bx, by, bw, bh = ann["bbox"]
            x1 = max(0.0, float(bx))
            y1 = max(0.0, float(by))
            x2 = min(float(w), x1 + float(bw))
            y2 = min(float(h), y1 + float(bh))
            if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(self.cat_id_to_label[ann["category_id"]])
            areas.append((x2 - x1) * (y2 - y1))
            iscrowd.append(0)

        if self.train:
            if random.random() < self.hflip_prob:
                img = TF.hflip(img)
                boxes = [[w - x2, y1, w - x1, y2] for (x1, y1, x2, y2) in boxes]
            if random.random() < self.jitter_prob:
                img = ImageEnhance.Contrast(img).enhance(random.uniform(0.9, 1.15))
                img = ImageEnhance.Brightness(img).enhance(random.uniform(0.9, 1.1))

        tensor_img = TF.to_tensor(img)
        if boxes:
            boxes_t = torch.tensor(boxes, dtype=torch.float32)
            labels_t = torch.tensor(labels, dtype=torch.int64)
            areas_t = torch.tensor(areas, dtype=torch.float32)
            iscrowd_t = torch.tensor(iscrowd, dtype=torch.int64)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
            areas_t = torch.zeros((0,), dtype=torch.float32)
            iscrowd_t = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([img_id], dtype=torch.int64),
            "area": areas_t,
            "iscrowd": iscrowd_t,
        }
        return tensor_img, target


def detection_collate_fn(batch):
    return tuple(zip(*batch))


def build_dataloaders(
    train_images_dir: str | Path,
    train_coco_json: str | Path,
    val_images_dir: str | Path,
    val_coco_json: str | Path,
    batch_size: int = 4,
    num_workers: int = 2,
    pin_memory: bool = True,
) -> Tuple[CocoXrayDataset, CocoXrayDataset, DataLoader, DataLoader]:
    train_ds = CocoXrayDataset(train_images_dir, train_coco_json, train=True)
    val_ds = CocoXrayDataset(val_images_dir, val_coco_json, train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=detection_collate_fn,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=detection_collate_fn,
        pin_memory=pin_memory,
    )
    return train_ds, val_ds, train_loader, val_loader
