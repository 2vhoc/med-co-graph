"""CLI helper to convert image folders (train_data/train, test_data/test) into standard COCO JSONs."""

from __future__ import annotations

import argparse
from pathlib import Path

from data.coco_adapter import build_coco_from_folder, split_coco_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 80/20 COCO JSON files for X-ray detection")
    parser.add_argument("--root", type=str, required=True, help="Dataset root containing train_data/train and test_data/test")
    parser.add_argument("--label-source", type=str, required=True, help="Path to CSV file or YOLO/VOC label folder or COCO JSON for train")
    parser.add_argument("--label-format", type=str, default="csv", choices=["csv", "yolo", "voc", "coco"])
    parser.add_argument("--test-label-source", type=str, default=None, help="Optional label source for test_data/test")
    parser.add_argument("--test-label-format", type=str, default="unlabeled", choices=["csv", "yolo", "voc", "coco", "unlabeled"])
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.root)
    train_img_dir = root / "train_data" / "train"
    test_img_dir = root / "test_data" / "test"
    ann_dir = root / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)

    full_train_json = ann_dir / "full_train_coco.json"
    build_coco_from_folder(
        images_dir=train_img_dir,
        output_json=full_train_json,
        label_source=args.label_source,
        label_format=args.label_format,
    )
    train_coco, val_coco = split_coco_dataset(
        coco_json_path=full_train_json,
        train_out_json=ann_dir / "train_coco.json",
        val_out_json=ann_dir / "val_coco.json",
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    n_tr, n_va = len(train_coco["images"]), len(val_coco["images"])
    tot = max(1, n_tr + n_va)
    print(
        f"Prepared 80/20 split -> train_coco.json ({n_tr} imgs, {100*n_tr/tot:.1f}%) "
        f"| val_coco.json ({n_va} imgs, {100*n_va/tot:.1f}%)"
    )

    if test_img_dir.exists():
        ordered_names = [c["name"] for c in sorted(train_coco["categories"], key=lambda x: x["id"])]
        test_coco = build_coco_from_folder(
            images_dir=test_img_dir,
            output_json=ann_dir / "test_coco.json",
            label_source=args.test_label_source,
            label_format=args.test_label_format,
            class_names=ordered_names,
        )
        print(
            f"Prepared held-out test_coco.json ({len(test_coco['images'])} imgs, "
            f"{len(test_coco['annotations'])} annotations, format={args.test_label_format})"
        )


if __name__ == "__main__":
    main()
