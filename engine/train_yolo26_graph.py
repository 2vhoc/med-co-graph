"""Training & evaluation pipeline for YOLO26m + Region-level Multi-Prototype GraphBank.

Features:
- Warm-start K-Means initialization for 5 morphology prototypes per node
- Checkpoint save/resume (`--resume auto` checks local output_dir then Google Drive backup)
- Non-blocking background thread upload to Google Drive after every epoch
- Per-epoch COCO JSON prediction export for metric recomputation without retraining
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from data.dataset import CocoXrayDataset, detection_collate_fn
from engine.async_drive_sync import AsyncDriveSync
from engine.coco_metrics import evaluate_coco_metrics, save_coco_predictions
from models.graph_bank import CooccurrenceGraphSpec, build_cooccurrence_graph_from_coco
from models.yolo26_graph_detector import YOLO26GraphDetector


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _atomic_json_save(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _create_smoke_dataset(smoke_root: Path) -> Dict[str, Path]:
    """Create a tiny synthetic multi-label COCO dataset with overlapping A+B lesions."""
    train_img_dir = smoke_root / "train_images"
    val_img_dir = smoke_root / "val_images"
    train_img_dir.mkdir(parents=True, exist_ok=True)
    val_img_dir.mkdir(parents=True, exist_ok=True)

    categories = [
        {"id": 1, "name": "Cardiomegaly"},
        {"id": 2, "name": "Effusion"},
        {"id": 3, "name": "Infiltration"},
    ]

    def _make_split(img_dir: Path, n_imgs: int, start_id: int) -> Dict[str, Any]:
        images = []
        annotations = []
        ann_id = start_id * 100
        rng = random.Random(start_id)
        for i in range(n_imgs):
            img_id = start_id + i
            fname = f"img_{img_id:04d}.png"
            w, h = 256, 256
            im = Image.new("RGB", (w, h), color=(30, 30, 35))
            draw = ImageDraw.Draw(im)

            # Overlapping pair (Cardiomegaly=1 + Effusion=2) in ~60% of images
            x1, y1, bw, bh = rng.randint(30, 90), rng.randint(30, 90), 80, 80
            draw.rectangle([x1, y1, x1 + bw, y1 + bh], fill=(180, 120, 120))
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "bbox": [x1, y1, bw, bh],
                    "area": float(bw * bh),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

            if i % 5 != 0:
                ox = x1 + rng.randint(-10, 15)
                oy = y1 + rng.randint(-10, 15)
                draw.rectangle([ox, oy, ox + 75, oy + 75], outline=(120, 200, 180), width=4)
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": 2,
                        "bbox": [ox, oy, 75, 75],
                        "area": float(75 * 75),
                        "iscrowd": 0,
                    }
                )
                ann_id += 1

            if i % 2 == 0:
                ix, iy = rng.randint(130, 170), rng.randint(130, 170)
                draw.ellipse([ix, iy, ix + 55, iy + 55], fill=(150, 150, 210))
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": 3,
                        "bbox": [ix, iy, 55, 55],
                        "area": float(55 * 55),
                        "iscrowd": 0,
                    }
                )
                ann_id += 1

            im.save(img_dir / fname)
            images.append({"id": img_id, "file_name": fname, "width": w, "height": h})
        return {"images": images, "annotations": annotations, "categories": categories}

    train_coco = _make_split(train_img_dir, n_imgs=12, start_id=1)
    val_coco = _make_split(val_img_dir, n_imgs=6, start_id=101)

    train_json = smoke_root / "train_coco.json"
    val_json = smoke_root / "val_coco.json"
    train_json.write_text(json.dumps(train_coco, indent=2), encoding="utf-8")
    val_json.write_text(json.dumps(val_coco, indent=2), encoding="utf-8")
    return {
        "train_images": train_img_dir,
        "val_images": val_img_dir,
        "train_json": train_json,
        "val_json": val_json,
    }


def _resolve_resume_path(resume_arg: Optional[str], output_dir: Path, drive_dir: Optional[Path]) -> Optional[Path]:
    if not resume_arg or resume_arg.lower() == "none":
        return None
    if resume_arg.lower() == "auto":
        local_ckpt = output_dir / "checkpoints" / "last.pt"
        if local_ckpt.exists():
            return local_ckpt
        if drive_dir is not None:
            drive_ckpt = drive_dir / "checkpoints" / "last.pt"
            if drive_ckpt.exists():
                local_ckpt.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(drive_ckpt, local_ckpt)
                return local_ckpt
        return None
    p = Path(resume_arg)
    return p if p.exists() else None


@torch.no_grad()
def run_warm_start(
    model: YOLO26GraphDetector,
    train_loader: DataLoader,
    max_batches: int = 50,
    seed: int = 42,
) -> Dict[int, int]:
    """Collect RoI features from train batches and initialize K=5 prototypes/node via K-Means."""
    merged: Dict[int, List[torch.Tensor]] = {}
    for b_idx, (images, targets) in enumerate(tqdm(train_loader, desc="[Warm-Start] Extracting RoIs", leave=False)):
        if b_idx >= max_batches:
            break
        gt_boxes = [t["boxes"] for t in targets]
        gt_labels = [t["labels"] for t in targets]
        batch_feats = model.extract_gt_and_bg_features(images, gt_boxes, gt_labels)
        for node_id, vecs in batch_feats.items():
            merged.setdefault(node_id, []).extend(vecs)

    features_by_node = {
        node_id: torch.stack(vecs, dim=0) for node_id, vecs in merged.items() if len(vecs) > 0
    }
    return model.graph_bank.warm_start_from_features(features_by_node, seed=seed)


@torch.no_grad()
def run_validation(
    model: YOLO26GraphDetector,
    val_loader: DataLoader,
    val_ds: CocoXrayDataset,
    val_gt_json: Path,
    pred_out_path: Path,
    eval_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    model.eval()
    coco_preds: List[Dict[str, Any]] = []

    for images, targets in tqdm(val_loader, desc="[Val] Inference", leave=False):
        outputs = model.forward_infer(
            images,
            score_thresh=float(eval_cfg.get("score_thresh", 0.05)),
            nms_iou=float(eval_cfg.get("nms_iou", 0.60)),
            max_det=int(eval_cfg.get("max_det", 300)),
        )
        for out, tgt in zip(outputs, targets):
            img_id = int(tgt["image_id"].item())
            boxes = out["boxes"].detach().cpu().numpy()
            scores = out["scores"].detach().cpu().numpy()
            labels = out["labels"].detach().cpu().numpy()
            for box, score, lbl in zip(boxes, scores, labels):
                lbl_int = int(lbl)
                if lbl_int not in val_ds.label_to_cat_id:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box]
                w = max(0.0, x2 - x1)
                h = max(0.0, y2 - y1)
                if w <= 1.0 or h <= 1.0:
                    continue
                coco_preds.append(
                    {
                        "image_id": img_id,
                        "category_id": int(val_ds.label_to_cat_id[lbl_int]),
                        "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                        "score": round(float(score), 6),
                    }
                )

    save_coco_predictions(coco_preds, pred_out_path)
    return evaluate_coco_metrics(
        gt_json_path=val_gt_json,
        pred_json_path=pred_out_path,
        score_thresh_pr=float(eval_cfg.get("score_thresh_pr", 0.25)),
        iou_thresh_pr=float(eval_cfg.get("iou_thresh_pr", 0.50)),
    )


def train_yolo26_graph(
    cfg: Dict[str, Any],
    output_dir: Path,
    drive_dir: Optional[Path] = None,
    resume: str = "auto",
    smoke_test: bool = False,
    use_dummy_backbone: bool = False,
) -> Dict[str, Any]:
    seed = int(cfg.get("project", {}).get("seed", 42))
    set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if smoke_test:
        paths = _create_smoke_dataset(output_dir / "_smoke_data")
        train_img_dir = paths["train_images"]
        val_img_dir = paths["val_images"]
        train_json = paths["train_json"]
        val_json = paths["val_json"]
        test_img_dir: Optional[Path] = None
        test_json: Optional[Path] = None
    else:
        data_cfg = cfg["data"]
        root = Path(data_cfg["root_dir"])
        train_img_dir = root / data_cfg["train_images_dir"]
        val_img_dir = root / data_cfg["val_images_dir"]
        train_json = root / data_cfg["train_coco_json"]
        val_json = root / data_cfg["val_coco_json"]
        t_img = data_cfg.get("test_images_dir")
        t_json = data_cfg.get("test_coco_json")
        test_img_dir = (root / t_img) if t_img and (root / t_img).exists() else None
        test_json = (root / t_json) if t_json and (root / t_json).exists() else None

    train_cfg = cfg["train"]
    model_cfg = cfg["model"]
    gb_cfg = model_cfg["graph_bank"]
    eval_cfg = cfg["eval"]

    batch_size = int(train_cfg["batch_size"])
    num_workers = 0 if smoke_test else int(train_cfg.get("num_workers", 2))
    pin_memory = device.type == "cuda"

    train_ds = CocoXrayDataset(train_img_dir, train_json, train=True)
    val_ds = CocoXrayDataset(val_img_dir, val_json, train=False)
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

    num_disease_classes = len(train_ds.categories)
    cat_id_to_idx = {cat["id"]: idx for idx, cat in enumerate(train_ds.categories)}
    class_names = [cat["name"] for cat in train_ds.categories]

    drive_sync = AsyncDriveSync(drive_dir=drive_dir, enabled=drive_dir is not None)
    try:
        # Save a local copy of validation GT COCO JSON for future metric recomputation
        val_gt_copy = output_dir / "val_gt_coco.json"
        if not val_gt_copy.exists():
            shutil.copy2(val_json, val_gt_copy)
            drive_sync.sync_file(val_gt_copy, "val_gt_coco.json")

        resume_ckpt_path = _resolve_resume_path(resume, output_dir, drive_dir)
        ckpt_data: Optional[Dict[str, Any]] = None
        if resume_ckpt_path is not None:
            ckpt_data = torch.load(resume_ckpt_path, map_location="cpu", weights_only=False)
            graph_spec = CooccurrenceGraphSpec.from_dict(ckpt_data["graph_spec"])
            print(f"[Resume] Loaded checkpoint from {resume_ckpt_path} (epoch {ckpt_data['epoch']})")
        else:
            graph_spec = build_cooccurrence_graph_from_coco(
                coco_json_path=train_json,
                cat_id_to_idx=cat_id_to_idx,
                class_names=class_names,
                overlap_iou=float(gb_cfg.get("overlap_iou", 0.30)),
                max_composite_nodes=int(gb_cfg.get("max_composite_nodes", 16)),
                min_pair_count=int(gb_cfg.get("min_pair_count", 3)),
                include_background=bool(gb_cfg.get("include_background", True)),
                image_level_weight=float(gb_cfg.get("image_level_weight", 0.15)),
            )

        graph_spec_path = output_dir / "graph_spec.json"
        graph_spec.save_json(graph_spec_path)
        drive_sync.sync_file(graph_spec_path, "graph_spec.json")

        model = YOLO26GraphDetector(
            num_classes=num_disease_classes,
            graph_spec=graph_spec,
            weights_path=str(model_cfg.get("weights_path", "yolo26m.pt")),
            img_size=int(model_cfg.get("img_size", 640)),
            feat_dim=int(model_cfg.get("feat_dim", 512)),
            fpn_dim=int(model_cfg.get("fpn_dim", 256)),
            num_prototypes=int(gb_cfg.get("num_prototypes", 5)),
            proj_dim=int(gb_cfg.get("proj_dim", 256)),
            gnn_dim=int(gb_cfg.get("gnn_dim", 128)),
            num_heads=int(gb_cfg.get("num_heads", 4)),
            gnn_layers=int(gb_cfg.get("gnn_layers", 2)),
            ema_momentum=float(gb_cfg.get("ema_momentum", 0.99)),
            proto_temp=float(gb_cfg.get("proto_temp", 0.10)),
            init_gate=float(gb_cfg.get("init_gate", 0.0)),
            dropout=float(gb_cfg.get("dropout", 0.20)),
            freeze_yolo=bool(model_cfg.get("freeze_yolo", True)),
            max_proposals_per_img=int(model_cfg.get("max_proposals_per_img", 150)),
            proposal_conf_thresh=float(model_cfg.get("proposal_conf_thresh", 0.01)),
            use_dummy_backbone=use_dummy_backbone,
        ).to(device)

        if model.yolo_nc != num_disease_classes:
            print(
                f"[Stage 2 Warning] Loaded YOLO weights have nc={model.yolo_nc}, "
                f"expected num_disease_classes={num_disease_classes} (neutral base_logits prior will be used).",
                flush=True,
            )
        else:
            print(
                f"[Stage 2] Verified Stage-1 YOLO weights match dataset nc={num_disease_classes}.",
                flush=True,
            )

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=float(train_cfg.get("lr", 3e-4)),
            weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        )
        total_epochs = int(train_cfg["epochs"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_epochs))
        use_amp = bool(train_cfg.get("amp", True) and device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        start_epoch = 1
        best_map50 = -1.0
        epochs_no_improve = 0
        patience = int(train_cfg.get("patience", 10))
        history: List[Dict[str, Any]] = []

        if ckpt_data is not None:
            model.load_state_dict(ckpt_data["model"])
            optimizer.load_state_dict(ckpt_data["optimizer"])
            scheduler.load_state_dict(ckpt_data["scheduler"])
            if "scaler" in ckpt_data and use_amp:
                scaler.load_state_dict(ckpt_data["scaler"])
            start_epoch = int(ckpt_data["epoch"]) + 1
            best_map50 = float(ckpt_data.get("best_map50", -1.0))
            epochs_no_improve = int(ckpt_data.get("epochs_no_improve", 0))
            history = list(ckpt_data.get("history", []))
        else:
            warm_counts = run_warm_start(
                model,
                train_loader,
                max_batches=int(train_cfg.get("warm_start_batches", 50)),
                seed=seed,
            )
            print(
                f"[Warm-Start] Initialized prototypes for {len(warm_counts)}/{graph_spec.num_nodes} nodes",
                flush=True,
            )

        bench_stats = model.benchmark_stats(device=device, warmup=2 if smoke_test else 5, runs=5 if smoke_test else 20)
        print(
            f"[Model] Graph nodes={graph_spec.num_nodes} (composites={len(graph_spec.composite_pairs)}), stats={bench_stats}",
            flush=True,
        )

        if ckpt_data is None and not smoke_test:
            ep0_pred_path = output_dir / "coco_preds" / "val_preds_epoch_000.json"
            ep0_metrics = run_validation(
                model=model,
                val_loader=val_loader,
                val_ds=val_ds,
                val_gt_json=val_json,
                pred_out_path=ep0_pred_path,
                eval_cfg=eval_cfg,
            )
            ep0_path = output_dir / "epoch0_val_metrics.json"
            _atomic_json_save(ep0_metrics, ep0_path)
            drive_sync.sync_file(ep0_path, "epoch0_val_metrics.json")
            print(
                f"[Epoch 0 Baseline Check] mAP@0.5={ep0_metrics['mAP_50']:.2f} | "
                f"mAP@0.5:0.95={ep0_metrics['mAP_50_95']:.2f} | "
                f"P={ep0_metrics['precision_pct']:.1f}% R={ep0_metrics['recall_pct']:.1f}% | "
                f"preds={ep0_metrics['num_predictions']}",
                flush=True,
            )

        for epoch in range(start_epoch, total_epochs + 1):
            model.train()
            running = {"loss_total": 0.0, "loss_cls": 0.0, "loss_con": 0.0, "loss_div": 0.0}
            steps = 0

            pbar = tqdm(train_loader, desc=f"[Epoch {epoch}/{total_epochs}] Train", leave=False)
            for images, targets in pbar:
                gt_boxes = [t["boxes"] for t in targets]
                gt_labels = [t["labels"] for t in targets]

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    losses = model.forward_train(
                        images,
                        gt_boxes,
                        gt_labels,
                        contrastive_weight=float(train_cfg.get("contrastive_weight", 0.25)),
                        contrastive_temp=float(train_cfg.get("contrastive_temp", 0.10)),
                        diversity_weight=float(train_cfg.get("diversity_weight", 0.05)),
                        focal_gamma=float(train_cfg.get("focal_gamma", 1.5)),
                    )

                scaler.scale(losses["loss_total"]).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=float(train_cfg.get("grad_clip", 5.0)))
                scaler.step(optimizer)
                scaler.update()

                for k in running:
                    running[k] += float(losses[k].item())
                steps += 1
                pbar.set_postfix(loss=f"{running['loss_total'] / steps:.4f}")

            scheduler.step()
            train_metrics = {k: round(v / max(1, steps), 5) for k, v in running.items()}

            pred_path = output_dir / "coco_preds" / f"val_preds_epoch_{epoch:03d}.json"
            val_metrics = run_validation(
                model=model,
                val_loader=val_loader,
                val_ds=val_ds,
                val_gt_json=val_json,
                pred_out_path=pred_path,
                eval_cfg=eval_cfg,
            )

            epoch_record = {
                "epoch": epoch,
                "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
                "train": train_metrics,
                "val": val_metrics,
                "model_stats": bench_stats,
            }
            history.append(epoch_record)

            metrics_path = output_dir / "metrics" / f"val_metrics_epoch_{epoch:03d}.json"
            history_path = output_dir / "history.json"
            _atomic_json_save(epoch_record, metrics_path)
            _atomic_json_save(history, history_path)

            is_best = float(val_metrics["mAP_50"]) > best_map50
            if is_best:
                best_map50 = float(val_metrics["mAP_50"])
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            ckpt_payload = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "best_map50": best_map50,
                "epochs_no_improve": epochs_no_improve,
                "history": history,
                "graph_spec": graph_spec.to_dict(),
                "config": cfg,
            }
            last_ckpt_path = output_dir / "checkpoints" / "last.pt"
            _atomic_torch_save(ckpt_payload, last_ckpt_path)

            # Enqueue Drive sync on background worker thread
            drive_sync.sync_file(pred_path, f"coco_preds/{pred_path.name}")
            drive_sync.sync_file(metrics_path, f"metrics/{metrics_path.name}")
            drive_sync.sync_file(history_path, "history.json")
            drive_sync.sync_file(last_ckpt_path, "checkpoints/last.pt")

            if is_best:
                best_ckpt_path = output_dir / "checkpoints" / "best.pt"
                best_pred_path = output_dir / "coco_preds" / "val_preds_best.json"
                best_metrics_path = output_dir / "metrics" / "val_metrics_best.json"
                _atomic_torch_save(ckpt_payload, best_ckpt_path)
                shutil.copy2(pred_path, best_pred_path)
                _atomic_json_save(epoch_record, best_metrics_path)
                drive_sync.sync_file(best_ckpt_path, "checkpoints/best.pt")
                drive_sync.sync_file(best_pred_path, "coco_preds/val_preds_best.json")
                drive_sync.sync_file(best_metrics_path, "metrics/val_metrics_best.json")

            print(
                f"[Epoch {epoch}/{total_epochs}] "
                f"loss={train_metrics['loss_total']:.4f} | "
                f"mAP@0.5={val_metrics['mAP_50']:.2f} | "
                f"mAP@0.5:0.95={val_metrics['mAP_50_95']:.2f} | "
                f"P={val_metrics['precision_pct']:.1f}% R={val_metrics['recall_pct']:.1f}%",
                flush=True,
            )

            if patience > 0 and epochs_no_improve >= patience:
                print(
                    f"[EarlyStopping] No val mAP@0.5 improvement for {patience} epochs. Stopping at epoch {epoch}.",
                    flush=True,
                )
                break

        test_metrics: Optional[Dict[str, Any]] = None
        if test_img_dir is not None and test_json is not None:
            best_ckpt_path = output_dir / "checkpoints" / "best.pt"
            if best_ckpt_path.exists():
                best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
                model.load_state_dict(best_ckpt["model"])
            test_ds = CocoXrayDataset(test_img_dir, test_json, train=False)
            test_loader = DataLoader(
                test_ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                collate_fn=detection_collate_fn,
                pin_memory=pin_memory,
            )
            test_gt_copy = output_dir / "test_gt_coco.json"
            if not test_gt_copy.exists():
                shutil.copy2(test_json, test_gt_copy)
                drive_sync.sync_file(test_gt_copy, "test_gt_coco.json")

            test_pred_path = output_dir / "coco_preds" / "test_preds_best.json"
            test_val_metrics = run_validation(
                model=model,
                val_loader=test_loader,
                val_ds=test_ds,
                val_gt_json=test_json,
                pred_out_path=test_pred_path,
                eval_cfg=eval_cfg,
            )
            test_record = {"split": "test", "val": test_val_metrics, "model_stats": bench_stats}
            test_metrics_path = output_dir / "metrics" / "test_metrics_best.json"
            _atomic_json_save(test_record, test_metrics_path)
            drive_sync.sync_file(test_pred_path, "coco_preds/test_preds_best.json")
            drive_sync.sync_file(test_metrics_path, "metrics/test_metrics_best.json")
            test_metrics = test_val_metrics
            print(
                f"[Test Best] mAP@0.5={test_val_metrics['mAP_50']:.2f} | "
                f"mAP@0.5:0.95={test_val_metrics['mAP_50_95']:.2f} | "
                f"P={test_val_metrics['precision_pct']:.1f}% R={test_val_metrics['recall_pct']:.1f}%",
                flush=True,
            )

        best_val_metrics_path = output_dir / "metrics" / "val_metrics_best.json"
        best_val_record = (
            json.loads(best_val_metrics_path.read_text(encoding="utf-8"))
            if best_val_metrics_path.exists()
            else (history[-1] if history else {})
        )
        best_val = best_val_record.get("val", {})
        best_epoch = int(best_val_record.get("epoch", len(history)))
        stage2_summary = {
            "stage": 2,
            "best_pt": str((output_dir / "checkpoints" / "best.pt").resolve()),
            "best_epoch": best_epoch,
            "best_map50": best_map50,
            "model_stats": bench_stats,
            "graph_summary": {
                "num_nodes": graph_spec.num_nodes,
                "num_diseases": graph_spec.num_classes,
                "composite_pairs": [
                    {
                        "pair": [graph_spec.class_names[a], graph_spec.class_names[b]],
                        "count": graph_spec.pair_counts.get(f"{a},{b}", 0),
                    }
                    for a, b in graph_spec.composite_pairs
                ],
            },
            "val": best_val,
            "test": test_metrics,
            "history": history,
        }
        stage2_summary_path = output_dir / "stage2_summary.json"
        _atomic_json_save(stage2_summary, stage2_summary_path)
        drive_sync.sync_file(stage2_summary_path, "stage2_summary.json")
        return stage2_summary
    finally:
        drive_sync.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO26m + Region-level GraphBank")
    parser.add_argument("--config", type=str, default="configs/yolo26_graph.yaml")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--drive-dir", type=str, default=None)
    parser.add_argument("--weights", type=str, default=None)
    parser.add_argument("--resume", type=str, default="auto", help="auto | none | path/to/ckpt.pt")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--use-dummy-backbone", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    if args.data_root is not None:
        cfg["data"]["root_dir"] = args.data_root
    if args.weights is not None:
        cfg["model"]["weights_path"] = args.weights
    if args.epochs is not None:
        cfg["train"]["epochs"] = int(args.epochs)
    if args.patience is not None:
        cfg["train"]["patience"] = int(args.patience)
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = int(args.batch_size)
    if args.img_size is not None:
        cfg["model"]["img_size"] = int(args.img_size)

    output_dir = Path(args.output_dir or cfg["project"]["output_dir"])
    drive_str = args.drive_dir if args.drive_dir is not None else cfg["project"].get("drive_backup_dir")
    drive_dir = Path(drive_str) if drive_str else None

    train_yolo26_graph(
        cfg=cfg,
        output_dir=output_dir,
        drive_dir=drive_dir,
        resume=args.resume,
        smoke_test=args.smoke_test,
        use_dummy_backbone=args.use_dummy_backbone,
    )


if __name__ == "__main__":
    main()
