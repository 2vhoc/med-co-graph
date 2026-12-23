"""Stage-1 Complementary Detector: Faster R-CNN ResNet50-FPN v2 with Frozen BatchNorm2d."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF
from tqdm.auto import tqdm

from data.dataset import CocoXrayDataset, detection_collate_fn
from engine.async_drive_sync import AsyncDriveSync
from engine.coco_metrics import evaluate_coco_metrics, save_coco_predictions


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _freeze_batchnorm(model: nn.Module) -> int:
    count = 0
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
            m.eval()
            for p in m.parameters():
                p.requires_grad = False
            count += 1
    return count


def _set_batchnorm_eval(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
            m.eval()


def build_fasterrcnn_model(
    num_classes: int,
    img_size: int = 1024,
    pretrained: bool = True,
    max_det: int = 150,
    score_thresh: float = 0.01,
    nms_thresh: float = 0.60,
) -> nn.Module:
    weights = "DEFAULT" if pretrained else None
    model = fasterrcnn_resnet50_fpn_v2(
        weights=weights,
        weights_backbone=None if weights else None,
        min_size=img_size,
        max_size=img_size,
        box_detections_per_img=max_det,
        box_score_thresh=score_thresh,
        box_nms_thresh=nms_thresh,
    )
    in_feats = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_feats, num_classes)
    _freeze_batchnorm(model)
    return model


@torch.no_grad()
def export_coco_view(
    model: nn.Module,
    loader: DataLoader,
    ds: CocoXrayDataset,
    out_path: Path,
    device: torch.device,
    hflip: bool = False,
    use_amp: bool = True,
) -> Path:
    model.eval()
    amp_dtype = _resolve_amp_dtype(device)
    coco_preds: List[Dict[str, Any]] = []

    for images, targets in tqdm(loader, desc=f"[Export] {'hflip' if hflip else 'orig'}", leave=False):
        proc_imgs: List[torch.Tensor] = []
        widths: List[float] = []
        for im in images:
            widths.append(float(im.shape[-1]))
            t = TF.hflip(im) if hflip else im
            proc_imgs.append(t.to(device, non_blocking=True))

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
            outputs = model(proc_imgs)

        for out, tgt, w_img in zip(outputs, targets, widths):
            img_id = int(tgt["image_id"].item())
            boxes = out["boxes"].detach().float().cpu().numpy()
            scores = out["scores"].detach().float().cpu().numpy()
            labels = out["labels"].detach().cpu().numpy()
            for box, sc, lbl in zip(boxes, scores, labels):
                lbl_int = int(lbl)
                if lbl_int not in ds.label_to_cat_id:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box]
                if hflip:
                    x1, x2 = w_img - x2, w_img - x1
                bw = max(0.0, x2 - x1)
                bh = max(0.0, y2 - y1)
                if bw <= 1.0 or bh <= 1.0:
                    continue
                coco_preds.append(
                    {
                        "image_id": img_id,
                        "category_id": int(ds.label_to_cat_id[lbl_int]),
                        "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                        "score": round(float(sc), 6),
                    }
                )

    return save_coco_predictions(coco_preds, out_path)


@torch.no_grad()
def _benchmark_frcnn(model: nn.Module, img_size: int, device: torch.device) -> Dict[str, Any]:
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    dummy = [torch.rand(3, img_size, img_size, device=device)]
    for _ in range(3):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(15):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    fps = float(15.0 / max(1e-6, time.perf_counter() - t0))
    return {
        "params_M": round(total_params / 1e6, 3),
        "trainable_params_M": round(trainable_params / 1e6, 3),
        "gflops": None,
        "fps": round(fps, 2),
    }


def _atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def train_fasterrcnn_stage1(
    data_root: Path,
    output_dir: Path,
    epochs: int = 20,
    patience: int = 6,
    batch_size: int = 4,
    num_workers: int = 2,
    img_size: int = 1024,
    lr_backbone: float = 7.5e-5,
    lr_head: float = 2.0e-4,
    weight_decay: float = 1e-4,
    grad_clip: float = 10.0,
    seed: int = 42,
    resume: str = "auto",
    drive_dir: Optional[Path] = None,
    export_1280: bool = False,
) -> Dict[str, Any]:
    set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    syncer = AsyncDriveSync(drive_dir) if drive_dir else None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = _resolve_amp_dtype(device)

    train_img_dir = data_root / "train_data" / "train"
    val_img_dir = data_root / "train_data" / "train"
    test_img_dir = data_root / "test_data" / "test"
    train_coco = data_root / "annotations" / "train_coco.json"
    val_coco = data_root / "annotations" / "val_coco.json"
    test_coco = data_root / "annotations" / "test_coco.json"

    train_ds = CocoXrayDataset(train_img_dir, train_coco, train=True, hflip_prob=0.5, jitter_prob=0.3)
    train_eval_ds = CocoXrayDataset(train_img_dir, train_coco, train=False)
    val_ds = CocoXrayDataset(val_img_dir, val_coco, train=False)
    test_ds = CocoXrayDataset(test_img_dir, test_coco, train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=detection_collate_fn,
        pin_memory=(device.type == "cuda"),
    )
    train_eval_loader = DataLoader(
        train_eval_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=detection_collate_fn,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=detection_collate_fn,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=detection_collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    model = build_fasterrcnn_model(num_classes=train_ds.num_classes, img_size=img_size, pretrained=True).to(device)

    backbone_params = [p for n, p in model.named_parameters() if n.startswith("backbone.body.") and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.body.") and p.requires_grad]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr_backbone},
            {"params": head_params, "lr": lr_head},
        ],
        weight_decay=weight_decay,
    )

    total_steps = max(1, epochs * max(1, len(train_loader)))
    warmup_steps = min(max(1, len(train_loader)), total_steps // 5)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    start_epoch = 1
    best_map50 = -1.0
    no_improve = 0
    history: List[Dict[str, Any]] = []

    last_ckpt = output_dir / "checkpoints" / "last.pt"
    best_ckpt_local = output_dir / "checkpoints" / "best.pt"
    if resume.lower() == "auto" and not last_ckpt.exists() and drive_dir is not None:
        drive_last = drive_dir / "checkpoints" / "last.pt"
        if drive_last.exists():
            last_ckpt.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(drive_last, last_ckpt)
            drive_best = drive_dir / "checkpoints" / "best.pt"
            if drive_best.exists() and not best_ckpt_local.exists():
                shutil.copy2(drive_best, best_ckpt_local)
    if resume.lower() == "auto" and last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        if ckpt.get("scaler_state") and scaler.is_enabled():
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_map50 = float(ckpt.get("best_map50", -1.0))
        no_improve = int(ckpt.get("no_improve", 0))
        history = list(ckpt.get("history", []))
        print(f"[Resume] Loaded Faster R-CNN checkpoint epoch {start_epoch - 1}", flush=True)

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        _set_batchnorm_eval(model)
        losses_epoch: List[float] = []
        skipped_nonfinite = 0

        for images, targets in tqdm(train_loader, desc=f"[FRCNN] Epoch {epoch}/{epochs}", leave=False):
            imgs_dev = [im.to(device, non_blocking=True) for im in images]
            tgts_dev = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss_dict = model(imgs_dev, tgts_dev)
                loss_total = sum(loss_dict.values())

            if not torch.isfinite(loss_total):
                skipped_nonfinite += 1
                continue

            if scaler.is_enabled():
                scale_before = scaler.get_scale()
                scaler.scale(loss_total).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale_before:
                    scheduler.step()
            else:
                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                scheduler.step()

            losses_epoch.append(float(loss_total.item()))

        val_ep_pred = export_coco_view(
            model,
            val_loader,
            val_ds,
            output_dir / "coco_preds" / f"val_preds_epoch_{epoch:03d}.json",
            device=device,
            hflip=False,
            use_amp=use_amp,
        )
        val_metrics = evaluate_coco_metrics(val_coco, val_ep_pred, score_thresh_pr=0.25, iou_thresh_pr=0.50)

        mean_loss = round(float(np.mean(losses_epoch)) if losses_epoch else 0.0, 4)
        ep_rec = {
            "epoch": epoch,
            "loss": mean_loss,
            "skipped_nonfinite": skipped_nonfinite,
            "val": val_metrics,
        }
        history.append(ep_rec)
        (output_dir / "history.json").write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")

        val_m50 = float(val_metrics["mAP_50"])
        if val_m50 > best_map50:
            best_map50 = val_m50
            no_improve = 0
            best_pred = output_dir / "coco_preds" / "val_preds_best.json"
            best_pred.parent.mkdir(parents=True, exist_ok=True)
            best_pred.write_text(val_ep_pred.read_text(encoding="utf-8"), encoding="utf-8")
            _atomic_torch_save(
                {"epoch": epoch, "model_state": model.state_dict(), "best_map50": best_map50},
                output_dir / "checkpoints" / "best.pt",
            )
        else:
            no_improve += 1

        _atomic_torch_save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict() if scaler.is_enabled() else None,
                "best_map50": best_map50,
                "no_improve": no_improve,
                "history": history,
            },
            last_ckpt,
        )

        print(
            f"[FRCNN Epoch {epoch:02d}/{epochs}] loss={mean_loss:.4f} (skip_nan={skipped_nonfinite}) | "
            f"Val mAP@0.5={val_m50:.2f} (best={best_map50:.2f}) | mAP@0.5:0.95={val_metrics['mAP_50_95']:.2f} | "
            f"P={val_metrics['precision_pct']}% R={val_metrics['recall_pct']}%",
            flush=True,
        )

        if syncer is not None:
            syncer.enqueue(output_dir, ["checkpoints/last.pt", "checkpoints/best.pt", "history.json", "coco_preds/val_preds_best.json"])

        if patience > 0 and no_improve >= patience:
            print(f"[EarlyStop] No Val mAP@0.5 improvement for {patience} epochs.", flush=True)
            break

    # Load best.pt and export views for WBF cross-family fusion
    best_pt = output_dir / "checkpoints" / "best.pt"
    if best_pt.exists():
        ckpt = torch.load(best_pt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])

    views_dir = output_dir / "views"
    val_orig = export_coco_view(model, val_loader, val_ds, views_dir / "val_orig.json", device=device, hflip=False, use_amp=use_amp)
    _ = export_coco_view(model, val_loader, val_ds, views_dir / "val_hflip.json", device=device, hflip=True, use_amp=use_amp)
    test_orig = export_coco_view(model, test_loader, test_ds, views_dir / "test_orig.json", device=device, hflip=False, use_amp=use_amp)
    _ = export_coco_view(model, test_loader, test_ds, views_dir / "test_hflip.json", device=device, hflip=True, use_amp=use_amp)
    _ = export_coco_view(model, train_eval_loader, train_eval_ds, views_dir / "train_orig.json", device=device, hflip=False, use_amp=use_amp)

    if export_1280 and hasattr(model, "transform"):
        orig_min_size = model.transform.min_size
        orig_max_size = model.transform.max_size
        try:
            model.transform.min_size = (1280,)
            model.transform.max_size = 1280
            _ = export_coco_view(model, val_loader, val_ds, views_dir / "val_1280_orig.json", device=device, hflip=False, use_amp=use_amp)
            _ = export_coco_view(model, val_loader, val_ds, views_dir / "val_1280_hflip.json", device=device, hflip=True, use_amp=use_amp)
            _ = export_coco_view(model, test_loader, test_ds, views_dir / "test_1280_orig.json", device=device, hflip=False, use_amp=use_amp)
            _ = export_coco_view(model, test_loader, test_ds, views_dir / "test_1280_hflip.json", device=device, hflip=True, use_amp=use_amp)
        finally:
            model.transform.min_size = orig_min_size
            model.transform.max_size = orig_max_size

    val_metrics = evaluate_coco_metrics(val_coco, val_orig, score_thresh_pr=0.25, iou_thresh_pr=0.50)
    test_metrics = evaluate_coco_metrics(test_coco, test_orig, score_thresh_pr=0.25, iou_thresh_pr=0.50)
    model_stats = _benchmark_frcnn(model, img_size=img_size, device=device)

    summary = {
        "stage": "1_fasterrcnn_r50_fpn_v2",
        "best_pt": str(best_pt),
        "model_stats": model_stats,
        "val": val_metrics,
        "test": test_metrics,
        "history": history,
    }
    (output_dir / "stage1_frcnn_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if syncer is not None:
        final_rels = [
            "checkpoints/best.pt",
            "checkpoints/last.pt",
            "stage1_frcnn_summary.json",
            "coco_preds/val_preds_best.json",
        ] + [f"views/{vp.name}" for vp in sorted(views_dir.glob("*.json"))]
        syncer.enqueue(output_dir, final_rels)
        syncer.close(timeout=300.0)
    print(
        f"[FRCNN Done] Val mAP@0.5={val_metrics['mAP_50']} | Test mAP@0.5={test_metrics['mAP_50']}",
        flush=True,
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Stage-1 Faster R-CNN R50-FPN v2 and export views.")
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--img-size", type=int, default=1024)
    parser.add_argument("--lr-backbone", type=float, default=7.5e-5)
    parser.add_argument("--lr-head", type=float, default=2.0e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default="auto")
    parser.add_argument("--drive-dir", type=str, default=None)
    parser.add_argument("--export-1280", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_fasterrcnn_stage1(
        data_root=Path(args.data_root),
        output_dir=Path(args.output_dir),
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        img_size=args.img_size,
        lr_backbone=args.lr_backbone,
        lr_head=args.lr_head,
        seed=args.seed,
        resume=args.resume,
        drive_dir=Path(args.drive_dir) if args.drive_dir else None,
        export_1280=args.export_1280,
    )


if __name__ == "__main__":
    main()
