"""Stage 1 Trainer: Baseline Faster R-CNN ResNet50-FPN v2 or +Multi-Prototype Network Bank."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import yaml
from tqdm.auto import tqdm

from data.dataset import build_dataloaders
from engine.evaluate import evaluate_model
from models.detector import build_detector


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str | Path) -> dict:
    return yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))


def train_stage1(
    cfg: dict,
    mode_override: Optional[str] = None,
    output_dir_override: Optional[str | Path] = None,
    epochs_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
    lr_override: Optional[float] = None,
    no_pretrained: bool = False,
    device_str: Optional[str] = None,
    max_steps_per_epoch: Optional[int] = None,
) -> Dict[str, object]:
    set_seed(int(cfg["project"].get("seed", 42)))

    if no_pretrained:
        cfg["model"]["pretrained_backbone"] = False

    mode = mode_override or cfg["stage1"].get("mode", "bank")
    dcfg = cfg["data"]
    scfg = cfg["stage1"]
    mcfg = cfg["model"]

    root_dir = Path(dcfg["root_dir"])
    train_img_dir = root_dir / dcfg["train_images_dir"]
    train_json = root_dir / dcfg["train_coco_json"]
    val_json = root_dir / dcfg["val_coco_json"]

    base_out = Path(output_dir_override or cfg["project"].get("output_dir", "outputs"))
    exp_dir = base_out / f"stage1_{mode}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    batch_size = int(batch_size_override or scfg.get("batch_size", 4))
    epochs = int(epochs_override or scfg.get("epochs", 12))
    lr = float(lr_override or scfg.get("lr", 1e-4))
    grad_accum = max(1, int(scfg.get("grad_accum_steps", 1)))
    use_amp = bool(scfg.get("amp", True)) and device.type == "cuda"

    train_ds, val_ds, train_loader, val_loader = build_dataloaders(
        train_images_dir=train_img_dir,
        train_coco_json=train_json,
        val_images_dir=train_img_dir,
        val_coco_json=val_json,
        batch_size=batch_size,
        num_workers=int(dcfg.get("num_workers", 2)),
        pin_memory=(device.type == "cuda"),
    )

    model = build_detector(cfg, num_classes=train_ds.num_classes, mode_override=mode).to(device)
    if bool(mcfg.get("freeze_regression_in_stage1", False)):
        model.set_regression_trainable(False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        weight_decay=float(scfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    class_names = [train_ds.label_to_name[i] for i in range(train_ds.num_classes)]
    warmup_epochs = max(0, int(scfg.get("warmup_epochs", 1)))
    base_con_w = float(scfg.get("contrastive_weight", 0.5))
    fg_iou_thr = float(scfg.get("fg_iou_threshold", 0.65))
    bg_iou_thr = float(scfg.get("bg_iou_threshold", 0.30))
    con_temp = float(scfg.get("contrastive_temp", 0.1))

    (exp_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "stage": "stage1",
                "mode": mode,
                "device": str(device),
                "total_params": sum(p.numel() for p in model.parameters()),
                "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "train_images": len(train_ds),
                "val_images": len(val_ds),
                "class_names": class_names,
                "config": cfg,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    history: List[dict] = []
    best_map50 = -1.0
    best_ckpt = exp_dir / "best_stage1.pt"
    last_ckpt = exp_dir / "last_stage1.pt"

    model_label = "Baseline ResNet50-FPN v2" if mode == "baseline" else "Ours (Stage 1: +Bank)"

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        con_scale = 1.0 if warmup_epochs == 0 else min(1.0, epoch / warmup_epochs)
        epoch_stats: Dict[str, float] = defaultdict(float)
        steps = 0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(
            train_loader,
            desc=f"[Stage 1 | {mode}] Epoch {epoch}/{epochs}",
            leave=True,
            dynamic_ncols=True,
        )
        for step_idx, (images, targets) in enumerate(pbar):
            if max_steps_per_epoch is not None and step_idx >= max_steps_per_epoch:
                break
            images_dev = [img.to(device) for img in images]
            targets_dev = [{k: v.to(device) for k, v in t.items()} for t in targets]

            with torch.amp.autocast("cuda", enabled=use_amp):
                loss_dict = model(
                    images_dev,
                    targets_dev,
                    contrastive_weight=base_con_w * con_scale,
                    fg_iou_threshold=fg_iou_thr,
                    bg_iou_threshold=bg_iou_thr,
                    contrastive_temp=con_temp,
                )
                alpha_val = float(loss_dict.pop("_alpha_mean", torch.tensor(0.0)).item())
                total_loss = sum(loss_dict.values()) / grad_accum

            scaler.scale(total_loss).backward()
            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=10.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            epoch_stats["loss_total"] += float(sum(v.item() for v in loss_dict.values()))
            for k, v in loss_dict.items():
                epoch_stats[k] += float(v.item())
            epoch_stats["alpha_mean"] += alpha_val
            steps += 1

            postfix = {
                "tot": f"{epoch_stats['loss_total'] / steps:.3f}",
                "cls": f"{epoch_stats.get('loss_classifier', 0.0) / steps:.3f}",
                "box": f"{epoch_stats.get('loss_box_reg', 0.0) / steps:.3f}",
            }
            if mode == "bank":
                postfix["con"] = f"{epoch_stats.get('loss_contrastive', 0.0) / steps:.3f}"
                postfix["α"] = f"{epoch_stats['alpha_mean'] / steps:.2f}"
            pbar.set_postfix(postfix)

        scheduler.step()
        avg_metrics = {k: round(v / max(1, steps), 5) for k, v in epoch_stats.items()}
        elapsed = time.time() - t0

        eval_summary = evaluate_model(
            model=model,
            data_loader=val_loader,
            gt_coco_json=val_json,
            label_to_cat_id=val_ds.label_to_cat_id,
            class_names=class_names,
            output_dir=exp_dir,
            model_name=model_label,
            device=device,
            score_threshold=float(cfg["eval"].get("score_threshold", 0.05)),
            iou_eval_threshold=float(cfg["eval"].get("iou_eval_threshold", 0.5)),
            export_diagnostics=(epoch == epochs),
        )

        coco_m = eval_summary["coco_metrics"]
        clin_m = eval_summary["clinical_metrics"]
        row = {
            "stage": "stage1",
            "mode": mode,
            "epoch": epoch,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
            **avg_metrics,
            "val_mAP_50": coco_m["mAP_50"],
            "val_mAP_50_95": coco_m["mAP_50_95"],
            "val_macro_f1": clin_m["macro_f1"],
            "val_miscls_rate": clin_m["localized_misclassification_rate"],
            "val_bg_fp_per_img": clin_m["bg_fp_per_image"],
        }
        history.append(row)
        (exp_dir / "history_stage1.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        ckpt_payload = {
            "model_state_dict": model.state_dict(),
            "mode": mode,
            "num_classes": train_ds.num_classes,
            "class_names": class_names,
            "epoch": epoch,
            "val_mAP_50": coco_m["mAP_50"],
            "config": cfg,
        }
        torch.save(ckpt_payload, last_ckpt)
        if coco_m["mAP_50"] >= best_map50:
            best_map50 = coco_m["mAP_50"]
            torch.save(ckpt_payload, best_ckpt)

        extra_bank = (
            f" | con={avg_metrics.get('loss_contrastive', 0.0):.3f}"
            f" | α={avg_metrics.get('alpha_mean', 0.0):.2f}"
            if mode == "bank"
            else ""
        )
        print(
            f"[Stage 1 | {mode}] Ep {epoch}/{epochs} ({elapsed:.1f}s) | "
            f"tot={avg_metrics.get('loss_total', 0.0):.4f} | "
            f"cls={avg_metrics.get('loss_classifier', 0.0):.4f}{extra_bank} | "
            f"mAP@0.5={coco_m['mAP_50']:.4f} | F1={clin_m['macro_f1']:.4f} | "
            f"MisCls={clin_m['localized_misclassification_rate']:.4f} | BG_FP/img={clin_m['bg_fp_per_image']:.2f}",
            flush=True,
        )

    # Final diagnostic export using best checkpoint
    best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model_state_dict"])
    final_summary = evaluate_model(
        model=model,
        data_loader=val_loader,
        gt_coco_json=val_json,
        label_to_cat_id=val_ds.label_to_cat_id,
        class_names=class_names,
        output_dir=exp_dir,
        model_name=model_label,
        device=device,
        score_threshold=float(cfg["eval"].get("score_threshold", 0.05)),
        iou_eval_threshold=float(cfg["eval"].get("iou_eval_threshold", 0.5)),
        export_diagnostics=True,
    )
    return {
        "exp_dir": exp_dir,
        "best_ckpt": best_ckpt,
        "last_ckpt": last_ckpt,
        "history": history,
        "eval_summary": final_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Training (Baseline or +Network Bank)")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--mode", type=str, choices=["baseline", "bank"], default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_stage1(
        cfg=cfg,
        mode_override=args.mode,
        output_dir_override=args.output_dir,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        lr_override=args.lr,
        no_pretrained=args.no_pretrained,
        device_str=args.device,
        max_steps_per_epoch=args.max_steps,
    )


if __name__ == "__main__":
    main()
