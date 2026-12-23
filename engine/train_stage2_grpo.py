"""Stage 2 Trainer: GRPO Post-Training on RoI Classification for X-ray Detection."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from tqdm.auto import tqdm

from data.dataset import build_dataloaders
from engine.evaluate import evaluate_model
from engine.train_stage1 import load_config, set_seed
from models.detector import build_detector
from models.grpo import GRPOClassifierTrainer


def compute_inverse_freq_weights(train_coco_json: Path, num_classes: int, label_map: Dict[int, int]) -> torch.Tensor:
    coco = json.loads(train_coco_json.read_text(encoding="utf-8"))
    counts = Counter()
    for ann in coco.get("annotations", []):
        lbl = label_map.get(ann["category_id"])
        if lbl is not None:
            counts[lbl] += 1
    weights = torch.ones(num_classes, dtype=torch.float32)
    fg_counts = [counts.get(c, 1) for c in range(1, num_classes)]
    mean_fg = float(np.mean(fg_counts)) if fg_counts else 1.0
    for c in range(1, num_classes):
        raw_w = (mean_fg / max(1, counts.get(c, 1))) ** 0.5
        weights[c] = float(np.clip(raw_w, 0.7, 2.5))
    return weights


def train_stage2_grpo(
    cfg: dict,
    stage1_ckpt_path: Optional[str | Path] = None,
    output_dir_override: Optional[str | Path] = None,
    epochs_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
    lr_override: Optional[float] = None,
    device_str: Optional[str] = None,
    max_steps_per_epoch: Optional[int] = None,
) -> Dict[str, object]:
    set_seed(int(cfg["project"].get("seed", 42)))

    dcfg = cfg["data"]
    gcfg = cfg["stage2_grpo"]
    root_dir = Path(dcfg["root_dir"])
    train_img_dir = root_dir / dcfg["train_images_dir"]
    train_json = root_dir / dcfg["train_coco_json"]
    val_json = root_dir / dcfg["val_coco_json"]

    base_out = Path(output_dir_override or cfg["project"].get("output_dir", "outputs"))
    stage1_dir = base_out / "stage1_bank"
    ckpt_path = Path(stage1_ckpt_path) if stage1_ckpt_path else (stage1_dir / "best_stage1.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Stage 1 checkpoint not found at {ckpt_path}")

    exp_dir = base_out / "stage2_grpo"
    exp_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    batch_size = int(batch_size_override or gcfg.get("batch_size", 4))
    epochs = int(epochs_override or gcfg.get("epochs", 6))
    if lr_override is not None:
        gcfg["lr"] = float(lr_override)

    train_ds, val_ds, train_loader, val_loader = build_dataloaders(
        train_images_dir=train_img_dir,
        train_coco_json=train_json,
        val_images_dir=train_img_dir,
        val_coco_json=val_json,
        batch_size=batch_size,
        num_workers=int(dcfg.get("num_workers", 2)),
        pin_memory=(device.type == "cuda"),
    )

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mode = ckpt.get("mode", "bank")
    # Build detector without re-downloading weights because we immediately load Stage 1 state_dict
    cfg_load = {**cfg, "model": {**cfg["model"], "pretrained_backbone": False}}
    model = build_detector(cfg_load, num_classes=train_ds.num_classes, mode_override=mode).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    cls_weights = compute_inverse_freq_weights(train_json, train_ds.num_classes, train_ds.cat_id_to_label)
    trainer = GRPOClassifierTrainer(
        policy_model=model,
        cfg=cfg,
        class_weights=cls_weights,
        device=device,
    )

    class_names = [train_ds.label_to_name[i] for i in range(train_ds.num_classes)]
    history_stage2: List[dict] = []
    best_score = -1e9
    best_ckpt = exp_dir / "best_stage2_grpo.pt"
    last_ckpt = exp_dir / "last_stage2_grpo.pt"

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        epoch_stats: Dict[str, float] = defaultdict(float)
        steps = 0
        pbar = tqdm(
            train_loader,
            desc=f"[Stage 2 | GRPO] Epoch {epoch}/{epochs}",
            leave=True,
            dynamic_ncols=True,
        )
        for step_idx, (images, targets) in enumerate(pbar):
            if max_steps_per_epoch is not None and step_idx >= max_steps_per_epoch:
                break
            images_dev = [img.to(device) for img in images]
            targets_dev = [{k: v.to(device) for k, v in t.items()} for t in targets]
            metrics = trainer.step_batch(images_dev, targets_dev)
            for k, v in metrics.items():
                epoch_stats[k] += v
            steps += 1
            pbar.set_postfix(
                rew=f"{epoch_stats['mean_reward'] / steps:.3f}",
                pol=f"{epoch_stats['policy_loss'] / steps:.3f}",
                kl=f"{epoch_stats['kl_div'] / steps:.4f}",
                α=f"{epoch_stats.get('alpha_mean', 0.0) / steps:.2f}",
            )

        elapsed = time.time() - t0
        avg_metrics = {k: round(v / max(1, steps), 5) for k, v in epoch_stats.items()}
        eval_summary = evaluate_model(
            model=trainer.policy,
            data_loader=val_loader,
            gt_coco_json=val_json,
            label_to_cat_id=val_ds.label_to_cat_id,
            class_names=class_names,
            output_dir=exp_dir,
            model_name="Ours (Stage 2: +Bank+GRPO)",
            device=device,
            score_threshold=float(cfg["eval"].get("score_threshold", 0.05)),
            iou_eval_threshold=float(cfg["eval"].get("iou_eval_threshold", 0.5)),
            export_diagnostics=(epoch == epochs),
        )

        coco_m = eval_summary["coco_metrics"]
        clin_m = eval_summary["clinical_metrics"]
        row = {
            "stage": "stage2_grpo",
            "mode": mode,
            "epoch": epoch,
            **avg_metrics,
            "val_mAP_50": coco_m["mAP_50"],
            "val_mAP_50_95": coco_m["mAP_50_95"],
            "val_macro_f1": clin_m["macro_f1"],
            "val_miscls_rate": clin_m["localized_misclassification_rate"],
            "val_bg_fp_per_img": clin_m["bg_fp_per_image"],
        }
        history_stage2.append(row)
        (exp_dir / "history_stage2.json").write_text(json.dumps(history_stage2, indent=2), encoding="utf-8")

        ckpt_payload = {
            "model_state_dict": trainer.policy.state_dict(),
            "mode": mode,
            "num_classes": train_ds.num_classes,
            "class_names": class_names,
            "epoch": epoch,
            "val_mAP_50": coco_m["mAP_50"],
            "val_macro_f1": clin_m["macro_f1"],
            "config": cfg,
        }
        torch.save(ckpt_payload, last_ckpt)
        # Prioritize combined mAP@0.5 and F1 while guarding against mAP drop
        selection_score = coco_m["mAP_50"] + 0.25 * clin_m["macro_f1"]
        if selection_score >= best_score:
            best_score = selection_score
            torch.save(ckpt_payload, best_ckpt)

        print(
            f"[Stage 2 | GRPO] Ep {epoch}/{epochs} ({elapsed:.1f}s) | "
            f"reward={avg_metrics.get('mean_reward', 0.0):.3f} | "
            f"pol_loss={avg_metrics.get('policy_loss', 0.0):.4f} | "
            f"kl={avg_metrics.get('kl_div', 0.0):.4f} | "
            f"mAP@0.5={coco_m['mAP_50']:.4f} | F1={clin_m['macro_f1']:.4f} | "
            f"MisCls={clin_m['localized_misclassification_rate']:.4f} | BG_FP/img={clin_m['bg_fp_per_image']:.2f}",
            flush=True,
        )

    # Export combined Stage 1 + Stage 2 history if Stage 1 history exists
    s1_hist_path = stage1_dir / "history_stage1.json"
    combined_history = []
    if s1_hist_path.exists():
        combined_history.extend(json.loads(s1_hist_path.read_text(encoding="utf-8")))
    combined_history.extend(history_stage2)
    (exp_dir / "history_all.json").write_text(json.dumps(combined_history, indent=2), encoding="utf-8")

    best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
    trainer.policy.load_state_dict(best_state["model_state_dict"])
    final_summary = evaluate_model(
        model=trainer.policy,
        data_loader=val_loader,
        gt_coco_json=val_json,
        label_to_cat_id=val_ds.label_to_cat_id,
        class_names=class_names,
        output_dir=exp_dir,
        model_name="Ours (Stage 2: +Bank+GRPO)",
        device=device,
        score_threshold=float(cfg["eval"].get("score_threshold", 0.05)),
        iou_eval_threshold=float(cfg["eval"].get("iou_eval_threshold", 0.5)),
        export_diagnostics=True,
    )
    return {
        "exp_dir": exp_dir,
        "best_ckpt": best_ckpt,
        "last_ckpt": last_ckpt,
        "history": history_stage2,
        "combined_history": combined_history,
        "eval_summary": final_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 GRPO Fine-tuning")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_stage2_grpo(
        cfg=cfg,
        stage1_ckpt_path=args.checkpoint,
        output_dir_override=args.output_dir,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        lr_override=args.lr,
        device_str=args.device,
        max_steps_per_epoch=args.max_steps,
    )


if __name__ == "__main__":
    main()
