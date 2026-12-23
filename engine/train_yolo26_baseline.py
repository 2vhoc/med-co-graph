"""Stage-1 Baseline YOLO26m training and COCO evaluation (standalone, without GraphBank)."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from engine.async_drive_sync import AsyncDriveSync
from engine.coco_metrics import evaluate_coco_metrics, save_coco_predictions


def _evaluate_yolo_split(
    model: Any,
    coco_gt_path: Path,
    images_dir: Path,
    pred_out_path: Path,
    img_size: int = 1024,
    conf: float = 0.01,
    iou: float = 0.60,
    max_det: int = 300,
    score_thresh_pr: float = 0.25,
    batch: int = 8,
) -> Dict[str, Any]:
    gt_dict = json.loads(coco_gt_path.read_text(encoding="utf-8"))
    categories = sorted(gt_dict["categories"], key=lambda c: c["id"])
    cls_idx_to_cat_id = {idx: int(cat["id"]) for idx, cat in enumerate(categories)}

    img_records = gt_dict["images"]
    coco_preds: List[Dict[str, Any]] = []

    for start in range(0, len(img_records), batch):
        chunk = img_records[start : start + batch]
        paths = [str(images_dir / rec["file_name"]) for rec in chunk]
        results = model.predict(
            paths,
            imgsz=img_size,
            conf=conf,
            iou=iou,
            max_det=max_det,
            batch=batch,
            verbose=False,
        )
        for rec, res in zip(chunk, results):
            img_id = int(rec["id"])
            if res.boxes is None or len(res.boxes) == 0:
                continue
            xyxy = res.boxes.xyxy.detach().cpu().numpy()
            scores = res.boxes.conf.detach().cpu().numpy()
            clses = res.boxes.cls.detach().cpu().numpy()
            for box, sc, cl in zip(xyxy, scores, clses):
                c_int = int(cl)
                if c_int not in cls_idx_to_cat_id:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box]
                w = max(0.0, x2 - x1)
                h = max(0.0, y2 - y1)
                if w <= 1.0 or h <= 1.0:
                    continue
                coco_preds.append(
                    {
                        "image_id": img_id,
                        "category_id": cls_idx_to_cat_id[c_int],
                        "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                        "score": round(float(sc), 6),
                    }
                )

    save_coco_predictions(coco_preds, pred_out_path)
    return evaluate_coco_metrics(
        gt_json_path=coco_gt_path,
        pred_json_path=pred_out_path,
        score_thresh_pr=score_thresh_pr,
        iou_thresh_pr=0.50,
    )


@torch.no_grad()
def _benchmark_yolo(model: Any, img_size: int = 1024) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_params = sum(p.numel() for p in model.model.parameters())
    gflops: Optional[float] = None
    try:
        import thop  # type: ignore

        m = model.model.to(device).eval()
        dummy = torch.zeros(1, 3, img_size, img_size, device=device)
        macs, _ = thop.profile(m, inputs=(dummy,), verbose=False)
        gflops = float(macs * 2.0 / 1e9)
    except Exception:
        gflops = None

    m = model.model.to(device).eval()
    dummy = torch.rand(1, 3, img_size, img_size, device=device)
    for _ in range(3):
        _ = m(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(15):
        _ = m(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    fps = float(15.0 / max(1e-6, time.perf_counter() - t0))

    return {
        "params_M": round(total_params / 1e6, 3),
        "trainable_params_M": round(total_params / 1e6, 3),
        "gflops": round(gflops, 3) if gflops is not None else None,
        "fps": round(fps, 2),
    }


def _resolve_stage1_last_pt(resume: str, output_dir: Path, drive_dir: Optional[Path]) -> Optional[Path]:
    if not resume or resume.lower() == "none":
        return None
    if resume.lower() == "auto":
        local_last = output_dir / "yolo26m" / "weights" / "last.pt"
        if local_last.exists():
            return local_last
        if drive_dir is not None:
            drive_last = drive_dir / "weights" / "last.pt"
            if drive_last.exists():
                local_last.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(drive_last, local_last)
                return local_last
        return None
    p = Path(resume)
    return p if p.exists() else None


def _is_yolo_ckpt_finished(last_pt: Path) -> bool:
    try:
        ckpt = torch.load(last_pt, map_location="cpu", weights_only=False)
        return int(ckpt.get("epoch", 0)) == -1
    except Exception:
        return False


def run_stage1_baseline(
    data_root: Path,
    output_dir: Path,
    drive_dir: Optional[Path] = None,
    weights: str = "yolo26m.pt",
    img_size: int = 1024,
    epochs: int = 30,
    patience: int = 10,
    batch_size: int = 8,
    nbs: int = 32,
    conf_eval: float = 0.01,
    score_thresh_pr: float = 0.25,
    resume: str = "auto",
    force_retrain: bool = False,
    lr0: Optional[float] = None,
    cos_lr: bool = False,
    close_mosaic: int = 15,
) -> Dict[str, Any]:
    """Train Stage-1 YOLO26m baseline (no GraphBank), evaluate Val/Test, and sync to Drive."""
    from ultralytics import YOLO

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "stage1_summary.json"
    weights_dir = output_dir / "yolo26m" / "weights"
    best_pt = weights_dir / "best.pt"
    val_metrics_path = output_dir / "metrics" / "val_metrics_best.json"
    test_metrics_path = output_dir / "metrics" / "test_metrics_best.json"

    if (
        not force_retrain
        and resume.lower() == "auto"
        and summary_path.exists()
        and best_pt.exists()
        and val_metrics_path.exists()
        and test_metrics_path.exists()
    ):
        print(f"[Stage 1] Reusing completed baseline from {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    drive_sync = AsyncDriveSync(drive_dir=drive_dir, enabled=drive_dir is not None)
    try:
        data_yaml = data_root / "yolo_data" / "data.yaml"
        resume_last = None if force_retrain else _resolve_stage1_last_pt(resume, output_dir, drive_dir)
        need_train = True

        if resume_last is not None and _is_yolo_ckpt_finished(resume_last):
            print(f"[Stage 1] Found completed training checkpoint {resume_last}; skipping train.", flush=True)
            need_train = False

        if need_train:
            if resume_last is not None:
                print(f"[Stage 1] Resuming YOLO26m baseline from {resume_last}", flush=True)
                model = YOLO(str(resume_last))
            else:
                print(f"[Stage 1] Starting fresh YOLO26m baseline from {weights} (imgsz={img_size})", flush=True)
                model = YOLO(weights)

            def _on_fit_epoch_end(trainer: Any) -> None:
                epoch_idx = int(getattr(trainer, "epoch", 0)) + 1
                total_ep = int(getattr(trainer, "epochs", epochs))
                metrics = getattr(trainer, "metrics", {}) or {}
                map50 = metrics.get("metrics/mAP50(B)", 0.0)
                map5095 = metrics.get("metrics/mAP50-95(B)", 0.0)
                print(
                    f"[Stage 1 Epoch {epoch_idx}/{total_ep}] "
                    f"val_mAP@0.5={map50:.4f} | val_mAP@0.5:0.95={map5095:.4f}",
                    flush=True,
                )
                for src, rel in [
                    (weights_dir / "last.pt", "weights/last.pt"),
                    (weights_dir / "best.pt", "weights/best.pt"),
                    (output_dir / "yolo26m" / "results.csv", "results.csv"),
                ]:
                    if src.exists():
                        drive_sync.sync_file(src, rel)

            model.add_callback("on_fit_epoch_end", _on_fit_epoch_end)

            if resume_last is not None:
                model.train(resume=True)
            else:
                train_kwargs: Dict[str, Any] = dict(
                    data=str(data_yaml),
                    imgsz=img_size,
                    epochs=epochs,
                    patience=patience,
                    batch=batch_size,
                    nbs=nbs,
                    amp=True,
                    fliplr=0.5,
                    mosaic=0.5,
                    cos_lr=cos_lr,
                    close_mosaic=min(int(close_mosaic), max(1, epochs // 3)),
                    project=str(output_dir),
                    name="yolo26m",
                    exist_ok=True,
                    device=0 if torch.cuda.is_available() else "cpu",
                    workers=2,
                    verbose=True,
                )
                if lr0 is not None:
                    train_kwargs["lr0"] = float(lr0)
                    train_kwargs["optimizer"] = "SGD" if float(lr0) >= 1e-3 else "AdamW"
                model.train(**train_kwargs)

        if not best_pt.exists():
            best_pt = weights_dir / "last.pt"
        if not best_pt.exists():
            raise FileNotFoundError(f"Stage 1 failed to produce checkpoint in {weights_dir}")

        best_model = YOLO(str(best_pt))
        bench_stats = _benchmark_yolo(best_model, img_size=img_size)
        print(f"[Stage 1 Baseline] Model stats: {bench_stats}", flush=True)

        val_pred_path = output_dir / "coco_preds" / "val_preds_best.json"
        val_metrics = _evaluate_yolo_split(
            best_model,
            coco_gt_path=data_root / "annotations" / "val_coco.json",
            images_dir=data_root / "train_data" / "train",
            pred_out_path=val_pred_path,
            img_size=img_size,
            conf=conf_eval,
            score_thresh_pr=score_thresh_pr,
            batch=batch_size,
        )
        val_record = {"split": "val", "val": val_metrics, "model_stats": bench_stats}
        val_metrics_path.parent.mkdir(parents=True, exist_ok=True)
        val_metrics_path.write_text(json.dumps(val_record, indent=2), encoding="utf-8")

        test_coco_path = data_root / "annotations" / "test_coco.json"
        test_img_dir = data_root / "test_data" / "test"
        test_metrics: Optional[Dict[str, Any]] = None
        test_pred_path = output_dir / "coco_preds" / "test_preds_best.json"
        if test_coco_path.exists() and test_img_dir.exists():
            test_metrics = _evaluate_yolo_split(
                best_model,
                coco_gt_path=test_coco_path,
                images_dir=test_img_dir,
                pred_out_path=test_pred_path,
                img_size=img_size,
                conf=conf_eval,
                score_thresh_pr=score_thresh_pr,
                batch=batch_size,
            )
            test_record = {"split": "test", "val": test_metrics, "model_stats": bench_stats}
            test_metrics_path.write_text(json.dumps(test_record, indent=2), encoding="utf-8")

        print(
            f"[Stage 1 Val]  mAP@0.5={val_metrics['mAP_50']:.2f} | mAP@0.5:0.95={val_metrics['mAP_50_95']:.2f} | "
            f"P={val_metrics['precision_pct']:.1f}% R={val_metrics['recall_pct']:.1f}%",
            flush=True,
        )
        if test_metrics is not None:
            print(
                f"[Stage 1 Test] mAP@0.5={test_metrics['mAP_50']:.2f} | mAP@0.5:0.95={test_metrics['mAP_50_95']:.2f} | "
                f"P={test_metrics['precision_pct']:.1f}% R={test_metrics['recall_pct']:.1f}%",
                flush=True,
            )

        summary = {
            "stage": 1,
            "best_pt": str(best_pt.resolve()),
            "model_stats": bench_stats,
            "val": val_metrics,
            "test": test_metrics,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        for src, rel in [
            (best_pt, "weights/best.pt"),
            (weights_dir / "last.pt", "weights/last.pt"),
            (val_pred_path, "coco_preds/val_preds_best.json"),
            (test_pred_path, "coco_preds/test_preds_best.json"),
            (val_metrics_path, "metrics/val_metrics_best.json"),
            (test_metrics_path, "metrics/test_metrics_best.json"),
            (summary_path, "stage1_summary.json"),
            (output_dir / "yolo26m" / "results.csv", "results.csv"),
        ]:
            if src.exists():
                drive_sync.sync_file(src, rel)

        return summary
    finally:
        drive_sync.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage-1 Baseline YOLO26m")
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--drive-dir", type=str, default=None)
    parser.add_argument("--weights", type=str, default="yolo26m.pt")
    parser.add_argument("--img-size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--nbs", type=int, default=32)
    parser.add_argument("--conf-eval", type=float, default=0.01)
    parser.add_argument("--score-thresh-pr", type=float, default=0.25)
    parser.add_argument("--resume", type=str, default="auto")
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--lr0", type=float, default=None)
    parser.add_argument("--cos-lr", action="store_true")
    parser.add_argument("--close-mosaic", type=int, default=15)
    args = parser.parse_args()

    run_stage1_baseline(
        data_root=Path(args.data_root),
        output_dir=Path(args.output_dir),
        drive_dir=Path(args.drive_dir) if args.drive_dir else None,
        weights=args.weights,
        img_size=args.img_size,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        nbs=args.nbs,
        conf_eval=args.conf_eval,
        score_thresh_pr=args.score_thresh_pr,
        resume=args.resume,
        force_retrain=args.force_retrain,
        lr0=args.lr0,
        cos_lr=args.cos_lr,
        close_mosaic=args.close_mosaic,
    )


if __name__ == "__main__":
    main()
