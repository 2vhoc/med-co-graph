"""Two-stage YOLO26m training orchestrator:
  Stage 1: Fine-tune standalone YOLO26m baseline on target dataset (no GraphBank)
  Stage 2: Load Stage-1 best.pt, K-Means warm-start GraphBank, and fine-tune multi-label classifier
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from engine.async_drive_sync import AsyncDriveSync
from engine.train_yolo26_baseline import run_stage1_baseline
from engine.train_yolo26_graph import train_yolo26_graph


def _format_delta(a: Optional[float], b: Optional[float], suffix: str = "") -> str:
    if a is None or b is None:
        return "N/A"
    diff = float(b) - float(a)
    sign = "+" if diff >= 0 else ""
    return f"{sign}{diff:.2f}{suffix}"


def _build_split_table(split_name: str, s1: Dict[str, Any], s2: Dict[str, Any]) -> Dict[str, Any]:
    summary_keys = [
        ("mAP_50", "mAP@0.5", ""),
        ("mAP_50_95", "mAP@0.5:0.95", ""),
        ("precision_pct", "Precision (%)", "%"),
        ("recall_pct", "Recall (%)", "%"),
        ("f1_pct", "F1 (%)", "%"),
    ]
    summary = {}
    for key, _, _ in summary_keys:
        v1 = float(s1.get(key, 0.0))
        v2 = float(s2.get(key, 0.0))
        summary[key] = {"stage1": v1, "stage2": v2, "delta": round(v2 - v1, 2)}

    ap50_1 = s1.get("AP50_per_class", {}) or {}
    ap50_2 = s2.get("AP50_per_class", {}) or {}
    ap95_1 = s1.get("AP50_95_per_class", {}) or {}
    ap95_2 = s2.get("AP50_95_per_class", {}) or {}
    classes = sorted(set(ap50_1.keys()) | set(ap50_2.keys()))

    per_class = {}
    for cls_name in classes:
        c1_50 = float(ap50_1.get(cls_name, 0.0))
        c2_50 = float(ap50_2.get(cls_name, 0.0))
        c1_95 = float(ap95_1.get(cls_name, 0.0))
        c2_95 = float(ap95_2.get(cls_name, 0.0))
        per_class[cls_name] = {
            "ap50_stage1": c1_50,
            "ap50_stage2": c2_50,
            "ap50_delta": round(c2_50 - c1_50, 2),
            "ap50_95_stage1": c1_95,
            "ap50_95_stage2": c2_95,
            "ap50_95_delta": round(c2_95 - c1_95, 2),
        }

    lines: List[str] = [f"### {split_name} Metrics", "", "| Metric | Stage 1 (YOLO26m) | Stage 2 (+GraphBank) | Delta |", "|---|---:|---:|---:|"]
    for key, label, suf in summary_keys:
        v1, v2 = summary[key]["stage1"], summary[key]["stage2"]
        lines.append(f"| {label} | {v1:.2f}{suf} | {v2:.2f}{suf} | {_format_delta(v1, v2, suf)} |")

    lines.extend(["", f"### {split_name} Per-Disease AP", "", "| Disease | AP@0.5 (S1) | AP@0.5 (S2) | Δ AP@0.5 | AP@0.5:0.95 (S1) | AP@0.5:0.95 (S2) | Δ AP@0.5:0.95 |", "|---|---:|---:|---:|---:|---:|---:|"])
    for cls_name in classes:
        row = per_class[cls_name]
        lines.append(
            f"| {cls_name} | {row['ap50_stage1']:.2f} | {row['ap50_stage2']:.2f} | {_format_delta(row['ap50_stage1'], row['ap50_stage2'])} | "
            f"{row['ap50_95_stage1']:.2f} | {row['ap50_95_stage2']:.2f} | {_format_delta(row['ap50_95_stage1'], row['ap50_95_stage2'])} |"
        )
    lines.append("")
    return {"summary": summary, "per_class": per_class, "markdown": "\n".join(lines)}


def build_comparison_report(
    stage1_summary: Dict[str, Any],
    stage2_summary: Dict[str, Any],
    output_dir: Path,
) -> Dict[str, Any]:
    """Build side-by-side Stage 1 vs Stage 2 JSON and Markdown reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    m1 = stage1_summary.get("model_stats", {}) or {}
    m2 = stage2_summary.get("model_stats", {}) or {}

    md_parts: List[str] = [
        "# Two-Stage Report: YOLO26m Baseline (Stage 1) vs. YOLO26m + GraphBank (Stage 2)",
        "",
        "### Model Efficiency & Complexity",
        "",
        "| Metric | Stage 1 (YOLO26m) | Stage 2 (+GraphBank) | Delta |",
        "|---|---:|---:|---:|",
        f"| Params (M) | {m1.get('params_M', 'N/A')} | {m2.get('params_M', 'N/A')} | {_format_delta(m1.get('params_M'), m2.get('params_M'))} |",
        f"| Trainable Params (M) | {m1.get('trainable_params_M', 'N/A')} | {m2.get('trainable_params_M', 'N/A')} | - |",
        f"| GFLOPs | {m1.get('gflops', 'N/A')} | {m2.get('gflops', 'N/A')} | {_format_delta(m1.get('gflops'), m2.get('gflops'))} |",
        f"| FPS | {m1.get('fps', 'N/A')} | {m2.get('fps', 'N/A')} | {_format_delta(m1.get('fps'), m2.get('fps'))} |",
        "",
    ]

    val_cmp = _build_split_table("Validation", stage1_summary.get("val", {}), stage2_summary.get("val", {}))
    md_parts.append(val_cmp["markdown"])

    test_cmp = None
    if stage1_summary.get("test") and stage2_summary.get("test"):
        test_cmp = _build_split_table("Held-Out Test", stage1_summary["test"], stage2_summary["test"])
        md_parts.append(test_cmp["markdown"])

    graph_info = stage2_summary.get("graph_summary", {})
    if graph_info:
        md_parts.extend(
            [
                "### Discovered GraphBank Structure",
                f"- Total nodes: {graph_info.get('num_nodes')} (diseases: {graph_info.get('num_diseases')}, composites: {len(graph_info.get('composite_pairs', []))})",
            ]
        )
        for item in graph_info.get("composite_pairs", []):
            pair = item["pair"]
            md_parts.append(f"  - `{pair[0]} + {pair[1]}` (spatial overlap count = {item['count']})")

    report = {
        "model_stats": {"stage1": m1, "stage2": m2},
        "val": {"summary": val_cmp["summary"], "per_class": val_cmp["per_class"]},
        "test": {"summary": test_cmp["summary"], "per_class": test_cmp["per_class"]} if test_cmp else None,
        "graph_summary": graph_info,
    }
    md_text = "\n".join(md_parts)

    json_path = output_dir / "comparison_report.json"
    md_path = output_dir / "comparison_report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    return {"report": report, "json_path": json_path, "md_path": md_path, "markdown": md_text}


def run_two_stage(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_root = Path(args.data_root or cfg["data"]["root_dir"])
    output_dir = Path(args.output_dir)
    drive_dir = Path(args.drive_dir) if args.drive_dir else None

    stage1_out = output_dir / "stage1_baseline"
    stage2_out = output_dir / "stage2_graphbank"
    stage1_drive = (drive_dir / "stage1_baseline") if drive_dir else None
    stage2_drive = (drive_dir / "stage2_graphbank") if drive_dir else None

    if args.skip_stage1:
        if not args.stage1_best_pt:
            raise ValueError("--stage1-best-pt is required when --skip-stage1 is set")
        s1_summary_path = stage1_out / "stage1_summary.json"
        stage1_summary = (
            json.loads(s1_summary_path.read_text(encoding="utf-8"))
            if s1_summary_path.exists()
            else {"stage": 1, "best_pt": args.stage1_best_pt, "val": {}, "test": None, "model_stats": {}}
        )
        stage1_best_pt = args.stage1_best_pt
    else:
        print("=== STAGE 1: Fine-tuning Standalone YOLO26m Baseline ===", flush=True)
        stage1_summary = run_stage1_baseline(
            data_root=data_root,
            output_dir=stage1_out,
            drive_dir=stage1_drive,
            weights=args.base_weights,
            img_size=args.img_size,
            epochs=args.stage1_epochs,
            patience=args.patience,
            batch_size=args.stage1_batch,
            nbs=args.nbs,
            conf_eval=float(cfg["eval"].get("score_thresh", 0.01)),
            score_thresh_pr=float(cfg["eval"].get("score_thresh_pr", 0.25)),
            resume=args.resume,
            force_retrain=args.force_retrain_stage1,
        )
        stage1_best_pt = stage1_summary["best_pt"]

    print(f"=== STAGE 2: Fine-tuning GraphBank on Stage-1 Weights ({stage1_best_pt}) ===", flush=True)
    cfg["data"]["root_dir"] = str(data_root)
    cfg["model"]["weights_path"] = str(stage1_best_pt)
    cfg["model"]["img_size"] = int(args.img_size)
    cfg["train"]["epochs"] = int(args.stage2_epochs)
    cfg["train"]["patience"] = int(args.patience)
    cfg["train"]["batch_size"] = int(args.stage2_batch)

    stage2_summary = train_yolo26_graph(
        cfg=cfg,
        output_dir=stage2_out,
        drive_dir=stage2_drive,
        resume=args.resume,
        smoke_test=False,
        use_dummy_backbone=False,
    )

    built = build_comparison_report(stage1_summary, stage2_summary, output_dir)
    if drive_dir is not None:
        sync = AsyncDriveSync(drive_dir=drive_dir, enabled=True)
        try:
            sync.sync_file(built["json_path"], "comparison_report.json")
            sync.sync_file(built["md_path"], "comparison_report.md")
        finally:
            sync.close()

    print("\n" + built["markdown"], flush=True)
    return built["report"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 2-Stage YOLO26m Baseline -> YOLO26m + GraphBank")
    parser.add_argument("--config", type=str, default="configs/yolo26_graph.yaml")
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--drive-dir", type=str, default=None)
    parser.add_argument("--base-weights", type=str, default="yolo26m.pt")
    parser.add_argument("--img-size", type=int, default=1024)
    parser.add_argument("--stage1-epochs", type=int, default=30)
    parser.add_argument("--stage2-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--stage1-batch", type=int, default=8)
    parser.add_argument("--stage2-batch", type=int, default=8)
    parser.add_argument("--nbs", type=int, default=32)
    parser.add_argument("--resume", type=str, default="auto")
    parser.add_argument("--force-retrain-stage1", action="store_true")
    parser.add_argument("--skip-stage1", action="store_true")
    parser.add_argument("--stage1-best-pt", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    run_two_stage(parse_args())
