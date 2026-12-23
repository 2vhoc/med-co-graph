"""Render all publication figures solely from saved JSON outputs (no model execution needed)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

from viz.compare_models import generate_model_comparison_artifacts
from viz.paper_plots import (
    plot_bank_latent_space,
    plot_confusion_and_perclass,
    plot_pr_and_froc,
    plot_qualitative_comparison,
    plot_training_dynamics,
)


def render_all(
    output_root: str | Path,
    images_dir: str | Path,
    val_coco_json: str | Path,
    extra_summaries: List[str] | None = None,
) -> dict:
    out = Path(output_root)
    fig_dir = out / "paper_figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated = {}

    # Collect available summaries in logical paper order
    candidate_summaries = [
        out / "stage1_baseline" / "eval_summary.json",
        out / "stage1_bank" / "eval_summary.json",
        out / "stage2_grpo" / "eval_summary.json",
    ]
    if extra_summaries:
        candidate_summaries.extend(Path(p) for p in extra_summaries)
    # Also auto-discover external model summaries placed under outputs/external/<model>/eval_summary.json
    ext_dir = out / "external"
    if ext_dir.exists():
        candidate_summaries.extend(sorted(ext_dir.glob("*/eval_summary.json")))

    valid_summaries = [p for p in candidate_summaries if p.exists()]

    # Fig 1: Training dynamics
    hist_all = out / "stage2_grpo" / "history_all.json"
    hist_s1 = out / "stage1_bank" / "history_stage1.json"
    base_hist = out / "stage1_baseline" / "history_stage1.json"
    hist_to_plot = hist_all if hist_all.exists() else hist_s1
    if hist_to_plot.exists():
        generated["fig1_training_dynamics"] = plot_training_dynamics(
            history_json=hist_to_plot,
            out_dir=fig_dir,
            baseline_history_json=base_hist if base_hist.exists() else None,
        )

    # Fig 2, 3, 6: Summaries-based plots & tables
    if valid_summaries:
        generated["fig2_confusion_and_perclass"] = plot_confusion_and_perclass(valid_summaries, fig_dir)
        generated["fig3_pr_and_froc"] = plot_pr_and_froc(valid_summaries, fig_dir)
        comp = generate_model_comparison_artifacts(valid_summaries, fig_dir)
        generated["fig6_model_comparison"] = comp["figure"]
        generated["comparison_csv"] = comp["csv"]
        generated["comparison_tex"] = comp["latex"]

    # Fig 4: Latent space before/after Bank
    diag_s2 = out / "stage2_grpo" / "roi_diagnostics.json"
    diag_s1 = out / "stage1_bank" / "roi_diagnostics.json"
    diag_to_plot = diag_s2 if diag_s2.exists() else diag_s1
    if diag_to_plot.exists():
        generated["fig4_bank_latent_space"] = plot_bank_latent_space(diag_to_plot, fig_dir)

    # Fig 5: Qualitative X-ray comparison
    pred_pairs: List[Tuple[str, Path]] = []
    for label, p in [
        ("Baseline ResNet50-FPN v2", out / "stage1_baseline" / "predictions_coco.json"),
        ("Ours (Stage 1: +Bank)", out / "stage1_bank" / "predictions_coco.json"),
        ("Ours (Stage 2: +GRPO)", out / "stage2_grpo" / "predictions_coco.json"),
    ]:
        if p.exists():
            pred_pairs.append((label, p))
    if pred_pairs and Path(val_coco_json).exists():
        generated["fig5_qualitative_xray"] = plot_qualitative_comparison(
            images_dir=images_dir,
            gt_coco_json=val_coco_json,
            model_preds=pred_pairs,
            out_dir=fig_dir,
            num_images=3,
        )

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Render all paper figures from saved JSON files")
    parser.add_argument("--output-root", type=str, default="outputs")
    parser.add_argument("--images-dir", type=str, default="sample_data/train_data/train")
    parser.add_argument("--val-json", type=str, default="sample_data/annotations/val_coco.json")
    parser.add_argument("--extra-summaries", nargs="*", default=[])
    args = parser.parse_args()

    res = render_all(
        output_root=args.output_root,
        images_dir=args.images_dir,
        val_coco_json=args.val_json,
        extra_summaries=args.extra_summaries,
    )
    print("Generated paper artifacts:")
    for k, v in res.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
