"""Package Stage-1, WBF, and Stage-2 (bank vs no_bank) results into `/content/drive/MyDrive/final/`."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torchvision

from engine.coco_metrics import evaluate_coco_metrics
from engine.overlap_metrics import evaluate_overlap_metrics


DATASET_SPECS = [
    ("data1_chestx_det10", "chestx_det10_w2_final", "wbf_yolo26_frcnn_ms", 1024),
    ("data2_br35h_brain_tumor", "br35h_brain_tumor_w2_final", "wbf_yolo26_frcnn", 640),
    ("data3_bone_fracture", "bone_fracture_w2_final", "wbf_yolo26_frcnn", 640),
]


def _copy_if_exists(src: Optional[Path], dst: Path) -> bool:
    if src is None or not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)
    return True


def _first_existing(candidates: List[Path]) -> Optional[Path]:
    for p in candidates:
        if p.exists():
            return p
    return None


def _estimate_frcnn_gflops(num_fg_classes: int, img_size: int = 640) -> Optional[float]:
    """Estimate Faster R-CNN R50-FPN v2 GFLOPs for 1 image using torch.profiler."""
    try:
        from torch.profiler import ProfilerActivity, profile

        model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(
            weights=None,
            weights_backbone=None,
            num_classes=num_fg_classes + 1,
        )
        model.eval()
        x = [torch.rand(3, img_size, img_size)]
        with torch.no_grad(), profile(
            activities=[ProfilerActivity.CPU],
            with_flops=True,
            record_shapes=True,
        ) as prof:
            _ = model(x)
        total_flops = sum(getattr(ev, "flops", 0) or 0 for ev in prof.key_averages())
        if total_flops > 0:
            return round(float(total_flops) / 1e9, 3)
    except Exception:
        return None
    return None


def _combine_stage_stats(components: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    """Aggregate Params(M), GFLOPs, and effective serial FPS across sequential stages."""
    params_m = 0.0
    gflops_sum = 0.0
    has_gflops = True
    inv_fps_sum = 0.0
    has_fps = True

    for st in components:
        if not st:
            continue
        p = st.get("params_M")
        if p is not None:
            params_m += float(p)
        gf = st.get("gflops")
        if gf is None:
            gf = st.get("gflops_12crops")
        if gf is not None:
            gflops_sum += float(gf)
        else:
            has_gflops = False
        fps = st.get("fps")
        if fps is None:
            fps = st.get("fps_12crops")
        if fps is not None and float(fps) > 0:
            inv_fps_sum += 1.0 / float(fps)
        else:
            has_fps = False

    return {
        "name": label,
        "params_M": round(params_m, 3) if params_m > 0 else None,
        "gflops": round(gflops_sum, 3) if has_gflops else None,
        "fps": round(1.0 / inv_fps_sum, 2) if (has_fps and inv_fps_sum > 0) else None,
    }


def _load_json_safe(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _strip_history(summary: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(summary)
    out.pop("history", None)
    return out


def _package_single_stage2(
    src_expert_dir: Path,
    dst_dir: Path,
    prefix: str = "",
) -> Dict[str, Any]:
    """Copy best.pt, summary, COCO preds, and .npz for one Stage-2 expert."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    pt_name = f"{prefix}best.pt" if prefix else "best.pt"
    val_npz_name = f"{prefix}val_scored_best.npz" if prefix else "val_scored_best.npz"
    test_npz_name = f"{prefix}test_scored_best.npz" if prefix else "test_scored_best.npz"

    best_pt = _first_existing([src_expert_dir / "checkpoints" / "best.pt", src_expert_dir / "best.pt"])
    _copy_if_exists(best_pt, dst_dir / pt_name)

    val_npz = _first_existing([src_expert_dir / "scored_proposals" / "val_scored_best.npz"])
    test_npz = _first_existing([src_expert_dir / "scored_proposals" / "test_scored_best.npz"])
    _copy_if_exists(val_npz, dst_dir / val_npz_name)
    _copy_if_exists(test_npz, dst_dir / test_npz_name)

    summary_path = _first_existing([src_expert_dir / "stage2_crop_graph_summary.json"])
    if summary_path is not None:
        summary_dst = dst_dir / (f"{prefix}stage2_summary.json" if prefix else "stage2_summary.json")
        _copy_if_exists(summary_path, summary_dst)

    val_pred = _first_existing(
        [src_expert_dir / "coco_preds" / "val_preds_best.json", src_expert_dir / "val_preds_best.json"]
    )
    test_pred = _first_existing(
        [src_expert_dir / "coco_preds" / "test_preds_best.json", src_expert_dir / "test_preds_best.json"]
    )
    if not prefix:
        _copy_if_exists(val_pred, dst_dir / "val_preds_best.json")
        _copy_if_exists(test_pred, dst_dir / "test_preds_best.json")

    return _strip_history(_load_json_safe(summary_path))


def package_dataset(
    out_dataset_dir: Path,
    src_root: Path,
    wbf_folder_name: str,
    frcnn_img_size: int,
) -> Dict[str, Any]:
    if not src_root.exists():
        raise FileNotFoundError(f"Source Drive directory missing: {src_root}")

    if out_dataset_dir.exists():
        shutil.rmtree(out_dataset_dir)
    out_dataset_dir.mkdir(parents=True, exist_ok=True)

    # 0. dataset_meta
    meta_src = src_root / "dataset_meta"
    meta_dst = out_dataset_dir / "dataset_meta"
    if not _copy_if_exists(meta_src, meta_dst):
        raise FileNotFoundError(f"dataset_meta missing in {src_root}")

    val_gt = meta_dst / "val_coco.json"
    test_gt = meta_dst / "test_coco.json"
    val_gt_obj = json.loads(val_gt.read_text(encoding="utf-8"))
    num_fg_classes = len(val_gt_obj["categories"])

    # 1. Stage-1A YOLO26m
    s1_src = src_root / "stage1_yolo26m"
    d1 = out_dataset_dir / "1"
    d1.mkdir(parents=True, exist_ok=True)
    _copy_if_exists(_first_existing([s1_src / "weights" / "best.pt", s1_src / "best.pt"]), d1 / "best.pt")
    s1_sum_p = _first_existing([s1_src / "stage1_summary.json"])
    _copy_if_exists(s1_sum_p, d1 / "stage1_summary.json")
    s1_val_p = _first_existing(
        [
            s1_src / "coco_preds" / "val_preds_best.json",
            s1_src / "val_preds_best.json",
            meta_src / "yolo26m_val_preds.json",
        ]
    )
    s1_test_p = _first_existing(
        [
            s1_src / "coco_preds" / "test_preds_best.json",
            s1_src / "test_preds_best.json",
            meta_src / "yolo26m_test_preds.json",
        ]
    )
    _copy_if_exists(s1_val_p, d1 / "val_preds_best.json")
    _copy_if_exists(s1_test_p, d1 / "test_preds_best.json")
    _copy_if_exists(s1_src / "views", d1 / "views")
    s1_sum = _strip_history(_load_json_safe(s1_sum_p))

    # 2. Stage-1B Faster R-CNN R50-FPN v2
    s2_src = src_root / "stage1_frcnn"
    d2 = out_dataset_dir / "2"
    d2.mkdir(parents=True, exist_ok=True)
    _copy_if_exists(_first_existing([s2_src / "checkpoints" / "best.pt", s2_src / "best.pt"]), d2 / "best.pt")
    s2_sum_p = _first_existing([s2_src / "stage1_frcnn_summary.json"])
    _copy_if_exists(s2_sum_p, d2 / "stage1_frcnn_summary.json")
    s2_val_p = _first_existing([s2_src / "coco_preds" / "val_preds_best.json", s2_src / "views" / "val_orig.json"])
    s2_test_p = _first_existing(
        [s2_src / "coco_preds" / "test_preds_best.json", s2_src / "views" / "test_orig.json"]
    )
    _copy_if_exists(s2_val_p, d2 / "val_preds_best.json")
    _copy_if_exists(s2_test_p, d2 / "test_preds_best.json")
    _copy_if_exists(s2_src / "views", d2 / "views")
    s2_sum = _strip_history(_load_json_safe(s2_sum_p))
    s2_stats = dict(s2_sum.get("model_stats") or {})
    if s2_stats.get("gflops") is None:
        est_gf = _estimate_frcnn_gflops(num_fg_classes, img_size=frcnn_img_size)
        if est_gf is not None:
            s2_stats["gflops"] = est_gf
            s2_stats["gflops_img_size"] = frcnn_img_size

    # 3. Cross-Family WBF
    wbf_src = _first_existing([src_root / wbf_folder_name, src_root / "wbf_yolo26_frcnn"])
    if wbf_src is None:
        raise FileNotFoundError(f"WBF folder missing under {src_root}")
    d3 = out_dataset_dir / "3"
    d3.mkdir(parents=True, exist_ok=True)
    _copy_if_exists(wbf_src / "val_wbf_preds.json", d3 / "val_wbf_preds.json")
    _copy_if_exists(wbf_src / "test_wbf_preds.json", d3 / "test_wbf_preds.json")
    _copy_if_exists(wbf_src / "train_proposals.json", d3 / "train_proposals.json")
    wbf_sum_p = wbf_src / "wbf_summary.json"
    _copy_if_exists(wbf_sum_p, d3 / "wbf_summary.json")
    wbf_sum = _strip_history(_load_json_safe(wbf_sum_p))

    s1_stats = dict(s1_sum.get("model_stats") or {})
    wbf_stats = _combine_stage_stats([s1_stats, s2_stats], "WBF (YOLO26m + Faster R-CNN)")

    # Helper to locate Stage-2 expert and blend dirs
    def _expert_dirs(branch: str) -> Tuple[Path, Path, Path]:
        suffix = "_no_bank" if branch == "no_bank" else ""
        conv = _first_existing([src_root / f"stage2_convnext_base_320{suffix}"])
        swin = _first_existing([src_root / f"stage2_swin_base_224{suffix}"])
        clip = _first_existing([src_root / f"stage2_vit_clip_224{suffix}"])
        missing = [n for n, p in [("convnext", conv), ("swin", swin), ("clip", clip)] if p is None]
        if missing:
            raise FileNotFoundError(f"Missing {branch} expert dirs {missing} in {src_root}")
        assert conv is not None and swin is not None and clip is not None
        return conv, swin, clip

    def _blend_dir(branch: str) -> Path:
        if branch == "no_bank":
            cands = [src_root / "final_blend_no_bank"]
        else:
            cands = [src_root / "final_blend"]
        p = _first_existing(cands)
        if p is None:
            raise FileNotFoundError(f"Missing {branch} blend dir in {src_root}")
        return p

    # 6 & 8: bank and no_bank
    d6_sums: Dict[str, Dict[str, Any]] = {}
    d8_sums: Dict[str, Dict[str, Any]] = {}
    for branch in ("no_bank", "bank"):
        conv_src, swin_src, clip_src = _expert_dirs(branch)
        blend_src = _blend_dir(branch)

        # Group 6: CLIP ViT-Base 224
        d6_b = out_dataset_dir / "6" / branch
        clip_sum = _package_single_stage2(clip_src, d6_b, prefix="")
        d6_sums[branch] = clip_sum

        # Group 8: 3-Expert Blend
        d8_b = out_dataset_dir / "8" / branch
        conv_sum = _package_single_stage2(conv_src, d8_b, prefix="convnext_")
        swin_sum = _package_single_stage2(swin_src, d8_b, prefix="swin_")
        clip_sum8 = _package_single_stage2(clip_src, d8_b, prefix="clip_")
        _copy_if_exists(blend_src / "blend_summary.json", d8_b / "blend_summary.json")
        _copy_if_exists(blend_src / "val_preds_best.json", d8_b / "val_preds_best.json")
        _copy_if_exists(blend_src / "test_preds_best.json", d8_b / "test_preds_best.json")
        b_sum = _strip_history(_load_json_safe(blend_src / "blend_summary.json"))

        clip_st = dict(clip_sum.get("model_stats") or {})
        conv_st = dict(conv_sum.get("model_stats") or {})
        swin_st = dict(swin_sum.get("model_stats") or {})
        e2e_stats = _combine_stage_stats(
            [s1_stats, s2_stats, conv_st, swin_st, clip_st],
            f"WBF + 3-Expert Blend ({branch})",
        )
        s2_only_stats = _combine_stage_stats([conv_st, swin_st, clip_st], f"3-Expert Stage-2 Only ({branch})")
        d8_sums[branch] = {
            "blend": b_sum,
            "stage2_only_stats": s2_only_stats,
            "end_to_end_stats": e2e_stats,
        }

    # Build unified 7-config prediction map for consistent COCO + Overlap evaluation
    configs: List[Tuple[str, str, Path, Path, Dict[str, Any]]] = [
        (
            "1",
            "YOLO26m (Stage-1A)",
            d1 / "val_preds_best.json",
            d1 / "test_preds_best.json",
            {"stage_only": s1_stats, "end_to_end": s1_stats},
        ),
        (
            "2",
            "Faster R-CNN R50-FPN v2 (Stage-1B)",
            d2 / "val_preds_best.json",
            d2 / "test_preds_best.json",
            {"stage_only": s2_stats, "end_to_end": s2_stats},
        ),
        (
            "3",
            "WBF (YOLO26m + Faster R-CNN)",
            d3 / "val_wbf_preds.json",
            d3 / "test_wbf_preds.json",
            {"stage_only": wbf_stats, "end_to_end": wbf_stats},
        ),
    ]

    for branch, label_tag in [("no_bank", "No GraphBank"), ("bank", "GraphBank")]:
        c6_stats = dict(d6_sums[branch].get("model_stats") or {})
        c6_e2e = _combine_stage_stats([s1_stats, s2_stats, c6_stats], f"WBF + CLIP ({branch})")
        configs.append(
            (
                f"6/{branch}",
                f"WBF + CLIP ViT-Base 224 ({label_tag})",
                out_dataset_dir / "6" / branch / "val_preds_best.json",
                out_dataset_dir / "6" / branch / "test_preds_best.json",
                {"stage2_only": c6_stats, "end_to_end": c6_e2e},
            )
        )
        configs.append(
            (
                f"8/{branch}",
                f"WBF + 3-Expert Blend ({label_tag})",
                out_dataset_dir / "8" / branch / "val_preds_best.json",
                out_dataset_dir / "8" / branch / "test_preds_best.json",
                {
                    "stage2_only": d8_sums[branch]["stage2_only_stats"],
                    "end_to_end": d8_sums[branch]["end_to_end_stats"],
                    "expert_weights": d8_sums[branch]["blend"].get("expert_weights"),
                    "fusion_cfg": d8_sums[branch]["blend"].get("fusion_cfg"),
                },
            )
        )

    summary_all: Dict[str, Any] = {
        "dataset": out_dataset_dir.name,
        "categories": val_gt_obj["categories"],
        "configs": {},
    }
    overlap_all: Dict[str, Any] = {
        "dataset": out_dataset_dir.name,
        "val": {"gt": str(val_gt), "models": {}},
        "test": {"gt": str(test_gt), "models": {}},
    }

    for key, desc, vp, tp, stats_meta in configs:
        if not vp.exists():
            raise FileNotFoundError(f"Missing val prediction JSON for {key}: {vp}")
        if not tp.exists():
            raise FileNotFoundError(f"Missing test prediction JSON for {key}: {tp}")

        val_m = evaluate_coco_metrics(val_gt, vp, score_thresh_pr=0.25, iou_thresh_pr=0.50)
        test_m = evaluate_coco_metrics(test_gt, tp, score_thresh_pr=0.25, iou_thresh_pr=0.50)
        summary_all["configs"][key] = {
            "label": desc,
            "model_stats": stats_meta,
            "val": val_m,
            "test": test_m,
        }
        overlap_all["val"]["models"][key] = evaluate_overlap_metrics(val_gt, vp)
        overlap_all["test"]["models"][key] = evaluate_overlap_metrics(test_gt, tp)

    (out_dataset_dir / "summary_all_metrics.json").write_text(
        json.dumps(summary_all, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dataset_dir / "overlap_metrics.json").write_text(
        json.dumps(overlap_all, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {"summary": summary_all, "overlap": overlap_all}


def main() -> None:
    parser = argparse.ArgumentParser(description="Package final 3-dataset ablation results into /final/.")
    parser.add_argument("--drive-root", type=str, default="/content/drive/MyDrive")
    parser.add_argument("--out-root", type=str, default="/content/drive/MyDrive/final")
    args = parser.parse_args()

    drive_root = Path(args.drive_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    for dst_name, src_name, wbf_name, frcnn_sz in DATASET_SPECS:
        print(f"[Package] Packaging {dst_name} from {drive_root / src_name}...", flush=True)
        res = package_dataset(
            out_dataset_dir=out_root / dst_name,
            src_root=drive_root / src_name,
            wbf_folder_name=wbf_name,
            frcnn_img_size=frcnn_sz,
        )
        print(f"=== {dst_name} SUMMARY_ALL_METRICS ===", flush=True)
        print(json.dumps(res["summary"], ensure_ascii=False), flush=True)
        print(f"=== {dst_name} OVERLAP_METRICS ===", flush=True)
        print(json.dumps(res["overlap"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
