"""Evaluate Multi-Label Spatial Overlap Cluster Metrics (Overlap-Any/All @50 and @95) from COCO JSONs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torchvision.ops import box_iou


def _xywh_to_xyxy_tensor(boxes: Sequence[Sequence[float]]) -> torch.Tensor:
    if not boxes:
        return torch.zeros((0, 4), dtype=torch.float32)
    t = torch.tensor(boxes, dtype=torch.float32)
    t[:, 2] = t[:, 0] + t[:, 2].clamp(min=0.0)
    t[:, 3] = t[:, 1] + t[:, 3].clamp(min=0.0)
    return t


def build_overlap_clusters(
    gt_dict: Dict[str, Any],
    iou_thresh: float,
) -> List[Dict[str, Any]]:
    """Step 1: Build cross-class connected components with pairwise IoU >= tau and >= 2 distinct classes."""
    anns_by_img: Dict[int, List[Tuple[int, List[float]]]] = defaultdict(list)
    for ann in gt_dict.get("annotations", []):
        if ann.get("iscrowd", 0) != 0:
            continue
        anns_by_img[int(ann["image_id"])].append(
            (int(ann["category_id"]), [float(v) for v in ann["bbox"]])
        )

    clusters: List[Dict[str, Any]] = []
    for img_id in sorted(anns_by_img.keys()):
        items = anns_by_img[img_id]
        n = len(items)
        if n < 2:
            continue
        cats = [it[0] for it in items]
        boxes_t = _xywh_to_xyxy_tensor([it[1] for it in items])
        ious = box_iou(boxes_t, boxes_t)

        adj: List[List[int]] = [[] for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if cats[i] != cats[j] and float(ious[i, j].item()) >= iou_thresh:
                    adj[i].append(j)
                    adj[j].append(i)

        visited = [False] * n
        for start in range(n):
            if visited[start] or not adj[start]:
                continue
            comp: List[int] = []
            q: deque[int] = deque([start])
            visited[start] = True
            while q:
                u = q.popleft()
                comp.append(u)
                for v in adj[u]:
                    if not visited[v]:
                        visited[v] = True
                        q.append(v)

            boxes_by_cls: Dict[int, List[int]] = defaultdict(list)
            for idx in comp:
                boxes_by_cls[cats[idx]].append(idx)
            if len(boxes_by_cls) >= 2:
                clusters.append(
                    {
                        "image_id": img_id,
                        "classes": sorted(boxes_by_cls.keys()),
                        "boxes_by_cls": {
                            cid: boxes_t[idxs] for cid, idxs in sorted(boxes_by_cls.items())
                        },
                    }
                )
    return clusters


def _index_preds_by_img_cls(
    preds: Sequence[Dict[str, Any]],
) -> Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]]:
    grouped: Dict[Tuple[int, int], List[Tuple[float, List[float]]]] = defaultdict(list)
    for p in preds:
        grouped[(int(p["image_id"]), int(p["category_id"]))].append(
            (float(p["score"]), [float(v) for v in p["bbox"]])
        )

    out: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
    for key, items in grouped.items():
        items_sorted = sorted(items, key=lambda x: -x[0])
        scores_t = torch.tensor([x[0] for x in items_sorted], dtype=torch.float32)
        boxes_t = _xywh_to_xyxy_tensor([x[1] for x in items_sorted])
        out[key] = (boxes_t, scores_t)
    return out


def _score_clusters_at_thresh(
    clusters: Sequence[Dict[str, Any]],
    preds_by_img_cls: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]],
    theta: float,
    match_iou: float = 0.50,
) -> Dict[str, Any]:
    """Steps 2 & 3: Match predictions >= theta at IoU >= 0.50 to each class inside cluster G."""
    m_total = len(clusters)
    if m_total == 0:
        return {
            "num_clusters": 0,
            "overlap_any_pct": None,
            "overlap_all_pct": None,
            "any_hits": 0,
            "all_hits": 0,
        }

    any_hits = 0
    all_hits = 0
    for cl in clusters:
        img_id = int(cl["image_id"])
        cls_hits: List[bool] = []
        for cid in cl["classes"]:
            gt_boxes = cl["boxes_by_cls"][cid]
            pred_pair = preds_by_img_cls.get((img_id, cid))
            if pred_pair is None:
                cls_hits.append(False)
                continue
            pred_boxes, pred_scores = pred_pair
            keep = pred_scores >= theta
            if not bool(keep.any().item()):
                cls_hits.append(False)
                continue
            ious = box_iou(pred_boxes[keep], gt_boxes)
            cls_hits.append(bool((ious.max().item()) >= match_iou))

        if any(cls_hits):
            any_hits += 1
        if all(cls_hits):
            all_hits += 1

    return {
        "num_clusters": m_total,
        "overlap_any_pct": round(100.0 * any_hits / m_total, 2),
        "overlap_all_pct": round(100.0 * all_hits / m_total, 2),
        "any_hits": int(any_hits),
        "all_hits": int(all_hits),
    }


def _tag_predictions_fp(
    gt_dict: Dict[str, Any],
    preds_by_img_cls: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]],
    match_iou: float = 0.50,
) -> Tuple[List[Tuple[float, bool]], int]:
    """Greedy 1-to-1 class-matched evaluation in descending score order to tag FP flags."""
    gts_by_img_cls: Dict[Tuple[int, int], List[List[float]]] = defaultdict(list)
    for ann in gt_dict.get("annotations", []):
        if ann.get("iscrowd", 0) != 0:
            continue
        gts_by_img_cls[(int(ann["image_id"]), int(ann["category_id"]))].append(
            [float(v) for v in ann["bbox"]]
        )

    scored_events: List[Tuple[float, bool]] = []
    for key, (pred_boxes, pred_scores) in preds_by_img_cls.items():
        gt_raw = gts_by_img_cls.get(key, [])
        if not gt_raw:
            for sc in pred_scores.tolist():
                scored_events.append((float(sc), True))
            continue

        gt_boxes = _xywh_to_xyxy_tensor(gt_raw)
        ious = box_iou(pred_boxes, gt_boxes)
        used_gt: set[int] = set()
        for pi in range(pred_boxes.size(0)):
            best_iou = 0.0
            best_gi = -1
            for gi in range(gt_boxes.size(0)):
                if gi in used_gt:
                    continue
                val = float(ious[pi, gi].item())
                if val >= match_iou and val > best_iou:
                    best_iou = val
                    best_gi = gi
            is_fp = best_gi < 0
            if not is_fp:
                used_gt.add(best_gi)
            scored_events.append((float(pred_scores[pi].item()), is_fp))

    num_images = max(1, len(gt_dict.get("images", [])))
    return scored_events, num_images


def _calibrate_equal_fp_thresholds(
    scored_events: Sequence[Tuple[float, bool]],
    num_images: int,
    fp_targets: Sequence[float] = (0.5, 1.0, 2.0),
) -> Dict[str, Dict[str, Any]]:
    """Find per-model score thresholds matching target FP/img budgets cleanly without ties issues."""
    if not scored_events:
        return {
            str(r): {"theta": 1.0, "actual_fp": 0, "actual_fp_per_img": 0.0}
            for r in fp_targets
        }

    # Group by exact descending unique score so >= theta selects whole score groups consistently
    by_score: Dict[float, List[bool]] = defaultdict(list)
    for sc, is_fp in scored_events:
        by_score[sc].append(is_fp)

    desc_scores = sorted(by_score.keys(), reverse=True)
    cum_fp_steps: List[Tuple[float, int]] = []
    running_fp = 0
    for sc in desc_scores:
        running_fp += sum(1 for flag in by_score[sc] if flag)
        cum_fp_steps.append((sc, running_fp))

    out: Dict[str, Dict[str, Any]] = {}
    for target in fp_targets:
        max_fp = float(target) * float(num_images)
        chosen_theta: Optional[float] = None
        chosen_fp = 0
        for sc, c_fp in cum_fp_steps:
            if float(c_fp) <= max_fp + 1e-9:
                chosen_theta = sc
                chosen_fp = c_fp
            else:
                break
        if chosen_theta is None:
            chosen_theta = float(desc_scores[0]) + 1e-6
            chosen_fp = 0
        out[str(target)] = {
            "theta": round(float(chosen_theta), 6),
            "actual_fp": int(chosen_fp),
            "actual_fp_per_img": round(float(chosen_fp) / float(num_images), 4),
        }
    return out


def _eval_both_taus(
    clusters_50: Sequence[Dict[str, Any]],
    clusters_95: Sequence[Dict[str, Any]],
    preds_by_img_cls: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]],
    theta: float,
    match_iou: float,
) -> Dict[str, Any]:
    r50 = _score_clusters_at_thresh(clusters_50, preds_by_img_cls, theta=theta, match_iou=match_iou)
    r95 = _score_clusters_at_thresh(clusters_95, preds_by_img_cls, theta=theta, match_iou=match_iou)
    return {
        "Overlap-Any@50": r50["overlap_any_pct"],
        "Overlap-All@50": r50["overlap_all_pct"],
        "Overlap-Any@95": r95["overlap_any_pct"],
        "Overlap-All@95": r95["overlap_all_pct"],
        "hits_50": {"any": r50["any_hits"], "all": r50["all_hits"], "total": r50["num_clusters"]},
        "hits_95": {"any": r95["any_hits"], "all": r95["all_hits"], "total": r95["num_clusters"]},
    }


def evaluate_overlap_metrics(
    gt_json_path: str | Path,
    pred_json_path: str | Path,
    fixed_thresh: float = 0.25,
    fp_targets: Sequence[float] = (0.5, 1.0, 2.0),
    match_iou: float = 0.50,
) -> Dict[str, Any]:
    """Compute Overlap-Any/All @50 and @95 under both fixed theta=0.25 and Equal-FP FROC modes."""
    gt_dict = json.loads(Path(gt_json_path).read_text(encoding="utf-8"))
    preds = json.loads(Path(pred_json_path).read_text(encoding="utf-8"))

    clusters_50 = build_overlap_clusters(gt_dict, iou_thresh=0.50)
    clusters_95 = build_overlap_clusters(gt_dict, iou_thresh=0.95)
    preds_by_img_cls = _index_preds_by_img_cls(preds)
    scored_events, num_images = _tag_predictions_fp(gt_dict, preds_by_img_cls, match_iou=match_iou)

    # Mode 1: Fixed operating threshold theta = 0.25
    fixed_fp = sum(1 for sc, is_fp in scored_events if is_fp and sc >= fixed_thresh)
    fixed_res = {
        "theta": float(fixed_thresh),
        "actual_fp": int(fixed_fp),
        "actual_fp_per_img": round(float(fixed_fp) / float(num_images), 4),
        **_eval_both_taus(clusters_50, clusters_95, preds_by_img_cls, theta=fixed_thresh, match_iou=match_iou),
    }

    # Mode 2: Equal-FP FROC over fp_targets = {0.5, 1.0, 2.0}
    cal = _calibrate_equal_fp_thresholds(scored_events, num_images, fp_targets=fp_targets)
    per_target: Dict[str, Any] = {}
    for key, info in cal.items():
        per_target[key] = {
            **info,
            **_eval_both_taus(clusters_50, clusters_95, preds_by_img_cls, theta=float(info["theta"]), match_iou=match_iou),
        }

    metric_names = ("Overlap-Any@50", "Overlap-All@50", "Overlap-Any@95", "Overlap-All@95")
    mean_froc: Dict[str, Optional[float]] = {}
    for m_name in metric_names:
        vals = [per_target[str(t)][m_name] for t in fp_targets if per_target[str(t)][m_name] is not None]
        mean_froc[m_name] = round(sum(vals) / len(vals), 2) if vals else None

    return {
        "num_images": int(num_images),
        "num_clusters_50": len(clusters_50),
        "num_clusters_95": len(clusters_95),
        f"fixed_{fixed_thresh}": fixed_res,
        "equal_fp_froc": {
            "fp_targets": [float(t) for t in fp_targets],
            "per_target": per_target,
            "mean": mean_froc,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 4 Multi-Label Overlap Metrics on COCO JSON files.")
    parser.add_argument("--gt", type=str, required=True, help="Path to COCO GT JSON.")
    parser.add_argument(
        "--preds",
        nargs="+",
        required=True,
        help="Entries as `model_name=/path/to/preds.json` or plain `/path/to/preds.json`.",
    )
    parser.add_argument("--out", type=str, default=None, help="Optional output JSON path.")
    parser.add_argument("--fixed-thresh", type=float, default=0.25)
    parser.add_argument("--fp-targets", nargs="+", type=float, default=[0.5, 1.0, 2.0])
    parser.add_argument("--match-iou", type=float, default=0.50)
    args = parser.parse_args()

    results: Dict[str, Any] = {"gt": args.gt, "models": {}}
    for item in args.preds:
        if "=" in item:
            name, path = item.split("=", 1)
        else:
            path = item
            name = Path(path).stem
        res = evaluate_overlap_metrics(
            args.gt,
            path,
            fixed_thresh=args.fixed_thresh,
            fp_targets=args.fp_targets,
            match_iou=args.match_iou,
        )
        results["models"][name] = res
        f_key = f"fixed_{args.fixed_thresh}"
        f_r = res[f_key]
        m_r = res["equal_fp_froc"]["mean"]
        print(
            f"[Overlap] {name}: M50={res['num_clusters_50']} M95={res['num_clusters_95']} | "
            f"Fixed@{args.fixed_thresh} (FP/img={f_r['actual_fp_per_img']}): "
            f"Any@50={f_r['Overlap-Any@50']} All@50={f_r['Overlap-All@50']} "
            f"Any@95={f_r['Overlap-Any@95']} All@95={f_r['Overlap-All@95']} | "
            f"EqualFP-Mean: Any@50={m_r['Overlap-Any@50']} All@50={m_r['Overlap-All@50']} "
            f"Any@95={m_r['Overlap-Any@95']} All@95={m_r['Overlap-All@95']}",
            flush=True,
        )

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Overlap] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
