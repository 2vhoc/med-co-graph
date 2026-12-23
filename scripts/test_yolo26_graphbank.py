"""Fast local CPU unit tests for YOLO26m + Region-level Multi-Prototype GraphBank."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch
import yaml

from engine.run_two_stage_yolo26_graph import build_comparison_report
from engine.train_crop_graph import blend_scored_npz_paths, train_crop_graph
from engine.train_yolo26_graph import _create_smoke_dataset, train_yolo26_graph
from models.crop_graph_classifier import CropGraphClassifier
from models.graph_bank import MultiPrototypeGraphBank, build_cooccurrence_graph_from_coco
from models.yolo26_graph_detector import YOLO26GraphDetector


def test_graph_builder_and_warm_start() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        coco_path = Path(tmp) / "train.json"
        coco = {
            "images": [{"id": 1, "file_name": "a.png", "width": 256, "height": 256}],
            "categories": [
                {"id": 10, "name": "Cardiomegaly"},
                {"id": 20, "name": "Effusion"},
                {"id": 30, "name": "Nodule"},
            ],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 10, "bbox": [20, 20, 80, 80], "iscrowd": 0},
                {"id": 2, "image_id": 1, "category_id": 20, "bbox": [25, 25, 80, 80], "iscrowd": 0},
                {"id": 3, "image_id": 1, "category_id": 10, "bbox": [120, 120, 60, 60], "iscrowd": 0},
                {"id": 4, "image_id": 1, "category_id": 20, "bbox": [125, 120, 60, 60], "iscrowd": 0},
                {"id": 5, "image_id": 1, "category_id": 10, "bbox": [50, 140, 50, 50], "iscrowd": 0},
                {"id": 6, "image_id": 1, "category_id": 20, "bbox": [52, 142, 50, 50], "iscrowd": 0},
                {"id": 7, "image_id": 1, "category_id": 30, "bbox": [180, 20, 30, 30], "iscrowd": 0},
            ],
        }
        coco_path.write_text(json.dumps(coco), encoding="utf-8")

        spec = build_cooccurrence_graph_from_coco(
            coco_path,
            cat_id_to_idx={10: 0, 20: 1, 30: 2},
            class_names=["Cardiomegaly", "Effusion", "Nodule"],
            overlap_iou=0.30,
            max_composite_nodes=4,
            min_pair_count=3,
            include_background=True,
        )
        assert spec.composite_pairs == [(0, 1)], f"Expected composite pair (0, 1), got {spec.composite_pairs}"
        assert spec.num_nodes == 5  # 3 diseases + 1 bg + 1 composite
        assert spec.adj_prior[0][4] > 0.0 and spec.adj_prior[4][0] > 0.0

        bank = MultiPrototypeGraphBank(feat_dim=64, graph_spec=spec, num_prototypes=5, proj_dim=32, gnn_dim=32)
        assert not bank.prototypes.requires_grad

        # Test K-Means warm start (>= K samples and < K fallback)
        warm_counts = bank.warm_start_from_features(
            {
                0: torch.randn(12, 64),
                1: torch.randn(2, 64),  # < 5 fallback
                4: torch.randn(7, 64),
            }
        )
        assert warm_counts == {0: 12, 1: 2, 4: 7}
        assert bool(bank.proto_initialized[0]) and bool(bank.proto_initialized[1]) and bool(bank.proto_initialized[4])
        norms = bank.prototypes.norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_detector_gradients_ema_and_multilabel_infer() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        coco_path = Path(tmp) / "train.json"
        coco = {
            "images": [{"id": 1, "file_name": "a.png", "width": 256, "height": 256}],
            "categories": [{"id": 1, "name": "A"}, {"id": 2, "name": "B"}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [40, 40, 80, 80], "iscrowd": 0},
                {"id": 2, "image_id": 1, "category_id": 2, "bbox": [42, 42, 78, 78], "iscrowd": 0},
            ],
        }
        coco_path.write_text(json.dumps(coco), encoding="utf-8")
        spec = build_cooccurrence_graph_from_coco(
            coco_path, {1: 0, 2: 1}, ["A", "B"], overlap_iou=0.30, min_pair_count=1
        )
        det = YOLO26GraphDetector(
            num_classes=2,
            graph_spec=spec,
            img_size=128,
            feat_dim=64,
            fpn_dim=32,
            proj_dim=32,
            gnn_dim=32,
            freeze_yolo=True,
            use_dummy_backbone=True,
        )
        det.train()
        proto_before = det.graph_bank.prototypes.clone()

        imgs = [torch.rand(3, 128, 128), torch.rand(3, 128, 128)]
        gt_boxes = [torch.tensor([[20.0, 20.0, 60.0, 60.0], [22.0, 22.0, 58.0, 58.0]]), torch.zeros((0, 4))]
        gt_labels = [torch.tensor([1, 2]), torch.zeros((0,), dtype=torch.long)]

        losses = det.forward_train(imgs, gt_boxes, gt_labels)
        losses["loss_total"].backward()

        assert det.graph_bank.gate.grad is not None
        assert det.graph_bank.node_readout.weight.grad is not None
        assert det.graph_bank.node_readout.weight.grad.abs().sum().item() > 0.0
        assert det.graph_bank.proj_in[0].weight.grad is not None
        assert det.graph_bank.prototypes.grad is None
        assert not torch.allclose(det.graph_bank.prototypes, proto_before)

        outs = det.forward_infer(imgs, score_thresh=0.05)
        assert len(outs) == 2
        assert outs[0]["boxes"].ndim == 2 and outs[0]["boxes"].shape[1] == 4


def test_smoke_train_resume_and_drive_sync() -> None:
    cfg = yaml.safe_load(Path("configs/yolo26_graph.yaml").read_text(encoding="utf-8"))
    cfg["model"]["img_size"] = 128
    cfg["model"]["feat_dim"] = 64
    cfg["model"]["fpn_dim"] = 32
    cfg["model"]["graph_bank"]["proj_dim"] = 32
    cfg["model"]["graph_bank"]["gnn_dim"] = 32
    cfg["model"]["graph_bank"]["min_pair_count"] = 2
    cfg["train"]["batch_size"] = 4
    cfg["train"]["amp"] = False
    cfg["train"]["warm_start_batches"] = 3
    cfg["eval"]["score_thresh"] = 0.05

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "run_out"
        drive_dir = Path(tmp) / "gdrive_backup"

        # Phase 1: Train 1 epoch and sync to Drive
        cfg["train"]["epochs"] = 1
        res1 = train_yolo26_graph(
            cfg=cfg,
            output_dir=out_dir,
            drive_dir=drive_dir,
            resume="none",
            smoke_test=True,
            use_dummy_backbone=True,
        )
        assert len(res1["history"]) == 1
        assert (drive_dir / "checkpoints" / "last.pt").exists()
        assert (drive_dir / "coco_preds" / "val_preds_epoch_001.json").exists()
        assert (drive_dir / "metrics" / "val_metrics_epoch_001.json").exists()
        assert (drive_dir / "history.json").exists()

        # Simulate Colab runtime reset: delete local checkpoint, resume automatically from Drive!
        (out_dir / "checkpoints" / "last.pt").unlink()
        cfg["train"]["epochs"] = 2
        res2 = train_yolo26_graph(
            cfg=cfg,
            output_dir=out_dir,
            drive_dir=drive_dir,
            resume="auto",
            smoke_test=True,
            use_dummy_backbone=True,
        )
        assert len(res2["history"]) == 2
        assert [h["epoch"] for h in res2["history"]] == [1, 2]
        assert (drive_dir / "coco_preds" / "val_preds_epoch_002.json").exists()
        metrics2 = json.loads((drive_dir / "metrics" / "val_metrics_epoch_002.json").read_text(encoding="utf-8"))
        for key in ("mAP_50", "mAP_50_95", "AP50_per_class", "precision_pct", "recall_pct"):
            assert key in metrics2["val"], f"Missing {key} in val metrics"


def test_comparison_report_builder() -> None:
    s1 = {
        "model_stats": {"params_M": 21.8, "trainable_params_M": 21.8, "gflops": 75.0, "fps": 42.0},
        "val": {
            "mAP_50": 32.5,
            "mAP_50_95": 18.4,
            "precision_pct": 48.0,
            "recall_pct": 51.0,
            "f1_pct": 49.45,
            "AP50_per_class": {"Consolidation": 35.0, "Effusion": 30.0},
            "AP50_95_per_class": {"Consolidation": 20.0, "Effusion": 16.8},
        },
        "test": {
            "mAP_50": 31.0,
            "mAP_50_95": 17.5,
            "precision_pct": 46.5,
            "recall_pct": 49.0,
            "f1_pct": 47.72,
            "AP50_per_class": {"Consolidation": 34.0, "Effusion": 28.0},
            "AP50_95_per_class": {"Consolidation": 19.0, "Effusion": 16.0},
        },
    }
    s2 = {
        "model_stats": {"params_M": 23.2, "trainable_params_M": 1.4, "gflops": 76.2, "fps": 39.5},
        "val": {
            "mAP_50": 36.1,
            "mAP_50_95": 20.2,
            "precision_pct": 52.4,
            "recall_pct": 53.0,
            "f1_pct": 52.7,
            "AP50_per_class": {"Consolidation": 38.5, "Effusion": 33.7},
            "AP50_95_per_class": {"Consolidation": 21.6, "Effusion": 18.8},
        },
        "test": {
            "mAP_50": 34.8,
            "mAP_50_95": 19.1,
            "precision_pct": 51.0,
            "recall_pct": 51.5,
            "f1_pct": 51.25,
            "AP50_per_class": {"Consolidation": 37.2, "Effusion": 32.4},
            "AP50_95_per_class": {"Consolidation": 20.5, "Effusion": 17.7},
        },
        "graph_summary": {
            "num_nodes": 4,
            "num_diseases": 2,
            "composite_pairs": [{"pair": ["Consolidation", "Effusion"], "count": 495}],
        },
    }
    with tempfile.TemporaryDirectory() as tmp:
        out = build_comparison_report(s1, s2, Path(tmp))
        assert out["json_path"].exists() and out["md_path"].exists()
        assert out["report"]["val"]["summary"]["mAP_50"]["delta"] == 3.6
        assert out["report"]["test"]["per_class"]["Effusion"]["ap50_delta"] == 4.4


def test_crop_graph_classifier() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        smoke_paths = _create_smoke_dataset(root / "smoke")
        train_coco = smoke_paths["train_json"]
        val_coco = smoke_paths["val_json"]

        spec = build_cooccurrence_graph_from_coco(
            train_coco, {1: 0, 2: 1, 3: 2}, ["Cardiomegaly", "Effusion", "Infiltration"], overlap_iou=0.30, min_pair_count=2
        )
        model = CropGraphClassifier(
            graph_spec=spec,
            backbone_name="dummy",
            feat_dim=64,
            num_prototypes=5,
            proj_dim=32,
            gnn_dim=32,
            use_dummy_backbone=True,
        )
        model.train()
        proto_before = model.graph_bank.prototypes.clone()

        crops = torch.rand(5, 3, 64, 64)
        global_imgs = torch.rand(2, 3, 64, 64)
        crop_img_idx = torch.tensor([0, 0, 0, 1, 1], dtype=torch.long)
        geo_feats = torch.rand(5, 8)
        targets = torch.tensor(
            [
                [1.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )

        logits, aux = model(crops, global_imgs, crop_img_idx, geo_feats)
        loss_dict = model.graph_bank.compute_losses(logits, aux, targets, bg_loss_weight=0.5)
        loss_dict["loss_total"].backward()
        model.graph_bank.update_ema(aux["z"], targets)

        assert model.graph_bank.node_readout.weight.grad is not None
        assert model.graph_bank.node_readout.weight.grad.abs().sum().item() > 0.0
        assert model.graph_bank.gnn_blocks[0].qkv.weight.grad.abs().sum().item() > 0.0
        assert model.geo_mlp[0].weight.grad.abs().sum().item() > 0.0
        assert model.encoder.net[0].weight.grad.abs().sum().item() > 0.0
        assert model.graph_bank.prototypes.grad is None
        assert not torch.allclose(model.graph_bank.prototypes, proto_before)

        # Build synthetic Stage-1 proposals and run end-to-end 2-epoch train + blend
        props_dir = root / "props"
        props_dir.mkdir(parents=True, exist_ok=True)
        for coco_p, out_name in [(train_coco, "train_proposals.json"), (val_coco, "val_wbf_preds.json"), (val_coco, "test_wbf_preds.json")]:
            coco_d = json.loads(coco_p.read_text(encoding="utf-8"))
            props = [
                {"image_id": ann["image_id"], "category_id": ann["category_id"], "bbox": ann["bbox"], "score": 0.75}
                for ann in coco_d["annotations"]
            ]
            # Add one background proposal per image
            for im in coco_d["images"]:
                props.append({"image_id": im["id"], "category_id": 1, "bbox": [5, 5, 25, 25], "score": 0.30})
            (props_dir / out_name).write_text(json.dumps(props), encoding="utf-8")

        out_a = root / "exp_a"
        summary = train_crop_graph(
            data_root=root / "smoke",
            proposals_dir=props_dir,
            output_dir=out_a,
            backbone="dummy",
            epochs=2,
            patience=2,
            batch_size=4,
            num_workers=0,
            crop_size=64,
            global_size=64,
            warm_start_batches=3,
            resume="none",
            pretrained=False,
            use_dummy_backbone=True,
            train_coco_override=train_coco,
            val_coco_override=val_coco,
            test_coco_override=val_coco,
            train_images_override=smoke_paths["train_images"],
            val_images_override=smoke_paths["val_images"],
            test_images_override=smoke_paths["val_images"],
        )
        assert (out_a / "scored_proposals" / "val_scored_best.npz").exists()
        assert (out_a / "scored_proposals" / "test_scored_best.npz").exists()
        assert summary["val"]["mAP_50"] >= 0.0

        blend_res = blend_scored_npz_paths(
            npz_paths=[out_a, out_a],
            weights=[0.5, 0.5],
            val_gt_json=val_coco,
            test_gt_json=val_coco,
            out_dir=root / "blend_out",
        )
        assert (root / "blend_out" / "blend_summary.json").exists()
        assert blend_res["val"]["mAP_50"] >= 0.0


if __name__ == "__main__":
    test_graph_builder_and_warm_start()
    print("[PASS] test_graph_builder_and_warm_start")
    test_detector_gradients_ema_and_multilabel_infer()
    print("[PASS] test_detector_gradients_ema_and_multilabel_infer")
    test_smoke_train_resume_and_drive_sync()
    print("[PASS] test_smoke_train_resume_and_drive_sync")
    test_comparison_report_builder()
    print("[PASS] test_comparison_report_builder")
    test_crop_graph_classifier()
    print("[PASS] test_crop_graph_classifier")
    print("ALL GRAPHBANK UNIT TESTS PASSED!")
