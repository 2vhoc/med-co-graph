"""Unit & invariant checks for Hybrid NetworkBank, Detector, GRPO freezing, and 80/20 COCO split."""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import torch
import yaml
from PIL import Image

from data.coco_adapter import build_coco_from_folder, split_coco_dataset
from models.detector import build_detector
from models.grpo import GRPOClassifierTrainer
from models.network_bank import NetworkBank


def test_network_bank_hybrid_and_contrastive() -> None:
    bank = NetworkBank(feat_dim=1024, num_classes=6, num_sub_vectors=4, proj_dim=128, alpha=0.2)
    cls_before = bank.class_bank.clone()
    h = torch.randn(20, 1024, requires_grad=True)
    h_ref, meta = bank(h)
    assert h_ref.shape == (20, 1024)
    assert meta["z"].shape == (20, 128)
    assert meta["class_max_sim"].shape == (20, 6)
    assert torch.allclose(meta["alpha"], torch.full((20,), 0.2))

    labels = torch.tensor([0, 0, 1, 2, 3, 4, 5, 1, 2, 0] * 2)
    ious = torch.tensor([0.1, 0.15, 0.85, 0.9, 0.72, 0.8, 0.75, 0.68, 0.88, 0.2] * 2)
    bank.update_ema(meta["z"], labels, ious)
    assert (bank.class_bank - cls_before).abs().max().item() > 0.0
    assert bool(bank.class_initialized.all().item())

    l_con = bank.compute_contrastive_loss(meta["z"], labels, ious)
    assert l_con.item() > 0.0
    l_con.backward()
    assert h.grad is not None
    assert bank.sub_bank.grad is not None
    print("[PASS] test_network_bank_hybrid_and_contrastive")


def test_detector_forward_stage1() -> None:
    cfg = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    cfg["model"]["pretrained_backbone"] = False
    cfg["data"]["image_min_size"] = 256
    cfg["data"]["image_max_size"] = 320

    detector = build_detector(cfg, num_classes=6, mode_override="bank")
    detector.train()
    images = [torch.rand(3, 256, 256), torch.rand(3, 256, 256)]
    targets = [
        {"boxes": torch.tensor([[30.0, 30.0, 110.0, 110.0]]), "labels": torch.tensor([1])},
        {"boxes": torch.tensor([[60.0, 70.0, 150.0, 160.0]]), "labels": torch.tensor([2])},
    ]
    losses = detector(images, targets)
    assert "loss_classifier" in losses and "loss_contrastive" in losses
    assert "loss_diversity" not in losses
    loss_sum = sum(v for k, v in losses.items() if not k.startswith("_"))
    loss_sum.backward()
    print("[PASS] test_detector_forward_stage1")


def test_grpo_freeze_invariants() -> None:
    cfg = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    cfg["model"]["pretrained_backbone"] = False
    cfg["data"]["image_min_size"] = 256
    cfg["data"]["image_max_size"] = 320

    detector = build_detector(cfg, num_classes=6, mode_override="bank")
    torch.nn.init.normal_(detector.bank.proj_out[0].weight, std=0.02)

    trainer = GRPOClassifierTrainer(policy_model=detector, cfg=cfg, device=torch.device("cpu"))

    frozen_snap = {
        name: p.detach().clone()
        for name, p in trainer.policy.named_parameters()
        if not p.requires_grad
    }
    trainable_snap = {
        name: p.detach().clone()
        for name, p in trainer.policy.named_parameters()
        if p.requires_grad
    }

    assert any("backbone" in n for n in frozen_snap)
    assert any("bbox_pred" in n for n in frozen_snap)
    assert any("bank.sub_bank" in n for n in frozen_snap)
    assert any("cls_score" in n for n in trainable_snap)
    assert any("bank.cross_attn" in n for n in trainable_snap)

    images = [torch.rand(3, 256, 256), torch.rand(3, 256, 256)]
    targets = [
        {"boxes": torch.tensor([[40.0, 40.0, 120.0, 120.0]]), "labels": torch.tensor([1])},
        {"boxes": torch.tensor([[80.0, 90.0, 170.0, 190.0]]), "labels": torch.tensor([3])},
    ]
    metrics = trainer.step_batch(images, targets)
    assert "grpo_loss" in metrics and "kl_div" in metrics

    for name, p in trainer.policy.named_parameters():
        if not p.requires_grad:
            diff = (p.detach() - frozen_snap[name]).abs().max().item()
            assert diff == 0.0, f"Frozen parameter {name} changed by {diff}"

    changed = sum(
        1
        for name, p in trainer.policy.named_parameters()
        if p.requires_grad and (p.detach() - trainable_snap[name]).abs().max().item() > 0.0
    )
    assert changed > 0, "Expected trainable classification/f(h,B) parameters to update in GRPO"
    print(f"[PASS] test_grpo_freeze_invariants (updated_groups={changed}, kl={metrics['kl_div']:.5f})")


def test_coco_adapter_80_20_split() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        img_dir = tmp_path / "train_data" / "train"
        img_dir.mkdir(parents=True)
        csv_path = tmp_path / "labels.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["image_id", "class_name", "x_min", "y_min", "x_max", "y_max"])
            for i in range(20):
                fname = f"img_{i:02d}.png"
                Image.new("RGB", (128, 128)).save(img_dir / fname)
                cls_name = f"Lesion_{(i % 4) + 1}"
                writer.writerow([fname, cls_name, 10, 10, 60, 60])

        full_json = tmp_path / "full.json"
        coco = build_coco_from_folder(img_dir, full_json, csv_path, "csv")
        assert len(coco["images"]) == 20
        tr, va = split_coco_dataset(full_json, tmp_path / "tr.json", tmp_path / "va.json", val_ratio=0.20)
        assert len(tr["images"]) == 16 and len(va["images"]) == 4
    print("[PASS] test_coco_adapter_80_20_split (16 train / 4 val)")


if __name__ == "__main__":
    test_network_bank_hybrid_and_contrastive()
    test_detector_forward_stage1()
    test_grpo_freeze_invariants()
    test_coco_adapter_80_20_split()
