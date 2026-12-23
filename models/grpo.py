"""Stage 2 GRPO Trainer adapted for RoI Classification in Chest X-ray Detection."""

from __future__ import annotations

import copy
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from .detector import XRayNetBankDetector


class GRPOClassifierTrainer:
    """Group Relative Policy Optimization (GRPO) for RoI Classification Head + f(h, B).

    Samples G class labels per candidate RoI with temperature scaling, scores them with
    a clinical risk-aware + Network Bank consistency reward, computes group-centered advantages,
    and optimizes clipped surrogate objective with KL regularization to Stage 1 ref model.
    """

    def __init__(
        self,
        policy_model: XRayNetBankDetector,
        cfg: dict,
        class_weights: Optional[torch.Tensor] = None,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.device = device
        self.policy = policy_model.to(device)
        self.policy.prepare_stage2_grpo()

        self.ref_model = copy.deepcopy(self.policy).to(device)
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad = False

        gcfg = cfg["stage2_grpo"]
        self.group_size = int(gcfg.get("group_size", 8))
        self.sample_temp = float(gcfg.get("sample_temp", 1.5))
        self.clip_eps = float(gcfg.get("clip_eps", 0.2))
        self.kl_beta = float(gcfg.get("kl_beta", 0.05))
        self.hard_roi_per_image = int(gcfg.get("hard_roi_per_image", 64))
        self.iou_match_threshold = float(gcfg.get("iou_match_threshold", 0.5))
        self.inner_steps = int(gcfg.get("inner_steps", 2))

        rcfg = gcfg.get("reward", {})
        self.w_correct_fg = float(rcfg.get("correct_fg", 1.5))
        self.w_correct_bg = float(rcfg.get("correct_bg", 0.5))
        self.w_wrong_fg_to_fg = float(rcfg.get("wrong_fg_to_fg", -3.0))
        self.w_missed_fg_to_bg = float(rcfg.get("missed_fg_to_bg", -3.5))
        self.w_fp_bg_to_fg = float(rcfg.get("false_pos_bg_to_fg", -1.8))
        self.w_bank_consistency = float(rcfg.get("bank_consistency_weight", 0.4))
        self.rare_class_boost = bool(rcfg.get("rare_class_boost", True))

        if class_weights is not None:
            self.class_weights = class_weights.to(device)
        else:
            self.class_weights = torch.ones(self.policy.num_classes, device=device)

        trainable_params = [p for p in self.policy.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=float(gcfg.get("lr", 5e-5)),
            weight_decay=1e-4,
        )

    @torch.no_grad()
    def compute_rewards(
        self,
        actions: torch.Tensor,
        gt_labels: torch.Tensor,
        max_ious: torch.Tensor,
        class_max_sim: torch.Tensor,
    ) -> torch.Tensor:
        """Compute clinical risk-weighted + bank-consistency reward (N, G)."""
        N, G = actions.shape
        gt_exp = gt_labels.unsqueeze(1).expand(N, G)
        iou_exp = max_ious.unsqueeze(1).expand(N, G).clamp(0.0, 1.0)

        is_fg_gt = gt_exp > 0
        is_fg_act = actions > 0
        is_match = actions == gt_exp

        rewards = torch.zeros((N, G), device=actions.device, dtype=torch.float32)

        # 1. Correct lesion detection (scaled modestly by IoU quality and inverse class frequency)
        fg_correct_mask = is_fg_gt & is_match
        cls_boost = self.class_weights[gt_exp] if self.rare_class_boost else 1.0
        rewards[fg_correct_mask] = (
            self.w_correct_fg * cls_boost * (0.6 + 0.4 * iou_exp)
        )[fg_correct_mask]

        # 2. Correct background rejection
        rewards[~is_fg_gt & ~is_fg_act] = self.w_correct_bg

        # 3. Misclassification between lesions (primary problem: bbox right, object class wrong)
        rewards[is_fg_gt & is_fg_act & ~is_match] = self.w_wrong_fg_to_fg

        # 4. Missed lesion (False Negative)
        rewards[is_fg_gt & ~is_fg_act] = self.w_missed_fg_to_bg

        # 5. False Positive on normal anatomy
        rewards[~is_fg_gt & is_fg_act] = self.w_fp_bg_to_fg

        # 6. Prototype Bank consistency bonus/penalty for the predicted class
        if self.w_bank_consistency > 0.0 and self.policy.mode == "bank":
            pred_sim = class_max_sim.gather(1, actions)  # (N, G)
            rewards = rewards + self.w_bank_consistency * pred_sim

        return rewards

    def step_batch(
        self,
        images: List[torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
    ) -> Dict[str, float]:
        """Run one GRPO update step on hard/candidate RoIs from a batch of images."""
        roi_batch = self.policy.extract_candidate_rois(
            images,
            targets,
            max_per_image=self.hard_roi_per_image,
            iou_match_threshold=self.iou_match_threshold,
        )
        h = roi_batch["h"]
        gt_labels = roi_batch["gt_labels"]
        max_ious = roi_batch["max_ious"]

        if h.size(0) == 0:
            return {"grpo_loss": 0.0, "policy_loss": 0.0, "kl_div": 0.0, "mean_reward": 0.0}

        with torch.no_grad():
            ref_logits, _, _ = self.ref_model.classify_from_roi_features(h)
            ref_log_probs_all = F.log_softmax(ref_logits, dim=-1)

            # Old policy sampling with exploration temperature tau > 1
            init_logits, _, init_meta = self.policy.classify_from_roi_features(h)
            sample_probs = F.softmax(init_logits / self.sample_temp, dim=-1)
            actions = torch.multinomial(sample_probs, num_samples=self.group_size, replacement=True)
            old_log_probs = F.log_softmax(init_logits, dim=-1).gather(1, actions)

            rewards = self.compute_rewards(
                actions=actions,
                gt_labels=gt_labels,
                max_ious=max_ious,
                class_max_sim=init_meta["class_max_sim"],
            )
            # Group-centered advantage (Dr.GRPO style, safe when group std == 0)
            advantages = rewards - rewards.mean(dim=1, keepdim=True)

        # Keep head modules in train mode for dropout/layernorm consistency if any
        self.policy.train()
        last_metrics = {}
        for _ in range(self.inner_steps):
            self.optimizer.zero_grad(set_to_none=True)
            logits, _, meta = self.policy.classify_from_roi_features(h)
            log_probs_all = F.log_softmax(logits, dim=-1)
            probs_all = log_probs_all.exp()

            action_log_probs = log_probs_all.gather(1, actions)
            ratio = torch.exp(action_log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            # Exact analytical KL(pi_theta || pi_ref)
            kl_div = (probs_all * (log_probs_all - ref_log_probs_all)).sum(dim=-1).mean()
            total_loss = policy_loss + self.kl_beta * kl_div

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.policy.parameters() if p.requires_grad], max_norm=2.0
            )
            self.optimizer.step()

            last_metrics = {
                "grpo_loss": float(total_loss.item()),
                "policy_loss": float(policy_loss.item()),
                "kl_div": float(kl_div.item()),
                "mean_reward": float(rewards.mean().item()),
                "alpha_mean": float(meta["alpha"].mean().item()),
            }
        return last_metrics
