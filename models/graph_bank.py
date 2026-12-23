"""Region-level Multi-Prototype Co-occurrence GraphBank for multi-label lesion classification."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CooccurrenceGraphSpec:
    """Serializable specification of the region-level disease co-occurrence graph."""

    num_classes: int
    class_names: List[str]
    include_background: bool
    composite_pairs: List[Tuple[int, int]]
    adj_prior: List[List[float]]
    pair_counts: Dict[str, int]

    @property
    def bg_index(self) -> Optional[int]:
        return self.num_classes if self.include_background else None

    @property
    def composite_offset(self) -> int:
        return self.num_classes + (1 if self.include_background else 0)

    @property
    def num_nodes(self) -> int:
        return self.composite_offset + len(self.composite_pairs)

    def node_label(self, node_idx: int) -> str:
        if node_idx < self.num_classes:
            return self.class_names[node_idx]
        if self.include_background and node_idx == self.num_classes:
            return "Background"
        comp_idx = node_idx - self.composite_offset
        a, b = self.composite_pairs[comp_idx]
        return f"{self.class_names[a]}+{self.class_names[b]}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_classes": self.num_classes,
            "class_names": list(self.class_names),
            "include_background": self.include_background,
            "composite_pairs": [[int(a), int(b)] for a, b in self.composite_pairs],
            "adj_prior": self.adj_prior,
            "pair_counts": dict(self.pair_counts),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CooccurrenceGraphSpec":
        return cls(
            num_classes=int(data["num_classes"]),
            class_names=list(data["class_names"]),
            include_background=bool(data["include_background"]),
            composite_pairs=[(int(p[0]), int(p[1])) for p in data.get("composite_pairs", [])],
            adj_prior=[[float(v) for v in row] for row in data["adj_prior"]],
            pair_counts={str(k): int(v) for k, v in data.get("pair_counts", {}).items()},
        )

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "CooccurrenceGraphSpec":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _box_iou_xywh(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + max(0.0, aw), ay1 + max(0.0, ah)
    bx2, by2 = bx1 + max(0.0, bw), by1 + max(0.0, bh)

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def build_cooccurrence_graph_from_coco(
    coco_json_path: str | Path,
    cat_id_to_idx: Dict[int, int],
    class_names: Sequence[str],
    overlap_iou: float = 0.30,
    max_composite_nodes: int = 16,
    min_pair_count: int = 3,
    include_background: bool = True,
    image_level_weight: float = 0.15,
) -> CooccurrenceGraphSpec:
    """Build directed co-occurrence graph and composite A+B nodes from COCO annotations."""
    coco = json.loads(Path(coco_json_path).read_text(encoding="utf-8"))
    num_classes = len(class_names)

    anns_by_img: Dict[int, List[Tuple[int, List[float]]]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        if ann.get("iscrowd", 0) != 0:
            continue
        cat_id = int(ann["category_id"])
        if cat_id not in cat_id_to_idx:
            continue
        bbox = [float(v) for v in ann["bbox"]]
        if bbox[2] <= 1.0 or bbox[3] <= 1.0:
            continue
        anns_by_img[int(ann["image_id"])].append((cat_id_to_idx[cat_id], bbox))

    disease_box_counts = np.zeros(num_classes, dtype=np.float64)
    img_disease_counts = np.zeros(num_classes, dtype=np.float64)
    overlap_directed = np.zeros((num_classes, num_classes), dtype=np.float64)
    img_cooccur = np.zeros((num_classes, num_classes), dtype=np.float64)
    pair_overlap_counts: Dict[Tuple[int, int], int] = defaultdict(int)

    for img_anns in anns_by_img.values():
        present_classes = set()
        for cls_idx, _ in img_anns:
            disease_box_counts[cls_idx] += 1.0
            present_classes.add(cls_idx)

        for c in present_classes:
            img_disease_counts[c] += 1.0
        present_list = sorted(present_classes)
        for i in range(len(present_list)):
            for j in range(i + 1, len(present_list)):
                a, b = present_list[i], present_list[j]
                img_cooccur[a, b] += 1.0
                img_cooccur[b, a] += 1.0

        n = len(img_anns)
        for i in range(n):
            c_i, box_i = img_anns[i]
            for j in range(i + 1, n):
                c_j, box_j = img_anns[j]
                if c_i == c_j:
                    continue
                if _box_iou_xywh(box_i, box_j) >= overlap_iou:
                    overlap_directed[c_i, c_j] += 1.0
                    overlap_directed[c_j, c_i] += 1.0
                    pair = (min(c_i, c_j), max(c_i, c_j))
                    pair_overlap_counts[pair] += 1

    ranked_pairs = sorted(
        [(pair, cnt) for pair, cnt in pair_overlap_counts.items() if cnt >= min_pair_count],
        key=lambda item: (-item[1], item[0]),
    )
    composite_pairs = [pair for pair, _ in ranked_pairs[: max(0, int(max_composite_nodes))]]
    pair_counts_str = {f"{a},{b}": int(cnt) for (a, b), cnt in ranked_pairs}

    bg_dim = 1 if include_background else 0
    comp_offset = num_classes + bg_dim
    num_nodes = comp_offset + len(composite_pairs)
    adj = np.eye(num_nodes, dtype=np.float64)

    # Directed conditional priors between disease nodes
    for a in range(num_classes):
        for b in range(num_classes):
            if a == b:
                continue
            spatial_p = overlap_directed[a, b] / max(1.0, disease_box_counts[a])
            img_p = img_cooccur[a, b] / max(1.0, img_disease_counts[a])
            weight = spatial_p + image_level_weight * img_p
            if weight > 0.0:
                adj[a, b] = weight

    # Bidirectional edges between disease nodes (A, B) and composite node C_AB
    for m, (a, b) in enumerate(composite_pairs):
        c_node = comp_offset + m
        adj[a, c_node] = 0.5
        adj[b, c_node] = 0.5
        adj[c_node, a] = 0.5
        adj[c_node, b] = 0.5

    # Row-normalize so each node's incoming neighborhood sums to 1.0
    row_sums = adj.sum(axis=1, keepdims=True)
    adj = np.divide(adj, np.maximum(row_sums, 1e-8))

    return CooccurrenceGraphSpec(
        num_classes=num_classes,
        class_names=list(class_names),
        include_background=include_background,
        composite_pairs=composite_pairs,
        adj_prior=adj.tolist(),
        pair_counts=pair_counts_str,
    )


class GraphAttentionBlock(nn.Module):
    """Residual GNN block mixing structural co-occurrence prior with learned attention."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"gnn_dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.mix_logit = nn.Parameter(torch.tensor(0.0))  # 0.5 blend between prior & learned attn
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, adj_prior: torch.Tensor) -> torch.Tensor:
        # x: (N, V, D), adj_prior: (V, V)
        bsz, num_nodes, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, num_nodes, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (N, H, V, Hd)

        attn_logits = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim**0.5)
        learned_attn = F.softmax(attn_logits, dim=-1)

        prior = adj_prior.view(1, 1, num_nodes, num_nodes).to(dtype=learned_attn.dtype)
        mix = torch.sigmoid(self.mix_logit)
        attn = (1.0 - mix) * prior + mix * learned_attn

        out = torch.matmul(self.drop(attn), v).transpose(1, 2).contiguous().view(bsz, num_nodes, self.dim)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class MultiPrototypeGraphBank(nn.Module):
    """Multi-prototype (5 morphologies/node) co-occurrence GraphBank with EMA updates.

    Nodes:
      - 0..C-1: individual diseases
      - C (optional): Background / healthy tissue
      - C+bg..V-1: composite co-occurring disease pairs (A+B)
    """

    def __init__(
        self,
        feat_dim: int,
        graph_spec: CooccurrenceGraphSpec,
        num_prototypes: int = 5,
        proj_dim: int = 256,
        gnn_dim: int = 128,
        num_heads: int = 4,
        gnn_layers: int = 2,
        ema_momentum: float = 0.99,
        proto_temp: float = 0.10,
        init_gate: float = 0.25,
        dropout: float = 0.20,
        max_delta: float = 3.0,
        standalone: bool = False,
    ) -> None:
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.graph_spec = graph_spec
        self.num_classes = graph_spec.num_classes
        self.include_background = graph_spec.include_background
        self.bg_index = graph_spec.bg_index
        self.composite_pairs = list(graph_spec.composite_pairs)
        self.composite_offset = graph_spec.composite_offset
        self.num_nodes = graph_spec.num_nodes
        self.num_prototypes = int(num_prototypes)
        self.proj_dim = int(proj_dim)
        self.gnn_dim = int(gnn_dim)
        self.ema_momentum = float(ema_momentum)
        self.proto_temp = float(proto_temp)
        self.max_delta = float(max_delta)
        self.standalone = bool(standalone)

        # Initialize orthogonalized morphology prototypes (updated via K-Means warm-start & no-grad EMA)
        init_protos = torch.empty(self.num_nodes, self.num_prototypes, self.proj_dim)
        for v in range(self.num_nodes):
            q, _ = torch.linalg.qr(torch.randn(self.proj_dim, self.num_prototypes))
            init_protos[v] = q.t()[: self.num_prototypes]
        self.register_buffer("prototypes", F.normalize(init_protos, dim=-1))
        self.register_buffer("proto_initialized", torch.zeros(self.num_nodes, dtype=torch.bool))
        self.register_buffer("adj_prior", torch.tensor(graph_spec.adj_prior, dtype=torch.float32))

        if self.composite_pairs:
            comp_t = torch.tensor(self.composite_pairs, dtype=torch.long)
        else:
            comp_t = torch.zeros((0, 2), dtype=torch.long)
        self.register_buffer("composite_pairs_tensor", comp_t)

        # Feature projection into normalized bank space
        self.proj_in = nn.Sequential(
            nn.Linear(self.feat_dim, self.proj_dim),
            nn.LayerNorm(self.proj_dim),
            nn.GELU(),
            nn.Linear(self.proj_dim, self.proj_dim),
        )

        # Node token builder + GNN message passing
        self.node_encoder = nn.Sequential(
            nn.Linear(self.proj_dim * 2 + 1, self.gnn_dim),
            nn.LayerNorm(self.gnn_dim),
            nn.GELU(),
        )
        self.node_pos_embed = nn.Parameter(torch.randn(1, self.num_nodes, self.gnn_dim) * 0.02)
        self.gnn_blocks = nn.ModuleList(
            [GraphAttentionBlock(self.gnn_dim, num_heads=num_heads, dropout=dropout) for _ in range(gnn_layers)]
        )
        self.node_readout = nn.Linear(self.gnn_dim, 1)
        if not self.standalone:
            nn.init.zeros_(self.node_readout.weight)
            nn.init.zeros_(self.node_readout.bias)

        # Residual per-disease fusion gate (safe additive logit correction for multi-label Sigmoid)
        self.gate = nn.Parameter(torch.full((self.num_classes,), float(init_gate)))

    @torch.no_grad()
    def warm_start_from_features(self, features_by_node: Dict[int, torch.Tensor], seed: int = 42) -> Dict[int, int]:
        """Initialize the K morphology prototypes per node via K-Means on pre-extracted RoI features."""
        from sklearn.cluster import KMeans

        was_training = self.training
        self.eval()
        device = self.prototypes.device
        counts: Dict[int, int] = {}

        for node_idx, raw_feats in features_by_node.items():
            if not (0 <= node_idx < self.num_nodes) or raw_feats.numel() == 0:
                continue
            feats = raw_feats.to(device=device, dtype=torch.float32)
            z = F.normalize(self.proj_in(feats), dim=-1)
            n_samples = int(z.size(0))
            counts[node_idx] = n_samples

            if n_samples >= self.num_prototypes:
                km = KMeans(n_clusters=self.num_prototypes, n_init=10, random_state=seed)
                km.fit(z.detach().cpu().numpy())
                centroids = torch.from_numpy(km.cluster_centers_).to(device=device, dtype=self.prototypes.dtype)
                centroids = F.normalize(centroids, dim=-1)
            else:
                gen = torch.Generator(device="cpu").manual_seed(seed + node_idx)
                base = z.detach().cpu()
                reps = [base[i % n_samples] for i in range(self.num_prototypes)]
                stacked = torch.stack(reps, dim=0)
                noise = torch.randn(stacked.shape, generator=gen) * 0.05
                centroids = F.normalize((stacked + noise).to(device=device, dtype=self.prototypes.dtype), dim=-1)

            self.prototypes[node_idx].copy_(centroids)
            self.proto_initialized[node_idx] = True

        if was_training:
            self.train()
        return counts

    def forward(
        self,
        h: torch.Tensor,
        base_logits: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Refine base YOLO logits (or predict standalone logits) with GraphBank message passing."""
        if h.size(0) == 0:
            empty_z = h.new_zeros((0, self.proj_dim))
            empty_ns = h.new_zeros((0, self.num_nodes))
            empty_ps = h.new_zeros((0, self.num_nodes, self.num_prototypes))
            empty_logits = (
                base_logits if base_logits is not None else h.new_zeros((0, self.num_classes))
            )
            empty_bg = h.new_zeros((0,)) if (self.include_background and self.bg_index is not None) else None
            return empty_logits, {
                "z": empty_z,
                "node_sims": empty_ns,
                "proto_sims": empty_ps,
                "proto_weights": empty_ps,
                "delta_logits": h.new_zeros((0, self.num_classes)),
                "bg_logit": empty_bg,
                "gate": self.gate,
            }

        z = F.normalize(self.proj_in(h), dim=-1)  # (N, D)
        protos = F.normalize(self.prototypes, dim=-1)  # (V, K, D)

        proto_sims = torch.einsum("nd,vkd->nvk", z, protos)  # (N, V, K)
        proto_weights = F.softmax(proto_sims / self.proto_temp, dim=-1)  # (N, V, K)
        matched_protos = torch.einsum("nvk,vkd->nvd", proto_weights, protos)  # (N, V, D)
        node_sims = (proto_sims * proto_weights).sum(dim=-1)  # (N, V)

        z_exp = z.unsqueeze(1).expand(-1, self.num_nodes, -1)
        node_inputs = torch.cat([z_exp, matched_protos, node_sims.unsqueeze(-1)], dim=-1)
        node_feats = self.node_encoder(node_inputs) + self.node_pos_embed

        for block in self.gnn_blocks:
            node_feats = block(node_feats, self.adj_prior)

        node_logits = self.node_readout(node_feats).squeeze(-1)  # (N, V)
        disease_logits = node_logits[:, : self.num_classes]
        bg_logit: Optional[torch.Tensor] = (
            node_logits[:, self.bg_index]
            if (self.include_background and self.bg_index is not None)
            else None
        )

        if self.standalone or base_logits is None:
            refined_logits = disease_logits
            delta_logits = disease_logits
        else:
            if bg_logit is not None:
                raw_delta = disease_logits - bg_logit.unsqueeze(-1)
            else:
                raw_delta = disease_logits
            delta_logits = self.max_delta * torch.tanh(raw_delta / self.max_delta)
            refined_logits = base_logits + self.gate.unsqueeze(0) * delta_logits

        return refined_logits, {
            "z": z,
            "node_sims": node_sims,
            "proto_sims": proto_sims,
            "proto_weights": proto_weights,
            "delta_logits": delta_logits,
            "bg_logit": bg_logit,
            "gate": self.gate,
        }

    def build_node_targets(self, targets: torch.Tensor) -> torch.Tensor:
        """Map multi-label disease targets (N, C) to all V graph nodes (diseases + bg + composites)."""
        n = targets.size(0)
        node_t = targets.new_zeros((n, self.num_nodes))
        node_t[:, : self.num_classes] = (targets > 0.5).to(node_t.dtype)

        if self.include_background and self.bg_index is not None:
            is_bg = (targets.sum(dim=-1) < 0.5).to(node_t.dtype)
            node_t[:, self.bg_index] = is_bg

        if self.composite_pairs_tensor.numel() > 0:
            a_idx = self.composite_pairs_tensor[:, 0]
            b_idx = self.composite_pairs_tensor[:, 1]
            both = ((targets[:, a_idx] > 0.5) & (targets[:, b_idx] > 0.5)).to(node_t.dtype)
            node_t[:, self.composite_offset :] = both

        return node_t

    @torch.no_grad()
    def update_ema(self, z: torch.Tensor, targets: torch.Tensor) -> None:
        """No-grad online K-Means (hard top-1) EMA update of the 5 morphology prototypes per active node."""
        if z.size(0) == 0:
            return
        z_det = F.normalize(z.detach(), dim=-1)
        node_targets = self.build_node_targets(targets)

        for v in range(self.num_nodes):
            mask = node_targets[:, v] > 0.5
            if not mask.any():
                continue
            z_pos = z_det[mask]  # (M, D)
            protos_v = F.normalize(self.prototypes[v], dim=-1)  # (K, D)
            sims = torch.matmul(z_pos, protos_v.t())  # (M, K)
            best_k = sims.argmax(dim=-1)  # (M,)

            was_init = bool(self.proto_initialized[v].item())
            for k in range(self.num_prototypes):
                k_mask = best_k == k
                if not k_mask.any():
                    continue
                centroid = F.normalize(z_pos[k_mask].mean(dim=0), dim=-1)
                if not was_init:
                    self.prototypes[v, k].copy_(centroid)
                else:
                    updated = self.ema_momentum * protos_v[k] + (1.0 - self.ema_momentum) * centroid
                    self.prototypes[v, k].copy_(F.normalize(updated, dim=-1))
            if not was_init:
                self.proto_initialized[v] = True

    def compute_losses(
        self,
        refined_logits: torch.Tensor,
        aux: Dict[str, Any],
        targets: torch.Tensor,
        contrastive_weight: float = 0.15,
        contrastive_temp: float = 0.10,
        diversity_weight: float = 0.02,
        focal_gamma: float = 1.5,
        delta_reg_weight: float = 0.01,
        bg_loss_weight: float = 0.0,
        pos_weight: Optional[torch.Tensor] = None,
        con_aux: Optional[Dict[str, torch.Tensor]] = None,
        con_targets: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute multi-label focal BCE + multi-positive prototype InfoNCE + diversity + bg/delta reg."""
        if refined_logits.size(0) == 0:
            zero = refined_logits.new_zeros(())
            return {
                "loss_total": zero,
                "loss_cls": zero,
                "loss_con": zero,
                "loss_div": zero,
                "loss_bg": zero,
            }

        targets_f = targets.to(dtype=refined_logits.dtype)

        # 1. Multi-label Focal BCE (supports simultaneous A and B labels without Softmax exclusion)
        bce = F.binary_cross_entropy_with_logits(
            refined_logits, targets_f, pos_weight=pos_weight, reduction="none"
        )
        probs = torch.sigmoid(refined_logits)
        pt = targets_f * probs + (1.0 - targets_f) * (1.0 - probs)
        focal_factor = (1.0 - pt).clamp(min=0.0, max=1.0) ** focal_gamma
        loss_cls = (focal_factor * bce).mean()

        # 2. Multi-positive Prototype Contrastive Loss (backprops into proj_in; prototypes are EMA buffers)
        c_aux = con_aux if con_aux is not None else aux
        c_targets = (con_targets if con_targets is not None else targets_f).to(dtype=refined_logits.dtype)
        node_targets = self.build_node_targets(c_targets)
        node_max_sim = c_aux["proto_sims"].max(dim=-1).values / contrastive_temp  # (N, V)

        pos_mask = node_targets > 0.5
        neg_mask = node_targets < 0.5
        valid_rows = pos_mask.any(dim=-1) & neg_mask.any(dim=-1)

        if valid_rows.any():
            logits_v = node_max_sim[valid_rows]
            pos_v = pos_mask[valid_rows]
            neg_v = neg_mask[valid_rows]

            logits_shift = logits_v - logits_v.max(dim=-1, keepdim=True).values.detach()
            exp_logits = torch.exp(logits_shift)
            neg_sum = (exp_logits * neg_v.to(exp_logits.dtype)).sum(dim=-1, keepdim=True)
            denom = exp_logits + neg_sum + 1e-8
            log_prob = logits_shift - torch.log(denom)
            loss_con = -(log_prob * pos_v.to(log_prob.dtype)).sum(dim=-1) / pos_v.sum(dim=-1).clamp_min(1)
            loss_con = loss_con.mean()
        else:
            loss_con = refined_logits.new_zeros(())

        # 3. Prototype usage diversity loss (prevents all samples collapsing onto 1 of 5 morphologies)
        if valid_rows.any():
            pw = c_aux["proto_weights"]  # (N, V, K)
            pos_pw = pw[pos_mask]  # (M_pos, K)
            if pos_pw.size(0) > 0:
                mean_usage = pos_pw.mean(dim=0).clamp_min(1e-6)
                uniform_target = torch.full_like(mean_usage, 1.0 / self.num_prototypes)
                loss_div = F.kl_div(mean_usage.log(), uniform_target, reduction="sum")
            else:
                loss_div = refined_logits.new_zeros(())
        else:
            loss_div = refined_logits.new_zeros(())

        bg_logit = aux.get("bg_logit")
        if bg_loss_weight > 0.0 and bg_logit is not None:
            is_bg = (targets_f.sum(dim=-1) < 0.5).to(dtype=refined_logits.dtype)
            loss_bg = F.binary_cross_entropy_with_logits(bg_logit, is_bg)
        else:
            loss_bg = refined_logits.new_zeros(())

        effective_delta_reg = 0.0 if self.standalone else float(delta_reg_weight)
        loss_reg = aux["delta_logits"].pow(2).mean()
        loss_total = (
            loss_cls
            + contrastive_weight * loss_con
            + diversity_weight * loss_div
            + bg_loss_weight * loss_bg
            + effective_delta_reg * loss_reg
        )
        return {
            "loss_total": loss_total,
            "loss_cls": loss_cls,
            "loss_con": loss_con,
            "loss_div": loss_div,
            "loss_bg": loss_bg,
        }
