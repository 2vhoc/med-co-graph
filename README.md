# Medical Multi-Prototype Co-occurrence Graph: Co-occurrence GraphBank & Two-Stage Multi-Label Medical Lesion Detection

[English](README.md) | [Tiếng Việt](README.vi.md)

**MedCoGraph** is a two-stage detection-and-refinement framework for multi-label medical lesion detection (chest X-rays, brain MRI, and bone fracture X-rays). Instead of forcing a single detector head to separate subtle and overlapping diseases with mutually exclusive classification, MedCoGraph combines high-recall **Cross-Family WBF** proposals with a **Multi-Prototype Co-occurrence GraphBank** (`5` morphology prototypes per node updated via EMA, plus composite co-occurrence nodes $C_{AB}$) and evaluates overlapping multi-disease lesions using four dedicated **Spatial Overlap Metrics** (`Overlap-Any/All @50/@95`).

---

## Key Contributions

1. **Cross-Family Proposal Fusion (`WBF`):** Fuses **YOLO26m** (anchor-free one-stage detector) and **Faster R-CNN ResNet50-FPN v2** (two-stage region detector) via multi-view Weighted Boxes Fusion (`val`/`test` multi-scale + HFlip TTA) to maximize lesion recall while keeping class-agnostic candidate coverage high.
2. **Multi-Prototype Co-occurrence GraphBank (`v1` & `no_bank` ablation):**
   - Each Stage-2 expert encodes a context-expanded lesion crop (`1.35x`), global image context, and an 8D anatomical geometry vector.
   - `MultiPrototypeGraphBank` stores **5 morphology prototypes per node** (individual diseases + `Background` + composite pairs $C_{AB}$), initialized via K-Means warm-start and updated online with no-grad EMA + multi-positive InfoNCE contrastive loss + structural/learned Graph Attention.
   - Fair ablation flag `--no-graph-bank` replaces `GraphBank` with `PlainClassifierHead` (`LayerNorm -> GELU -> Dropout -> Linear`) while keeping backbone, crops, proposals, losses, augmentation, HFlip TTA, and blend sweep identical (`+0.53M` params/expert, `<0.6%` overhead).
3. **GraphBank v2 (4 Targeted Upgrades):**
   - Direct supervision of composite nodes $C_{AB}$ (`loss_comp = FocalBCE(comp_logits, y_A * y_B)`) with learnable non-negative reverse decoding: $\text{logit}_A' = \text{logit}_A + \alpha_{AB} \cdot \mathrm{softplus}(\text{logit}_{C_{AB}})$.
   - Residual Dual-Branch output (`direct_logits + gamma_gnn * delta_GNN + gamma_proto * node_sims / tau`).
   - Intra-image **SpatialProposalGraphBlock** (`0.395M` params) for cross-region attention among overlapping/nearby proposals in the same image (strictly masked across images).
   - `P(C_AB)`-guided multi-label co-occurrence rescue (`--comp-rescue-thresh`).
4. **4 Spatial Overlap Cluster Metrics (`engine/overlap_metrics.py`):**
   - Measures multi-label overlapping lesion detection on GT connected components with pairwise `IoU >= τ` (`τ ∈ {0.50, 0.95}`) and `≥ 2` distinct classes: **`Overlap-Any@50`**, **`Overlap-All@50`**, **`Overlap-Any@95`**, **`Overlap-All@95`**.
   - Reported in two protocols: **Mode 1 (`Fixed θ = 0.25`)** and **Mode 2 (`Equal-FP FROC` averaged at `{0.5, 1.0, 2.0}` FP/image)** to prevent box-spamming inflation.

---

## Repository Structure

```text
.
├── models/
│   ├── graph_bank.py              # CooccurrenceGraphSpec & MultiPrototypeGraphBank (v1)
│   ├── crop_graph_classifier.py   # CropGraphClassifier + PlainClassifierHead (--no-graph-bank)
│   ├── graph_bank_v2.py           # Residual Dual-Branch + C_AB supervision & reverse decoding (v2)
│   ├── crop_graph_v2.py           # SpatialProposalGraphBlock + CropGraphClassifierV2
│   ├── yolo26_graph_detector.py   # Single-stage YOLO26 + GraphBank prototype
│   ├── network_bank.py            # Hierarchical Hybrid Network Bank (earlier prototype)
│   └── detector.py                # Faster R-CNN wrapper (earlier prototype)
├── engine/
│   ├── train_yolo26_baseline.py   # Stage-1A: YOLO26m training & COCO evaluation
│   ├── train_fasterrcnn_stage1.py # Stage-1B: Faster R-CNN R50-FPN v2 training & view export
│   ├── extract_proposals_wbf.py   # Cross-Family Weighted Boxes Fusion (WBF)
│   ├── train_crop_graph.py        # Stage-2 v1 & fair --no-graph-bank ablation + 3-expert blend
│   ├── train_crop_graph_v2.py     # Stage-2 GraphBank v2 + P(C_AB) rescue + v2 blend
│   ├── overlap_metrics.py         # Overlap-Any/All @50/@95 (Fixed@0.25 & Equal-FP FROC)
│   ├── coco_metrics.py            # COCO mAP, per-class AP, Precision/Recall/F1
│   ├── async_drive_sync.py        # Background Google Drive checkpoint/JSON syncing
│   ├── train_stage1.py            # Earlier Faster R-CNN + NetworkBank stage-1 runner
│   ├── train_stage2_grpo.py       # Earlier GRPO alignment runner
│   ├── evaluate.py                # Standalone COCO evaluator
│   └── run_two_stage_yolo26_graph.py
├── scripts/
│   ├── prepare_chestx_det10.py    # Prepare ChestX-Det10 (10 chest X-ray classes)
│   ├── prepare_br35h_brain_tumor.py # Prepare Br35H Brain Tumor MRI (1 class)
│   ├── prepare_bone_fracture.py   # Prepare BoneFractureYolo8 (7 classes)
│   ├── package_final_results.py   # Package Drive /final/ tree + summary/overlap JSONs
│   ├── render_all_figures.py      # Generate charts and comparison figures
│   ├── test_yolo26_graphbank.py   # GraphBank unit tests
│   └── verify_invariants.py       # Architecture invariant checks
├── data/
│   ├── dataset.py                 # CocoXrayDataset
│   └── coco_adapter.py            # COCO format helpers
├── configs/
│   ├── default.yaml
│   └── yolo26_graph.yaml
├── viz/                           # Architecture diagrams, sample images & report charts
├── report_medcograph.tex          # Full LaTeX academic report (PTIT)
└── requirements.txt
```

---

## Installation

Python `3.10+` with a CUDA GPU is recommended (all main experiments were trained on Google Colab NVIDIA L4 24GB).

```bash
pip install -r requirements.txt
# Additional packages required for the full MedCoGraph YOLO26 + timm + WBF pipeline:
pip install timm ultralytics ensemble-boxes albumentations kagglehub gdown thop
```

---

## Dataset Preparation

All preparation scripts export unified COCO (`annotations/{train,val,test}_coco.json`) and YOLO layouts under `<out_dir>`.

```bash
# 1. ChestX-Det10 (10 classes; train=2540, val=461, test=542)
python -m scripts.prepare_chestx_det10 \
  --zip /path/to/archive.zip \
  --out-dir /content/chestx_det10_data \
  --val-ratio 0.15 --seed 42

# 2. Br35H Brain Tumor (Kaggle: ahmedhamada0/brain-tumor-detection; 1 class)
python -m scripts.prepare_br35h_brain_tumor \
  --out-dir /content/br35h_data --seed 42

# 3. Bone Fracture Detection (Kaggle: pkdarabi/bone-fracture-detection-computer-vision-project; 7 classes)
python -m scripts.prepare_bone_fracture \
  --out-dir /content/bone_fracture_data --seed 42
```

---

## Training & Evaluation Pipeline

### Stage-1A (`1`): YOLO26m
```bash
python -m engine.train_yolo26_baseline \
  --data-root /content/bone_fracture_data \
  --output-dir /content/runs/stage1_yolo26m \
  --img-size 640 --epochs 100 --resume auto
```

### Stage-1B (`2`): Faster R-CNN R50-FPN v2
```bash
python -m engine.train_fasterrcnn_stage1 \
  --data-root /content/bone_fracture_data \
  --output-dir /content/runs/stage1_frcnn \
  --img-size 640 --epochs 20 --batch-size 4 --resume auto
```

### Cross-Family WBF (`3`)
Export per-view predictions from YOLO26m and Faster R-CNN, then fuse via WBF:
```bash
python -m engine.extract_proposals_wbf \
  --data-root /content/bone_fracture_data \
  --output-dir /content/runs/wbf_yolo26_frcnn \
  --fuse-val-jsons /path/to/yolo_val_orig.json /path/to/yolo_val_hflip.json /path/to/frcnn_val_orig.json /path/to/frcnn_val_hflip.json \
  --fuse-test-jsons /path/to/yolo_test_orig.json /path/to/yolo_test_hflip.json /path/to/frcnn_test_orig.json /path/to/frcnn_test_hflip.json \
  --fuse-train-jsons /path/to/yolo_train_orig.json /path/to/frcnn_train_orig.json \
  --wbf-iou 0.55
```

### Stage-2 (`6` & `8`): GraphBank v1 vs Fair `no_bank` Ablation
Train the 3 diverse experts (`convnext_base.fb_in22k_ft_in1k_384` at `320px`, `swin_base_patch4_window7_224.ms_in22k_ft_in1k` at `224px`, `vit_base_patch16_clip_224.openai_ft_in12k_in1k` at `224px`). Add `--no-graph-bank` for the fair ablation baseline:
```bash
# Example: CLIP ViT-Base 224 + GraphBank (remove --no-graph-bank for bank, add it for no_bank)
python -m engine.train_crop_graph \
  --backbone vit_base_patch16_clip_224.openai_ft_in12k_in1k \
  --data-root /content/chestx_det10_data \
  --proposals-dir /content/runs/chestx_wbf \
  --output-dir /content/runs/stage2_vit_clip_224 \
  --epochs 12 --patience 4 --batch-size 8 \
  --crop-size 224 --global-size 224 --crop-chunk-size 64 \
  --focal-gamma 1.25 --bg-loss-weight 0.40 \
  --grad-checkpoint --eval-hflip-tta --resume auto

# Blend 3 finished experts (val-selected weights)
python -m engine.train_crop_graph \
  --data-root /content/chestx_det10_data \
  --blend-dirs /content/runs/stage2_convnext_base_320 /content/runs/stage2_swin_base_224 /content/runs/stage2_vit_clip_224 \
  --blend-weights 0.45 0.50 0.05 \
  --output-dir /content/runs/final_blend
```

### Stage-2 GraphBank v2 (Experimental)
```bash
python -m engine.train_crop_graph_v2 \
  --backbone vit_base_patch16_clip_224.openai_ft_in12k_in1k \
  --data-root /content/chestx_det10_data \
  --proposals-dir /content/runs/chestx_wbf \
  --output-dir /content/runs/v2_vit_clip_224 \
  --epochs 12 --patience 4 --batch-size 8 \
  --comp-loss-weight 0.50 --comp-pos-weight 2.0 \
  --eval-hflip-tta --resume auto
```

### 4 Spatial Overlap Metrics & Packaging
```bash
python -m engine.overlap_metrics \
  --gt /content/chestx_det10_data/annotations/test_coco.json \
  --preds YOLO26m=/path/to/yolo_test.json MedCoGraph=/path/to/blend_test.json \
  --out /content/overlap_metrics.json

python -m scripts.package_final_results \
  --drive-root /content/drive/MyDrive \
  --out-root /content/drive/MyDrive/final
```

---

## Benchmark Results

### Unified 5-Group / 7-Config Ablation Across 3 Datasets (Test Split)

Model legend: `1` = YOLO26m · `2` = Faster R-CNN R50-FPN v2 · `3` = Cross-Family WBF · `6` = WBF + CLIP ViT-Base 224 · `8` = WBF + 3-Expert Blend (ConvNeXt-Base 320 + Swin-Base 224 + CLIP ViT-Base 224).

| Dataset | Config | Val mAP@0.5 | Val mAP@0.5:0.95 | Test mAP@0.5 | Test mAP@0.5:0.95 | Test P / R / F1 (%) |
|---|---|---:|---:|---:|---:|---:|
| **ChestX-Det10** *(10 classes)* | `1` | 42.01 | 20.51 | 36.96 | 16.87 | 57.76 / 41.60 / 48.37 |
| | `2` | 35.23 | 14.37 | 31.37 | 13.85 | 39.82 / 44.24 / 41.91 |
| | `3` | 45.93 | 22.17 | 39.87 | 18.79 | 54.67 / 44.85 / 49.27 |
| | `6/no_bank` | 46.51 | 22.43 | 40.81 | 19.12 | 52.06 / 47.97 / 49.93 |
| | `6/bank` | 46.47 | 22.46 | 40.11 | 18.78 | 53.45 / 46.14 / 49.53 |
| | `8/no_bank` *(0.60/0.40)* | 49.69 | 23.45 | 43.53 | 20.74 | 48.86 / 55.28 / 51.88 |
| | **`8/bank`** *(0.45/0.50/0.05)* | **49.73** | **23.52** | **43.92** | **20.93** | 50.65 / 53.05 / 51.82 |
| **Br35H Brain Tumor** *(1 class)* | `1` | 96.00 | 74.94 | 89.62 | 65.58 | 93.91 / 85.04 / 89.26 |
| | `2` | 97.38 | 73.05 | 93.71 | 66.12 | 79.19 / 92.91 / 85.51 |
| | `3` | 97.83 | 75.50 | 94.16 | 66.98 | 90.08 / 92.91 / 91.47 |
| | `6/no_bank` | 97.87 | 75.49 | 94.33 | **67.26** | 90.08 / 92.91 / 91.47 |
| | `6/bank` | 97.93 | 75.25 | 94.35 | 66.64 | 82.31 / 95.28 / 88.32 |
| | `8/no_bank` *(0.45/0.55)* | 97.93 | 75.28 | 94.40 | 67.16 | 90.08 / 92.91 / 91.47 |
| | **`8/bank`** *(0.34/0.33/0.33)* | **97.95** | 75.35 | **94.50** | 67.12 | 86.13 / 92.91 / 89.39 |
| **Bone Fracture** *(7 classes)*\* | `1` | 25.53 | 8.26 | 20.44 | 6.21 | 41.86 / 18.75 / 25.90 |
| | `2` | 27.05 | 9.15 | 17.23 | 6.78 | 15.76 / 27.08 / 19.92 |
| | `3` | 28.79 | 9.34 | 18.99 | 6.46 | 28.79 / 19.79 / 23.46 |
| | `6/no_bank` | 33.86 | 11.05 | 24.68 | 7.82 | 33.73 / 29.17 / 31.28 |
| | `6/bank` | 33.82 | 10.96 | 23.30 | 7.29 | 35.48 / 22.92 / 27.85 |
| | `8/no_bank` *(0.42/0.43/0.15)* | **35.74** | 11.38 | 25.80 | 8.18 | 36.14 / 31.25 / 33.52 |
| | **`8/bank`** *(0.50/0.25/0.25)* | 35.51 | **11.79** | **26.97** | **8.77** | 38.10 / 25.00 / 30.19 |

\* *Note: In the official `BoneFractureYolo8` split, `humerus fracture` has `3` train boxes and `0` GT boxes in both Val and Test (theoretical max 7-class mAP is `85.71%`).*

### Spatial Overlap Metrics on `ChestX-Det10` Test (`M_50 = 121`, `M_95 = 76`)

| Config | Fixed `θ=0.25` FP/img | Any@50 | All@50 | Any@95 | All@95 | EqFP-Mean Any@50 | All@50 | Any@95 | All@95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` (YOLO26m) | 0.8284 | 84.30 | 48.76 | 85.53 | 40.79 | 85.68 | 53.99 | 86.84 | 46.49 |
| `2` (Faster R-CNN) | 1.8210 | 86.78 | 38.84 | 82.89 | 21.05 | 80.99 | 26.17 | 77.63 | 13.16 |
| `3` (WBF) | 1.0129 | 88.43 | 52.89 | 84.21 | 38.16 | 86.78 | 49.31 | 82.02 | 36.40 |
| `6/no_bank` (v1 CLIP) | 1.2030 | 91.74 | 57.02 | 88.16 | 44.74 | 88.43 | 52.07 | 85.09 | 39.47 |
| `6/bank` (v1 CLIP + GB) | 1.0941 | 90.91 | 54.55 | 88.16 | 42.11 | 88.15 | 50.41 | 84.21 | 37.28 |
| `8/no_bank` (v1 Blend) | 1.5756 | **94.21** | **65.29** | **92.11** | **55.26** | **92.01** | 59.23 | **89.91** | **50.44** |
| `8/bank` (v1 Blend) | 1.4077 | 93.39 | 62.81 | 90.79 | 51.32 | 90.63 | **59.50** | 87.28 | 47.37 |

### GraphBank v2 Highlights (`ChestX-Det10`)
- Single-expert **`6/bank` (v2 CLIP + GBv2)** at `bs=8, lr_backbone=5e-5` improved Test `mAP@0.5` from `40.11 → 41.07` (`+0.96`), `Fixed@0.25 All@50` from `54.55 → 59.50` (`+4.95`), and `All@95` from `42.11 → 47.37` (`+5.26`).
- All 3 individual v2 `bank` experts outperformed their `no_bank` counterparts on Test `mAP@0.5` (`CLIP: 41.07 vs 40.63`, `Swin: 43.14 vs 42.94`, `ConvNeXt: 42.58 vs 42.33`).
- `8/no_bank` (v2) broke `50%` on Val (`50.31%`), while `8/bank` (v2) reached the highest Test Precision (`52.30%`) and F1 (`52.37%`). *(Higher `comp_pos_weight` than `2.0` is recommended for future v2.1 runs since `p_comp` averaged `0.022–0.024`.)*

*(Both `Br35H Brain Tumor` and `Bone Fracture` have `M_50 = 0, M_95 = 0` overlapping cross-class GT clusters.)*

---

## Pretrained Checkpoints

Large `.pt` checkpoints are excluded from Git via `.gitignore` (`*.pt`, `*.pth`) and stored on Google Drive:
- **Complete 3-dataset ablation (`1`, `2`, `3`, `6/{bank,no_bank}`, `8/{bank,no_bank}`):** `<ADD_GOOGLE_DRIVE_OR_HF_LINK_HERE>` (`/MyDrive/final/`)
- **GraphBank v2 (`ChestX-Det10`):** `<ADD_GOOGLE_DRIVE_OR_HF_LINK_HERE>` (`/MyDrive/graphbank_v2/data1_chestx_det10/`)

---

## Quick Verification (CPU Smoke Tests)

```bash
python -m scripts.test_yolo26_graphbank
python -m scripts.verify_invariants
```

---

## Authors & Academic Context

**Posts and Telecommunications Institute of Technology (PTIT) — Faculty of Information Technology (Hanoi, 2026)**
- **Advisor:** Dr. Nguyen Xuan Duc (TS. Nguyễn Xuân Đức)
- **Authors:**
  - Vu Van Hoc (`B23DCKH048`) — Method design (`MedCoGraph`, `GraphBank v1/v2`, `Overlap` metrics)
  - La Quang Hop (`B23DCKH050`) — `YOLO26m` experiments
  - Pham Ngoc Hoang (`B23DCKH046`) — `Faster R-CNN` training & evaluation
  - Nguyen Quang Hao (`B23DCKH036`) — `ConvNeXt-Base` training & evaluation

Full report source: [report_medcograph.tex](report_medcograph.tex).
