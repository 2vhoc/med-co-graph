# MedCoGraph: Đồ thị Đồng xuất hiện & Kiến trúc Hai giai đoạn cho Phát hiện Tổn thương Y tế Đa nhãn

[English](README.md) | [Tiếng Việt](README.vi.md)

**MedCoGraph** là kiến trúc hai giai đoạn (Detection → Refinement) cho bài toán phát hiện tổn thương y tế đa nhãn (X-quang ngực, MRI u não và X-quang gãy xương). Thay vì ép một đầu phân loại đơn tách biệt các bệnh khó và chồng lấn không gian, MedCoGraph kết hợp đề xuất vùng có độ bao phủ cao từ **Cross-Family WBF** với **Multi-Prototype Co-occurrence GraphBank** (`5` vector hình thái mỗi node cập nhật trượt EMA cùng các node ghép đồng xuất hiện $C_{AB}$), đồng thời đề xuất **4 metric Spatial Overlap** (`Overlap-Any/All @50/@95`) để đánh giá chính xác khả năng bắt các cụm bệnh chồng lấn.

---

## Đóng góp chính

1. **Hợp nhất đề xuất khác họ kiến trúc (`WBF`):** Kết hợp **YOLO26m** (one-stage anchor-free) và **Faster R-CNN ResNet50-FPN v2** (two-stage region detector) bằng Weighted Boxes Fusion đa góc nhìn (multi-scale + HFlip TTA) nhằm tối đa hóa độ phủ vùng tổn thương (`class-agnostic recall`).
2. **Multi-Prototype Co-occurrence GraphBank (`v1` & đối chứng `no_bank`):**
   - Mỗi expert Stage-2 mã hóa vùng bệnh mở rộng ngữ cảnh (`1.35x`), ảnh toàn cục (global context) và vector hình học giải phẫu 8 chiều.
   - `MultiPrototypeGraphBank` lưu **5 vector hình thái cho mỗi node** (từng bệnh đơn + `Background` + node ghép $C_{AB}$), khởi tạo bằng K-Means warm-start và cập nhật không gradient qua EMA kết hợp multi-positive InfoNCE + Graph Attention.
   - Cờ `--no-graph-bank` thay `GraphBank` bằng `PlainClassifierHead` (`LayerNorm -> GELU -> Dropout -> Linear`) nhưng giữ nguyên 100% backbone, crop, WBF proposals, loss, augmentation, HFlip TTA và blend sweep để đối chứng công bằng (chi phí GraphBank chỉ **`+0.53M` params/expert**, `<0.6%`).
3. **GraphBank v2 (4 nâng cấp):**
   - Supervise trực tiếp node ghép $C_{AB}$ (`loss_comp = FocalBCE(comp_logits, y_A * y_B)`) và giải mã ngược về bệnh đơn: $\text{logit}_A' = \text{logit}_A + \alpha_{AB} \cdot \mathrm{softplus}(\text{logit}_{C_{AB}})$.
   - Residual Dual-Branch (`direct_logits + gamma_gnn * delta_GNN + gamma_proto * node_sims / tau`).
   - **SpatialProposalGraphBlock** (`0.395M` params) nối các proposal chồng lấn/kề nhau trong cùng một ảnh (mask tuyệt đối giữa các ảnh khác nhau).
   - Cơ chế cứu nhãn đồng xuất hiện bằng trực tiếp xác suất `P(C_AB)` (`--comp-rescue-thresh`).
4. **4 Metric Spatial Overlap (`engine/overlap_metrics.py`):**
   - Tính trên các thành phần liên thông Ground Truth có `IoU >= τ` (`τ ∈ {0.50, 0.95}`) và chứa `≥ 2` lớp bệnh khác nhau: **`Overlap-Any@50`**, **`Overlap-All@50`**, **`Overlap-Any@95`**, **`Overlap-All@95`**.
   - Báo cáo song song 2 chế độ: **Chế độ 1 (`Fixed θ = 0.25`)** và **Chế độ 2 (`Equal-FP FROC` trung bình tại `{0.5, 1.0, 2.0}` FP/ảnh)** để tránh gian lận Recall bằng cách hạ ngưỡng sinh box rác.

---

## Cấu trúc mã nguồn

```text
.
├── models/
│   ├── graph_bank.py              # CooccurrenceGraphSpec & MultiPrototypeGraphBank (v1)
│   ├── crop_graph_classifier.py   # CropGraphClassifier + PlainClassifierHead (--no-graph-bank)
│   ├── graph_bank_v2.py           # Residual Dual-Branch + supervise C_AB & giải mã ngược (v2)
│   ├── crop_graph_v2.py           # SpatialProposalGraphBlock + CropGraphClassifierV2
│   ├── yolo26_graph_detector.py   # Thử nghiệm YOLO26 + GraphBank 1 giai đoạn
│   ├── network_bank.py            # Hierarchical Hybrid Network Bank (bản thử trước)
│   └── detector.py                # Wrapper Faster R-CNN (bản thử trước)
├── engine/
│   ├── train_yolo26_baseline.py   # Stage-1A: huấn luyện YOLO26m & đánh giá COCO
│   ├── train_fasterrcnn_stage1.py # Stage-1B: huấn luyện Faster R-CNN R50-FPN v2 & xuất views
│   ├── extract_proposals_wbf.py   # Hợp nhất Cross-Family WBF
│   ├── train_crop_graph.py        # Stage-2 v1 & ablation --no-graph-bank + blend 3 expert
│   ├── train_crop_graph_v2.py     # Stage-2 GraphBank v2 + P(C_AB) rescue + blend v2
│   ├── overlap_metrics.py         # 4 metric Overlap (Fixed@0.25 & Equal-FP FROC)
│   ├── coco_metrics.py            # mAP@0.5, mAP@0.5:0.95, AP từng lớp, P/R/F1
│   ├── async_drive_sync.py        # Đồng bộ nền checkpoint/JSON lên Google Drive
│   ├── train_stage1.py            # Runner Faster R-CNN + NetworkBank (bản cũ)
│   ├── train_stage2_grpo.py       # Runner GRPO alignment (bản cũ)
│   ├── evaluate.py                # Đánh giá COCO độc lập
│   └── run_two_stage_yolo26_graph.py
├── scripts/
│   ├── prepare_chestx_det10.py    # Chuẩn bị ChestX-Det10 (10 lớp X-quang ngực)
│   ├── prepare_br35h_brain_tumor.py # Chuẩn bị Br35H Brain Tumor MRI (1 lớp)
│   ├── prepare_bone_fracture.py   # Chuẩn bị BoneFractureYolo8 (7 lớp gãy xương)
│   ├── package_final_results.py   # Đóng gói cây thư mục /final/ + summary/overlap JSON
│   ├── render_all_figures.py      # Vẽ biểu đồ & hình minh họa báo cáo
│   ├── test_yolo26_graphbank.py   # Unit test GraphBank
│   └── verify_invariants.py       # Kiểm thử bất biến kiến trúc
├── data/
│   ├── dataset.py                 # CocoXrayDataset
│   └── coco_adapter.py            # Tiện ích chuyển đổi định dạng COCO
├── configs/
│   ├── default.yaml
│   └── yolo26_graph.yaml
├── viz/                           # Sơ đồ kiến trúc, ảnh mẫu & biểu đồ thực nghiệm
├── report_medcograph.tex          # Báo cáo học thuật LaTeX đầy đủ (PTIT)
└── requirements.txt
```

---

## Cài đặt

Khuyến nghị Python `3.10+` và GPU CUDA (toàn bộ thực nghiệm chính chạy trên Google Colab NVIDIA L4 24GB).

```bash
pip install -r requirements.txt
# Các thư viện bổ sung cho pipeline đầy đủ MedCoGraph (YOLO26 + timm + WBF):
pip install timm ultralytics ensemble-boxes albumentations kagglehub gdown thop
```

---

## Chuẩn bị dữ liệu

Các script chuẩn hóa đều xuất ra định dạng thống nhất COCO (`annotations/{train,val,test}_coco.json`) và YOLO trong `<out_dir>`.

```bash
# 1. ChestX-Det10 (10 lớp; train=2540, val=461, test=542)
python -m scripts.prepare_chestx_det10 \
  --zip /path/to/archive.zip \
  --out-dir /content/chestx_det10_data \
  --val-ratio 0.15 --seed 42

# 2. Br35H Brain Tumor (Kaggle: ahmedhamada0/brain-tumor-detection; 1 lớp)
python -m scripts.prepare_br35h_brain_tumor \
  --out-dir /content/br35h_data --seed 42

# 3. Bone Fracture Detection (Kaggle: pkdarabi/bone-fracture-detection-computer-vision-project; 7 lớp)
python -m scripts.prepare_bone_fracture \
  --out-dir /content/bone_fracture_data --seed 42
```

---

## Hướng dẫn huấn luyện & đánh giá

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

### Hợp nhất Cross-Family WBF (`3`)
```bash
python -m engine.extract_proposals_wbf \
  --data-root /content/bone_fracture_data \
  --output-dir /content/runs/wbf_yolo26_frcnn \
  --fuse-val-jsons /path/to/yolo_val_orig.json /path/to/yolo_val_hflip.json /path/to/frcnn_val_orig.json /path/to/frcnn_val_hflip.json \
  --fuse-test-jsons /path/to/yolo_test_orig.json /path/to/yolo_test_hflip.json /path/to/frcnn_test_orig.json /path/to/frcnn_test_hflip.json \
  --fuse-train-jsons /path/to/yolo_train_orig.json /path/to/frcnn_train_orig.json \
  --wbf-iou 0.55
```

### Stage-2 (`6` & `8`): GraphBank v1 và đối chứng `no_bank`
Huấn luyện 3 expert (`convnext_base.fb_in22k_ft_in1k_384` `320px`, `swin_base_patch4_window7_224.ms_in22k_ft_in1k` `224px`, `vit_base_patch16_clip_224.openai_ft_in12k_in1k` `224px`). Thêm cờ `--no-graph-bank` để chạy nhánh đối chứng không có GraphBank:
```bash
# Ví dụ: CLIP ViT-Base 224 + GraphBank (thêm --no-graph-bank cho bản đối chứng)
python -m engine.train_crop_graph \
  --backbone vit_base_patch16_clip_224.openai_ft_in12k_in1k \
  --data-root /content/chestx_det10_data \
  --proposals-dir /content/runs/chestx_wbf \
  --output-dir /content/runs/stage2_vit_clip_224 \
  --epochs 12 --patience 4 --batch-size 8 \
  --crop-size 224 --global-size 224 --crop-chunk-size 64 \
  --focal-gamma 1.25 --bg-loss-weight 0.40 \
  --grad-checkpoint --eval-hflip-tta --resume auto

# Blend 3 expert đã train xong
python -m engine.train_crop_graph \
  --data-root /content/chestx_det10_data \
  --blend-dirs /content/runs/stage2_convnext_base_320 /content/runs/stage2_swin_base_224 /content/runs/stage2_vit_clip_224 \
  --blend-weights 0.45 0.50 0.05 \
  --output-dir /content/runs/final_blend
```

### Stage-2 GraphBank v2 (Thử nghiệm)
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

### Tính 4 Metric Overlap & Đóng gói kết quả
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

## Kết quả thực nghiệm

### Bảng so sánh 5 nhóm / 7 cấu hình trên cả 3 bộ dữ liệu

Quy ước: `1` = YOLO26m · `2` = Faster R-CNN R50-FPN v2 · `3` = Cross-Family WBF · `6` = WBF + CLIP ViT-Base 224 · `8` = WBF + Blend 3 expert (ConvNeXt-Base 320 + Swin-Base 224 + CLIP ViT-Base 224).

| Bộ dữ liệu | Cấu hình | Val mAP@0.5 | Val mAP@0.5:0.95 | Test mAP@0.5 | Test mAP@0.5:0.95 | Test P / R / F1 (%) |
|---|---|---:|---:|---:|---:|---:|
| **ChestX-Det10** *(10 lớp)* | `1` | 42.01 | 20.51 | 36.96 | 16.87 | 57.76 / 41.60 / 48.37 |
| | `2` | 35.23 | 14.37 | 31.37 | 13.85 | 39.82 / 44.24 / 41.91 |
| | `3` | 45.93 | 22.17 | 39.87 | 18.79 | 54.67 / 44.85 / 49.27 |
| | `6/no_bank` | 46.51 | 22.43 | 40.81 | 19.12 | 52.06 / 47.97 / 49.93 |
| | `6/bank` | 46.47 | 22.46 | 40.11 | 18.78 | 53.45 / 46.14 / 49.53 |
| | `8/no_bank` *(0.60/0.40)* | 49.69 | 23.45 | 43.53 | 20.74 | 48.86 / 55.28 / 51.88 |
| | **`8/bank`** *(0.45/0.50/0.05)* | **49.73** | **23.52** | **43.92** | **20.93** | 50.65 / 53.05 / 51.82 |
| **Br35H Brain Tumor** *(1 lớp)* | `1` | 96.00 | 74.94 | 89.62 | 65.58 | 93.91 / 85.04 / 89.26 |
| | `2` | 97.38 | 73.05 | 93.71 | 66.12 | 79.19 / 92.91 / 85.51 |
| | `3` | 97.83 | 75.50 | 94.16 | 66.98 | 90.08 / 92.91 / 91.47 |
| | `6/no_bank` | 97.87 | 75.49 | 94.33 | **67.26** | 90.08 / 92.91 / 91.47 |
| | `6/bank` | 97.93 | 75.25 | 94.35 | 66.64 | 82.31 / 95.28 / 88.32 |
| | `8/no_bank` *(0.45/0.55)* | 97.93 | 75.28 | 94.40 | 67.16 | 90.08 / 92.91 / 91.47 |
| | **`8/bank`** *(0.34/0.33/0.33)* | **97.95** | 75.35 | **94.50** | 67.12 | 86.13 / 92.91 / 89.39 |
| **Bone Fracture** *(7 lớp)*\* | `1` | 25.53 | 8.26 | 20.44 | 6.21 | 41.86 / 18.75 / 25.90 |
| | `2` | 27.05 | 9.15 | 17.23 | 6.78 | 15.76 / 27.08 / 19.92 |
| | `3` | 28.79 | 9.34 | 18.99 | 6.46 | 28.79 / 19.79 / 23.46 |
| | `6/no_bank` | 33.86 | 11.05 | 24.68 | 7.82 | 33.73 / 29.17 / 31.28 |
| | `6/bank` | 33.82 | 10.96 | 23.30 | 7.29 | 35.48 / 22.92 / 27.85 |
| | `8/no_bank` *(0.42/0.43/0.15)* | **35.74** | 11.38 | 25.80 | 8.18 | 36.14 / 31.25 / 33.52 |
| | **`8/bank`** *(0.50/0.25/0.25)* | 35.51 | **11.79** | **26.97** | **8.77** | 38.10 / 25.00 / 30.19 |

\* *Lưu ý: Trong split gốc của `BoneFractureYolo8`, lớp `humerus fracture` chỉ có `3` nhãn ở Train và `0` nhãn ở Val/Test (trần lý thuyết trung bình 7 lớp là `85.71%`).*

### 4 Metric Overlap trên `ChestX-Det10` Test (`M_50 = 121`, `M_95 = 76`)

| Cấu hình | Fixed `θ=0.25` FP/ảnh | Any@50 | All@50 | Any@95 | All@95 | EqFP-Mean Any@50 | All@50 | Any@95 | All@95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` (YOLO26m) | 0.8284 | 84.30 | 48.76 | 85.53 | 40.79 | 85.68 | 53.99 | 86.84 | 46.49 |
| `2` (Faster R-CNN) | 1.8210 | 86.78 | 38.84 | 82.89 | 21.05 | 80.99 | 26.17 | 77.63 | 13.16 |
| `3` (WBF) | 1.0129 | 88.43 | 52.89 | 84.21 | 38.16 | 86.78 | 49.31 | 82.02 | 36.40 |
| `6/no_bank` (v1 CLIP) | 1.2030 | 91.74 | 57.02 | 88.16 | 44.74 | 88.43 | 52.07 | 85.09 | 39.47 |
| `6/bank` (v1 CLIP + GB) | 1.0941 | 90.91 | 54.55 | 88.16 | 42.11 | 88.15 | 50.41 | 84.21 | 37.28 |
| `8/no_bank` (v1 Blend) | 1.5756 | **94.21** | **65.29** | **92.11** | **55.26** | **92.01** | 59.23 | **89.91** | **50.44** |
| `8/bank` (v1 Blend) | 1.4077 | 93.39 | 62.81 | 90.79 | 51.32 | 90.63 | **59.50** | 87.28 | 47.37 |

### Điểm nổi bật của GraphBank v2 (`ChestX-Det10`)
- Nhánh **`6/bank` (v2 CLIP + GBv2)** ở `bs=8, lr_backbone=5e-5` tăng mạnh Test `mAP@0.5` (`40.11 → 41.07`, **+0.96**), `Fixed@0.25 All@50` (`54.55 → 59.50`, **+4.95**) và `All@95` (`42.11 → 47.37`, **+5.26**).
- Cả **3/3 expert v2 `bank`** đều vượt `no_bank` trên Test `mAP@0.5` (`CLIP: 41.07 vs 40.63`, `Swin: 43.14 vs 42.94`, `ConvNeXt: 42.58 vs 42.33`).
- `8/no_bank` (v2) vượt ngưỡng `50%` trên Val (`50.31%`), trong khi `8/bank` (v2) đạt Precision Test (`52.30%`) và F1 Test (`52.37%`) cao nhất. *(Nên tăng `comp_pos_weight` lên cao hơn `2.0` nếu chạy bản v2.1 do `p_comp` trung bình hiện chỉ ở mức `0.022–0.024`.)*

*(Cả hai bộ `Br35H Brain Tumor` và `Bone Fracture` đều có `M_50 = 0, M_95 = 0` cụm GT chồng lấn khác lớp.)*

---

## Trọng số Pretrained (.pt)

Các file trọng số `.pt` nặng đã được loại khỏi Git qua `.gitignore` (`*.pt`, `*.pth`) và lưu trên Google Drive:
- **Bản đầy đủ 3 bộ dữ liệu (`1`, `2`, `3`, `6/{bank,no_bank}`, `8/{bank,no_bank}`):** `<THÊM_LINK_GOOGLE_DRIVE_HOẶC_HF_TẠI_ĐÂY>` (`/MyDrive/final/`)
- **Bản thử nghiệm GraphBank v2 (`ChestX-Det10`):** `<THÊM_LINK_GOOGLE_DRIVE_HOẶC_HF_TẠI_ĐÂY>` (`/MyDrive/graphbank_v2/data1_chestx_det10/`)

---

## Kiểm thử nhanh (Unit Test trên CPU)

```bash
python -m scripts.test_yolo26_graphbank
python -m scripts.verify_invariants
```

---

## Tác giả & Bối cảnh học thuật

**Học viện Công nghệ Bưu chính Viễn thông (PTIT) — Khoa Công nghệ Thông tin (Hà Nội, 2026)**
- **Giảng viên hướng dẫn:** TS. Nguyễn Xuân Đức
- **Nhóm sinh viên thực hiện:**
  - Vũ Văn Học (`B23DCKH048`) — Cải tiến mô hình (`MedCoGraph`, `GraphBank v1/v2` và bộ độ đo `Overlap`)
  - Lã Quang Hợp (`B23DCKH050`) — Nghiên cứu & chạy thực nghiệm `YOLO26m`
  - Phạm Ngọc Hoàng (`B23DCKH046`) — Huấn luyện & đánh giá `Faster R-CNN`
  - Nguyễn Quang Hảo (`B23DCKH036`) — Huấn luyện & đánh giá backbone `ConvNeXt-Base`

Mã nguồn báo cáo đầy đủ: [report_medcograph.tex](report_medcograph.tex).
