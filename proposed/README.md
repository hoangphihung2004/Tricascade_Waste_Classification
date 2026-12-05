# TriCascade Waste Classification — Proposed MobileViT (`proposed/`)

Nhánh `mobilevit_proposed` cho lộ trình cải tiến kiến trúc tuần tự trên **chuẩn Baseline CE nguyên bản** (`image_size=124`, `batch_size=32`, `epochs=100`, `AdamW lr=1e-4, wd=1e-4`, `CrossEntropyLoss`, `EarlyStopping monitor="loss" patience=15`, `seed=42`) với ràng buộc cứng **`GFLOPs (2×) ≤ 0.51`** (nhẹ hơn `MobileViT-XXS 224 = 0.51 GFLOPs`).

## Key Design

* **100% Config-Driven (giống hệt `baselines/`):** Mọi tham số (`model.backbone`, `selected_folds`, `epochs`, `batch_size`, `image_size`, HF upload) đều chỉnh trực tiếp trong `config/train_config.json` và `config/artifact_upload_config.json` — không truyền cờ dòng lệnh.
* **`Align96-TriCueStem` (`3×124×124 → 16×96×96`, chỉ sửa duy nhất Stem, `stages[0..4]` giữ nguyên 100%):**
  * Căn chẵn tuyệt đối mọi tầng (`96 → 48 → 24 → 12 → 6`, chia hết cho `32`, triệt tiêu nội suy làm mờ `31→32`), chỉ tốn **`~0.42 GFLOPs`** (nhẹ hơn `E1` 35%, chừa `~0.09 GFLOPs` cho Bước B `LSConv + Hybrid Linear Attention`).
  * 3 đường độc lập dùng 100% `BatchNorm2d + SiLU` của MobileViT (không dùng hệ số `α`), gộp bằng `Concat(48) → Conv 1×1 (48→16) → BN → SiLU`:
    1. `Orig Conv 3×3 (s=1, 124²) → BN → SiLU → AdaptiveAvgPool2d(96)` *(100% pretrained)*
    2. `AdaptiveMaxPool2d(96) → Conv 1×1 (3→16) → BN → SiLU` *(phi tuyến: cạnh sắc & phản quang)*
    3. `AdaptiveAvgPool2d(96) → Conv 3×3 (3→16) → BN → SiLU` *(lọc mượt & ngữ cảnh rộng)*
* **Hugging Face Artifact Upload:** Tự động nén code + checkpoint/kết quả và upload lên branch **`mobilevit_proposed`** của `hoangphihung442004/Results_Tricascade_Waste`.

## Available Backbones (`MODEL_REGISTRY` — Bước A: `Align96-TriCueStem` Ablation, `GFLOPs ≤ 0.51`)

Chỉnh trường `"backbone"` trong `config/train_config.json`:

| Giá trị `"backbone"` | Cấu hình Stem *(toàn bộ `stages[0..4]` giữ nguyên)* | GFLOPs (2×) |
| :--- | :--- | :---: |
| `A0_Baseline_CE` | Gốc `Conv 3x3 (s=2)` → `62×62` *(đã có: `Val 87.13/80.34`, `Test 86.96/81.11`)* | `0.163` |
| `A1_Align96_Local` | 1 đường `Local 3x3 (s=1) → AvgPool(96)` | `~0.40` |
| `A2_Align96_DualMax` | 2 đường `Local + MaxPool(96)→1x1` → `Concat 32 → Conv 1x1` | `~0.41` |
| `A3_Align96_DualSmooth` | 2 đường `Local + AvgPool(96)→3x3` → `Concat 32 → Conv 1x1` | `~0.41` |
| `A4_Align96_TriCueStem` | **Đủ 3 đường `Align96-TriCueStem` → `Concat 48 → Conv 1x1`** | **`~0.42`** |

## Usage on Marimo

1. Mở `proposed/config/train_config.json`, chỉnh `"backbone"` thành `A1_Align96_Local`, `A2_Align96_DualMax`, `A3_Align96_DualSmooth`, hoặc `A4_Align96_TriCueStem` (giữ `"selected_folds": [0]`).
2. Chạy giống hệt nhánh `baselines`:

```bash
cd /marimo/Tricascade_Waste_Classification/proposed
pip install --upgrade pip
pip install -r requirements.txt
nohup python main.py > main.log 2>&1 &
tail -n +1 -f main.log
```
