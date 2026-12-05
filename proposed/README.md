# TriCascade Waste Classification — Proposed MobileViT (`proposed/`)

Nhánh `mobilevit_proposed` cho lộ trình cải tiến kiến trúc tuần tự trên **chuẩn Baseline CE nguyên bản** (`image_size=124`, `batch_size=32`, `epochs=100`, `AdamW lr=1e-4, wd=1e-4`, `CrossEntropyLoss`, `EarlyStopping monitor="loss" patience=15`, `seed=42`).

## Key Design

* **100% Config-Driven (giống hệt `baselines/`):** Mọi tham số (`model.backbone`, `selected_folds`, `epochs`, `batch_size`, `image_size`, HF upload) đều chỉnh trực tiếp trong `config/train_config.json` và `config/artifact_upload_config.json` — không truyền cờ dòng lệnh.
* **`TriCue-Stem` (`stride=1`, `3×124×124 → 16×124×124`):** 3 đường độc lập dùng 100% `BatchNorm2d + SiLU` của MobileViT (không dùng hệ số `α`), gộp bằng `Concat(48) → Conv 1×1 (48→16) → BN → SiLU`:
  1. `Orig Conv 3×3 (s=1) → BN → SiLU` *(100% pretrained, đặc trưng cục bộ)*
  2. `MaxPool 3×3 (s=1) → Conv 1×1 (3→16) → BN → SiLU` *(phi tuyến, đỉnh sáng & biên tương phản mạnh)*
  3. `AvgPool 3×3 (s=1) → Conv 3×3 (3→16) → BN → SiLU` *(lọc mượt + trường nhìn hiệu dụng `5×5`)*
* *(Ghi chú ngân sách GFLOPs: Bước A kiểm chứng riêng Stem ở `124×124`; sang Bước B thay `conv_kxk 3×3` + `conv_fusion 3×3` bằng `LSConv` + `1×1 Fusion` + `Hybrid Linear Attention` sẽ cắt `-0.19 GFLOPs` đưa mô hình cuối cùng về `~0.49 GFLOPs ≤ 0.51`.)*
* **Hugging Face Artifact Upload:** Tự động nén code + checkpoint/kết quả và upload lên branch **`mobilevit_proposed`** của `hoangphihung442004/Results_Tricascade_Waste`.

## Available Backbones (`MODEL_REGISTRY` — Bước A: `TriCue-Stem` Ablation)

Chỉnh trường `"backbone"` trong `config/train_config.json`:

| Giá trị `"backbone"` | Cấu hình Stem |
| :--- | :--- |
| `T0_Baseline_CE` | Gốc `Conv 3x3 (s=2)` *(mốc đã có: `Val 87.13/80.34`, `Test 86.96/81.11`)* |
| `T0_Stride1_3x3` | 1 đường `Conv 3x3 (s=1)` *(mốc đã có `E1`: `Val 89.57/84.14`, `Test 88.69/83.49`)* |
| `T1_Dual_Local_Max` | 2 đường `Local 3x3 + MaxPool→1x1` → `Concat 32 → Conv 1x1` |
| `T2_Dual_Local_Smooth` | 2 đường `Local 3x3 + AvgPool→3x3` → `Concat 32 → Conv 1x1` |
| `T3_TriCueStem` | **Đủ 3 đường `TriCue-Stem` → `Concat 48 → Conv 1x1`** |

## Usage on Marimo

1. Mở `proposed/config/train_config.json`, chỉnh `"backbone"` thành `T1_Dual_Local_Max`, `T2_Dual_Local_Smooth`, hoặc `T3_TriCueStem` (giữ `"selected_folds": [0]`).
2. Chạy giống hệt nhánh `baselines`:

```bash
cd /marimo/Tricascade_Waste_Classification/proposed
pip install --upgrade pip
pip install -r requirements.txt
nohup python main.py > main.log 2>&1 &
tail -n +1 -f main.log
```
