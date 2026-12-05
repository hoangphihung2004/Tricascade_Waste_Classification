# TriCascade Waste Classification — Proposed MobileViT (`proposed/`)

Nhánh `mobilevit_proposed` cho lộ trình cải tiến kiến trúc tuần tự trên **chuẩn Baseline CE nguyên bản** (`image_size=124`, `batch_size=32`, `epochs=100`, `AdamW lr=1e-4, wd=1e-4`, `CrossEntropyLoss`, `EarlyStopping monitor="loss" patience=15`, `seed=42`) với ràng buộc cứng **`GFLOPs (2×) ≤ 0.51`**.

## Key Design

* **100% Config-Driven (giống hệt `baselines/`):** Mọi tham số (`model.backbone`, `selected_folds`, `epochs`, `batch_size`, `image_size`, HF upload) đều chỉnh trực tiếp trong `config/train_config.json` và `config/artifact_upload_config.json` — không truyền cờ dòng lệnh.
* **`TriDown-Stem` (`stride=2`, `124×124 → 62×62`):** 3 nhánh độc lập dùng chuẩn `BatchNorm2d + SiLU` của MobileViT, khởi tạo `BN.weight = 0` trên nhánh phụ (0% nhiễu pretrained ở epoch 0):
  1. `Orig Conv 3×3 (s=2) → BN → SiLU` *(100% pretrained)*
  2. `PixelUnshuffle(2) → Conv 1×1 (12→16) → BN(γ=0) → SiLU` *(bảo toàn đủ 4 pha pixel)*
  3. `MaxPool 2×2 → Conv 1×1 (3→16) → BN(γ=0) → SiLU` *(phi tuyến, bắt đỉnh sáng/biên tương phản mạnh)*
* **Hugging Face Artifact Upload:** Tự động nén code + checkpoint/kết quả và upload lên branch **`mobilevit_proposed`** của `hoangphihung442004/Results_Tricascade_Waste`.

## Available Backbones (`MODEL_REGISTRY` — Bước A: `TriDown-Stem` Ablation, `GFLOPs ≤ 0.51`)

Chỉnh trường `"backbone"` trong `config/train_config.json`:

| Giá trị `"backbone"` | Cấu hình | GFLOPs (2×) ước tính |
| :--- | :--- | :---: |
| `S0_Baseline_CE` | Gốc `Conv 3x3 (s=2)` (`s3=8², s4=4²`) | `0.163` |
| `S1_Stem_SPD` | 2 nhánh `Orig 3x3 (s=2)` + `PixelUnshuffle(2)→1x1` | `0.165` |
| `S2_Stem_MaxPool` | 2 nhánh `Orig 3x3 (s=2)` + `MaxPool(2x2)→1x1` | `0.164` |
| `S3_TriDownStem` | **3 nhánh `TriDown-Stem` (`Orig + SPD + MaxPool`)** | **`0.166`** |
| `S4_Ref_Stage3S1` | Gốc `Orig 3x3 (s=2)` + `stage3_stride=1` (`s3=16², s4=8²`) | `~0.35` |
| `S4_TriDown_Stage3S1` | **`TriDown-Stem` + `stage3_stride=1` (`s3=16², s4=8²`)** | **`~0.35`** |

## Usage on Marimo

1. Mở `proposed/config/train_config.json`, chỉnh `"backbone"` (và `"selected_folds": [0]`).
2. Chạy giống hệt nhánh `baselines`:

```bash
cd /marimo/Tricascade_Waste_Classification/proposed
pip install --upgrade pip
pip install -r requirements.txt
nohup python main.py > main.log 2>&1 &
tail -n +1 -f main.log
```
