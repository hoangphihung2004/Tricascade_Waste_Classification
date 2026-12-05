# TriCascade Waste Classification — Proposed MobileViT (`proposed/`)

Nhánh `mobilevit_proposed` cho lộ trình cải tiến kiến trúc tuần tự trên **chuẩn Baseline CE nguyên bản** (`image_size=124`, `batch_size=32`, `epochs=100`, `AdamW lr=1e-4, wd=1e-4`, `CrossEntropyLoss`, `EarlyStopping monitor="loss" patience=15`, `seed=42`).

## Key Design

* **100% Config-Driven (giống hệt `baselines/`):** Mọi tham số (`model.backbone`, `selected_folds`, `epochs`, `batch_size`, `image_size`, HF upload) đều chỉnh trực tiếp trong `config/train_config.json` và `config/artifact_upload_config.json` — không truyền cờ dòng lệnh.
* **Hugging Face Artifact Upload:** Tự động nén code + checkpoint/kết quả và upload lên branch **`mobilevit_proposed`** của `hoangphihung442004/Results_Tricascade_Waste`.
* **Auto Deploy Re-parameterization Check:** Với các biến thể dùng `RepCrossStem` (`E3a`, `E3b`, `E4`), sau khi đánh giá Test trên checkpoint tốt nhất, trainer tự động gộp `switch_to_deploy()`, kiểm chứng sai số số học (`max_abs_diff`), đo lại `Params / GFLOPs / Latency / FPS` bản deploy và lưu vào `deploy_reparam_verification.json`.

## Available Backbones (`MODEL_REGISTRY` — Bước A: Stem Ablation)

Chỉnh trường `"backbone"` trong `config/train_config.json`:

| Giá trị `"backbone"` | Cấu hình Stem | Bản Deploy |
| :--- | :--- | :--- |
| `E0_Baseline_CE` | Gốc `Conv 3x3 (stride=2)` | `1x Conv 3x3 (s=2)` |
| `E1_Stride1_3x3` | 1 nhánh `Conv 3x3 (stride=1)` | `1x Conv 3x3 (s=1)` |
| `E2_Single_5x5` | 1 nhánh `Conv 5x5 (stride=1)` *(lõi `3x3` pretrained)* | `1x Conv 5x5 (s=1)` |
| `E3a_TwoBranch_3x3_1x5` | 2 nhánh `3x3 + 1x5` (`BatchNorm2d + SiLU`) | Re-param `1x Conv 3x5` |
| `E3b_TwoBranch_3x3_5x1` | 2 nhánh `3x3 + 5x1` (`BatchNorm2d + SiLU`) | Re-param `1x Conv 5x3` |
| `E4_RepCrossStem` | **3 nhánh `3x3 + 1x5 + 5x1` (`RepCross-Stem`)** | **Re-param `1x Conv 5x5`** |

## Usage on Marimo

1. Mở `proposed/config/train_config.json`, chỉnh `"backbone"` (ví dụ `"E1_Stride1_3x3"` hoặc `"E4_RepCrossStem"`) và `"selected_folds": [0]`.
2. Chạy giống hệt nhánh `baselines`:

```bash
cd /marimo/Tricascade_Waste_Classification/proposed
pip install --upgrade pip
pip install -r requirements.txt
nohup python main.py > main.log 2>&1 &
tail -n +1 -f main.log
```
