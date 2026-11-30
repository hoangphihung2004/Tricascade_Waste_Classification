# TriCascade Waste Classification — Baselines (`baselines/`)

36-class waste image classification baseline pipeline designed for **Marimo (Linux GPU)** training and **NVIDIA Jetson (OpenCV / TensorRT / ONNX)** deployment parity.

## Key Design

* **100% Config-Driven:** Mọi tham số (`backbone`, `monitor`, `epochs`, `selected_folds`, `cache_mode`, `image_size`, HF upload) đều chỉnh trực tiếp trong `config/train_config.json` và `config/artifact_upload_config.json` — không truyền cờ dòng lệnh.
* **Dataset:** `35,264` images across `36` classes (`00_Foods` → `35_Spray_Can`).
* **Evaluation Protocol:** Stratified 10-Fold Cross-Validation (`80% Train : 10% Val : 10% Test` per fold; union of 10 test folds covers `100% = 35,264` images with zero leakage).
  * Chạy cả 10 folds: đặt `"selected_folds": null` trong `config/train_config.json`.
  * Chạy từng fold / nhóm fold: đặt `"selected_folds": [0]` hoặc `[0, 1, 2]` trong `config/train_config.json`.
* **Jetson-Safe Preprocessing:** OpenCV (`cv2.imdecode` → `BGR2RGB` → `cv2.resize(224, 224, INTER_LINEAR)`) + standard `torchvision.transforms.Compose` (`ToTensor` + ImageNet `Normalize`).
* **Shared RAM Cache:** `cache_mode="ram"` preloads all `224×224 uint8` RGB images once (~5.3 GB RAM) and shares the cache across all folds.
* **Monitoring:** 2 modes (`"loss"` or `"accuracy"`).
* **Metrics & Complexity:** Accuracy, Macro & Weighted Precision/Recall/F1/ROC-AUC (OvR), mAP (Macro), `36×36` Confusion Matrices (Val, Test, and 10-fold OOF), per-class Test CSV, `Total/Trainable Params (M)`, `GFLOPs` (`2 × MACs / 1e9` via `thop` on deepcopy), `Model Size (MB)`, `Training Time (s)`, `Inference Time (ms/sample)`, `Throughput (FPS)`.
* **Hugging Face Artifact Upload:** Zips both source code and results and uploads to branch **`baseline`** of `hoangphihung442004/Results_Tricascade_Waste`.

## Usage on Marimo

```bash
cd /marimo/Tricascade_Waste_Classification/baselines
pip install --upgrade pip
pip install -r requirements.txt
nohup python main.py > main.log 2>&1 &
tail -n +1 -f main.log
```

## Available Backbones (`MODEL_REGISTRY`)

`MobileNetV2`, `MobileNetV3Small`, `EfficientNetB0`, `ResNet18`, `ResNet50`, `DenseNet121`, `DenseNet201`, `ConvNeXtTiny`, `SwinTiny`, `ViTBase16`, `MobileViTXXS`, `MobileViTXS`, `MobileViTv2_050`, `MobileViTv2_075`, `MambaOutFemto`, `MambaOutTiny`, `MambaVisionT`.
