# TriCascade Waste Classification — Baselines (`baselines/`)

36-class waste image classification baseline pipeline designed for **Marimo (Linux GPU)** training and **NVIDIA Jetson (OpenCV / TensorRT / ONNX)** deployment parity.

## Key Design

* **Dataset:** `35,264` images across `36` classes (`00_Foods` → `35_Spray_Can`).
* **Evaluation Protocol:** Stratified 10-Fold Cross-Validation (`80% Train : 10% Val : 10% Test` per fold; union of 10 test folds covers `100% = 35,264` images with zero leakage).
* **Jetson-Safe Preprocessing:** OpenCV (`cv2.imdecode` → `BGR2RGB` → `cv2.resize(224, 224, INTER_LINEAR)`) + standard `torchvision.transforms.Compose` (`ToTensor` + ImageNet `Normalize`).
* **Shared RAM Cache:** `cache_mode="ram"` preloads all `224×224 uint8` RGB images once (~5.3 GB RAM) and shares the cache across all folds.
* **Monitoring:** 2 modes (`"loss"` or `"accuracy"`).
* **Metrics & Complexity:** Accuracy, Macro & Weighted Precision/Recall/F1/ROC-AUC (OvR), mAP (Macro), `36×36` Confusion Matrices (Val, Test, and 10-fold OOF), per-class Test CSV, `Total/Trainable Params (M)`, `GFLOPs` (`2 × MACs / 1e9` via `thop` on deepcopy), `Model Size (MB)`, `Training Time (s)`, `Inference Time (ms/sample)`, `Throughput (FPS)`.
* **Hugging Face Artifact Upload:** Zips both source code and results and uploads to branch **`baseline`** of `hoangphihung442004/Results_Tricascade_Waste`.

## Usage on Marimo

```bash
# 1. Install dependencies
cd /marimo/Tricascade_Waste_Classification/baselines
pip install -r requirements.txt

# 2. Run all 10 folds (config default: selected_folds = null)
python main.py

# 3. Run specific fold(s) or override backbone / monitor mode
python main.py --backbone ConvNeXtTiny --folds 0
python main.py --backbone EfficientNetB0 --folds 0 1 2 --monitor accuracy

# 4. Aggregate 10 folds collected from separate runs
python aggregate_cv.py --model-dir checkpoint/convnext_tiny --num-folds 10
```

## Available Backbones (`MODEL_REGISTRY`)

`MobileNetV2`, `MobileNetV3Small`, `EfficientNetB0`, `ResNet18`, `ResNet50`, `DenseNet121`, `DenseNet201`, `ConvNeXtTiny`, `SwinTiny`, `ViTBase16`, `MobileViTXXS`, `MobileViTXS`, `MobileViTv2_050`, `MobileViTv2_075`.
