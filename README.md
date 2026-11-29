# TriCascade Waste Classification (36 Classes)

Automated 36-class waste image classification based on the **TriCascade WasteImage** dataset (`35,264` images across `36` granular waste categories: `00_Foods` → `35_Spray_Can`).

## Resources

* **Dataset (Hugging Face):** https://huggingface.co/datasets/hoangphihung442004/Tricascade_Waste_Dataset
* **Experiment Results (Hugging Face):** https://huggingface.co/datasets/hoangphihung442004/Results_Tricascade_Waste
  * Baseline artifacts are uploaded to branch `baseline`.

## Branch Organization

* `main`: Clean repository scaffold (`.gitignore`, documentation).
* `baselines`: Standardized 36-class baseline training & evaluation pipeline (Stratified 10-Fold CV 80:10:10, OpenCV Jetson-safe preprocessing, shared RAM cache, 14 pretrained backbones, automatic artifact zip & Hugging Face upload).
