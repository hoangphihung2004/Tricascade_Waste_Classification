# Proposed MobileViT Architecture — Step A: `RepCross-Stem` Ablation

Clean, standalone architecture branch (`mobilevit_proposed`) built directly on the **exact Baseline CE protocol** (`image_size=124`, `batch_size=32`, `epochs=100`, `AdamW lr=1e-4, wd=1e-4`, `CrossEntropyLoss`, `EarlyStopping monitor=val_loss patience=15`, `seed=42`, `splits/cv_10fold`).

## Step A Ablation Variants (`fold_00`, Baseline CE `E0 = 86.96% Acc / 81.11% F1`)

| Code | CLI `--backbone` | Stem Design | Deploy Graph |
| :--- | :--- | :--- | :--- |
| **E0** | `E0_Baseline_CE` | Original `Conv 3x3 (s=2)` | `1x Conv 3x3 (s=2)` |
| **E1** | `E1_Stride1_3x3` | Single-branch `Conv 3x3 (s=1)` | `1x Conv 3x3 (s=1)` |
| **E2** | `E2_Single_5x5` | Single-branch `Conv 5x5 (s=1)` (center `3x3` pretrained) | `1x Conv 5x5 (s=1)` |
| **E3a** | `E3a_TwoBranch_3x3_1x5` | 2-branch `3x3 + 1x5` (`BatchNorm2d + SiLU`) | Re-param `1x Conv 3x5` |
| **E3b** | `E3b_TwoBranch_3x3_5x1` | 2-branch `3x3 + 5x1` (`BatchNorm2d + SiLU`) | Re-param `1x Conv 5x3` |
| **E4** | `E4_RepCrossStem` | **3-branch `3x3 + 1x5 + 5x1` (`RepCross-Stem`)** | **Re-param `1x Conv 5x5`** |

## Quick Usage

```bash
# Run any Step A ablation on fold_00 (100% Baseline CE protocol)
cd proposed
python main.py --backbone E1_Stride1_3x3 --folds 0
python main.py --backbone E2_Single_5x5 --folds 0
python main.py --backbone E3a_TwoBranch_3x3_1x5 --folds 0
python main.py --backbone E3b_TwoBranch_3x3_5x1 --folds 0
python main.py --backbone E4_RepCrossStem --folds 0

# Verify exact re-parameterization equivalence (max_abs_diff < 1e-5)
python tests/test_repcross_stem.py
```
