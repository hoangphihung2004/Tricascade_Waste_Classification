"""
Unit tests verifying Step A TriCue-Stem variants (T0..T3).
Run with: python proposed/tests/test_tricue_stem.py
"""

import sys
from pathlib import Path

PROPOSED_ROOT = Path(__file__).resolve().parents[1]
if str(PROPOSED_ROOT) not in sys.path:
    sys.path.insert(0, str(PROPOSED_ROOT))

import torch

from models import MODEL_REGISTRY, ImageModel


def test_tricue_variants() -> None:
    torch.manual_seed(42)
    x = torch.randn(2, 3, 124, 124)

    expected_variants = [
        "T0_Baseline_CE",
        "T0_Stride1_3x3",
        "T1_Dual_Local_Max",
        "T2_Dual_Local_Smooth",
        "T3_TriCueStem",
    ]

    for name in expected_variants:
        model = ImageModel(MODEL_REGISTRY[name](classes_num=36, pretrained=False)).eval()
        with torch.no_grad():
            y = model(x)["logits"]
        assert y.shape == (2, 36), f"{name}: unexpected shape {y.shape}"
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[PASS] {name:22s} | params={n_params:,} | stats={model.get_stem_stats()}")


if __name__ == "__main__":
    test_tricue_variants()
    print("All Step A TriCue-Stem checks PASSED!")
