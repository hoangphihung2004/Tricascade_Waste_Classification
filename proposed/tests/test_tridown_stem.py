"""
Unit tests verifying Step A MobileViT TriDown-Stem variants (S0..S4) and exact epoch-0 zero-init parity.
Run with: python proposed/tests/test_tridown_stem.py
"""

import sys
from pathlib import Path

PROPOSED_ROOT = Path(__file__).resolve().parents[1]
if str(PROPOSED_ROOT) not in sys.path:
    sys.path.insert(0, str(PROPOSED_ROOT))

import torch

from models import MODEL_REGISTRY, ImageModel


def test_tridown_variants() -> None:
    x = torch.randn(2, 3, 124, 124)

    expected_variants = [
        "S0_Baseline_CE",
        "S1_Stem_SPD",
        "S2_Stem_MaxPool",
        "S3_TriDownStem",
        "S4_Ref_Stage3S1",
        "S4_TriDown_Stage3S1",
    ]

    # Verify exact epoch-0 zero-init parity between S0 and S3 when sharing identical weights
    torch.manual_seed(42)
    m0 = ImageModel(MODEL_REGISTRY["S0_Baseline_CE"](classes_num=36, pretrained=False)).eval()
    torch.manual_seed(42)
    m3 = ImageModel(MODEL_REGISTRY["S3_TriDownStem"](classes_num=36, pretrained=False)).eval()
    with torch.no_grad():
        # Copy m0 backbone weights into m3's orig_stem & downstream layers to verify zero perturbation
        m3.backbone.model.stem.orig_stem.load_state_dict(m0.backbone.model.stem.state_dict())
        m3.backbone.model.stages.load_state_dict(m0.backbone.model.stages.state_dict())
        m3.backbone.model.final_conv.load_state_dict(m0.backbone.model.final_conv.state_dict())
        m3.backbone.model.head.load_state_dict(m0.backbone.model.head.state_dict())
        diff_init = float((m0(x)["logits"] - m3(x)["logits"]).abs().max().item())
    assert diff_init == 0.0, f"Zero-init perturbation detected at epoch 0: max_diff={diff_init}"
    print(f"[PASS] Epoch-0 zero-init parity (S3 vs S0): max_diff={diff_init:.1e}")

    for name in expected_variants:
        model = ImageModel(MODEL_REGISTRY[name](classes_num=36, pretrained=False)).eval()
        with torch.no_grad():
            y = model(x)["logits"]
        assert y.shape == (2, 36), f"{name}: unexpected shape {y.shape}"
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[PASS] {name:22s} | params={n_params:,} | stats={model.get_stem_stats()}")


if __name__ == "__main__":
    test_tridown_variants()
    print("All Step A TriDown-Stem checks PASSED!")
