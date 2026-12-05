"""
Unit tests verifying Step A MobileViT Stem variants (E0..E4) and exact RepCrossStem re-parameterization.
Run with: python proposed/tests/test_repcross_stem.py
"""

import copy
import sys
from pathlib import Path

PROPOSED_ROOT = Path(__file__).resolve().parents[1]
if str(PROPOSED_ROOT) not in sys.path:
    sys.path.insert(0, str(PROPOSED_ROOT))

import torch

from models import MODEL_REGISTRY, ImageModel


def test_all_variants_and_reparam() -> None:
    torch.manual_seed(42)
    x = torch.randn(2, 3, 124, 124)

    expected_variants = [
        "E0_Baseline_CE",
        "E1_Stride1_3x3",
        "E2_Single_5x5",
        "E3a_TwoBranch_3x3_1x5",
        "E3b_TwoBranch_3x3_5x1",
        "E4_RepCrossStem",
    ]

    for name in expected_variants:
        backbone = MODEL_REGISTRY[name](classes_num=36, pretrained=False)
        model = ImageModel(backbone)
        # Simulate a few forward passes in train mode so BN running stats become non-trivial
        model.train()
        for _ in range(3):
            _ = model(torch.randn(4, 3, 124, 124))

        model.eval()
        with torch.no_grad():
            y_train_graph = model(x)["logits"]
        assert y_train_graph.shape == (2, 36), f"{name}: unexpected shape {y_train_graph.shape}"

        n_params_train = sum(p.numel() for p in model.parameters())
        msg = f"[PASS] {name:24s} | train_params={n_params_train:,}"

        if model.supports_reparameterize():
            deploy_model = copy.deepcopy(model)
            deploy_model.eval()
            deploy_model.switch_to_deploy()
            with torch.no_grad():
                y_deploy_graph = deploy_model(x)["logits"]
            max_diff = float((y_train_graph - y_deploy_graph).abs().max().item())
            n_params_deploy = sum(p.numel() for p in deploy_model.parameters())
            assert max_diff < 1e-5, f"{name}: reparam mismatch max_diff={max_diff}"
            msg += f" | deploy_params={n_params_deploy:,} | reparam_max_diff={max_diff:.2e}"

        print(msg)


if __name__ == "__main__":
    test_all_variants_and_reparam()
    print("All Step A stem and re-parameterization checks PASSED!")
