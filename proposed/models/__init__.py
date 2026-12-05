from .image_model import ImageModel
from .mobilevit_variants import (
    E0_Baseline_CE,
    E1_Stride1_3x3,
    E2_Single_5x5,
    E3a_TwoBranch_3x3_1x5,
    E3b_TwoBranch_3x3_5x1,
    E4_RepCrossStem,
    MobileViTStemVariant,
)
from .mobilevit_xxs import MobileViTXXS
from .repcross_stem import RepCrossStem, SingleWide5x5Stem

MODEL_REGISTRY = {
    "MobileViTXXS": MobileViTXXS,
    "E0_Baseline_CE": E0_Baseline_CE,
    "E1_Stride1_3x3": E1_Stride1_3x3,
    "E2_Single_5x5": E2_Single_5x5,
    "E3a_TwoBranch_3x3_1x5": E3a_TwoBranch_3x3_1x5,
    "E3b_TwoBranch_3x3_5x1": E3b_TwoBranch_3x3_5x1,
    "E4_RepCrossStem": E4_RepCrossStem,
}

__all__ = [
    "ImageModel",
    "MODEL_REGISTRY",
    "MobileViTXXS",
    "MobileViTStemVariant",
    "RepCrossStem",
    "SingleWide5x5Stem",
    "E0_Baseline_CE",
    "E1_Stride1_3x3",
    "E2_Single_5x5",
    "E3a_TwoBranch_3x3_1x5",
    "E3b_TwoBranch_3x3_5x1",
    "E4_RepCrossStem",
]
