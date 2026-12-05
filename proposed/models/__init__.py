from .image_model import ImageModel
from .mobilevit_variants import (
    MobileViTStemVariant,
    S0_Baseline_CE,
    S1_Stem_SPD,
    S2_Stem_MaxPool,
    S3_TriDownStem,
    S4_Ref_Stage3S1,
    S4_TriDown_Stage3S1,
)
from .mobilevit_xxs import MobileViTXXS
from .tridown_stem import TriDownStem

MODEL_REGISTRY = {
    "MobileViTXXS": MobileViTXXS,
    "S0_Baseline_CE": S0_Baseline_CE,
    "S1_Stem_SPD": S1_Stem_SPD,
    "S2_Stem_MaxPool": S2_Stem_MaxPool,
    "S3_TriDownStem": S3_TriDownStem,
    "S4_Ref_Stage3S1": S4_Ref_Stage3S1,
    "S4_TriDown_Stage3S1": S4_TriDown_Stage3S1,
}

__all__ = [
    "ImageModel",
    "MODEL_REGISTRY",
    "MobileViTXXS",
    "MobileViTStemVariant",
    "TriDownStem",
    "S0_Baseline_CE",
    "S1_Stem_SPD",
    "S2_Stem_MaxPool",
    "S3_TriDownStem",
    "S4_Ref_Stage3S1",
    "S4_TriDown_Stage3S1",
]
