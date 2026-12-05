from .image_model import ImageModel
from .mobilevit_variants import (
    MobileViTStemVariant,
    T0_Baseline_CE,
    T0_Stride1_3x3,
    T1_Dual_Local_Max,
    T2_Dual_Local_Smooth,
    T3_TriCueStem,
)
from .mobilevit_xxs import MobileViTXXS
from .tricue_stem import TriCueStem

MODEL_REGISTRY = {
    "MobileViTXXS": MobileViTXXS,
    "T0_Baseline_CE": T0_Baseline_CE,
    "T0_Stride1_3x3": T0_Stride1_3x3,
    "T1_Dual_Local_Max": T1_Dual_Local_Max,
    "T2_Dual_Local_Smooth": T2_Dual_Local_Smooth,
    "T3_TriCueStem": T3_TriCueStem,
}

__all__ = [
    "ImageModel",
    "MODEL_REGISTRY",
    "MobileViTXXS",
    "MobileViTStemVariant",
    "TriCueStem",
    "T0_Baseline_CE",
    "T0_Stride1_3x3",
    "T1_Dual_Local_Max",
    "T2_Dual_Local_Smooth",
    "T3_TriCueStem",
]
