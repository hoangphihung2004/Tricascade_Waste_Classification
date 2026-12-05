from .image_model import ImageModel
from .mobilevit_variants import (
    A0_Baseline_CE,
    A1_Align96_Local,
    A2_Align96_DualMax,
    A3_Align96_DualSmooth,
    A4_Align96_TriCueStem,
    MobileViTStemVariant,
)
from .mobilevit_xxs import MobileViTXXS
from .tricue_stem import Align96TriCueStem

MODEL_REGISTRY = {
    "MobileViTXXS": MobileViTXXS,
    "A0_Baseline_CE": A0_Baseline_CE,
    "A1_Align96_Local": A1_Align96_Local,
    "A2_Align96_DualMax": A2_Align96_DualMax,
    "A3_Align96_DualSmooth": A3_Align96_DualSmooth,
    "A4_Align96_TriCueStem": A4_Align96_TriCueStem,
}

__all__ = [
    "ImageModel",
    "MODEL_REGISTRY",
    "MobileViTXXS",
    "MobileViTStemVariant",
    "Align96TriCueStem",
    "A0_Baseline_CE",
    "A1_Align96_Local",
    "A2_Align96_DualMax",
    "A3_Align96_DualSmooth",
    "A4_Align96_TriCueStem",
]
