from .image_model import ImageModel
from .lsconv import LSConv, attach_lsconv_to_mobilevit
from .mobilevit_variants import (
    STEP_B1_REGISTRY,
    A0_Baseline_CE,
    A1_Align96_Local,
    A2_Align96_DualMax,
    A3_Align96_DualSmooth,
    A4_Align96_TriCueStem,
    MobileViTAlign96LSConv,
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
    **STEP_B1_REGISTRY,
}

__all__ = [
    "ImageModel",
    "MODEL_REGISTRY",
    "STEP_B1_REGISTRY",
    "MobileViTXXS",
    "MobileViTStemVariant",
    "MobileViTAlign96LSConv",
    "Align96TriCueStem",
    "LSConv",
    "attach_lsconv_to_mobilevit",
    "A0_Baseline_CE",
    "A1_Align96_Local",
    "A2_Align96_DualMax",
    "A3_Align96_DualSmooth",
    "A4_Align96_TriCueStem",
]
