from .convnext_tiny import ConvNeXtTiny
from .densenet121 import DenseNet121
from .densenet201 import DenseNet201
from .efficientnet_b0 import EfficientNetB0
from .image_model import ImageModel
from .mamba_vision_t import MambaVisionT
from .mambaout_femto import MambaOutFemto
from .mambaout_tiny import MambaOutTiny
from .mobilenet_v2 import MobileNetV2
from .mobilenet_v3_small import MobileNetV3Small
from .mobilevit_xs import MobileViTXS
from .mobilevit_xxs import MobileViTXXS
from .mobilevitv2_050 import MobileViTv2_050
from .mobilevitv2_075 import MobileViTv2_075
from .resnet18 import ResNet18
from .resnet50 import ResNet50
from .swin_tiny import SwinTiny
from .vit_base_16 import ViTBase16

MODEL_REGISTRY = {
    "MobileNetV2": MobileNetV2,
    "MobileNetV3Small": MobileNetV3Small,
    "EfficientNetB0": EfficientNetB0,
    "ResNet18": ResNet18,
    "ResNet50": ResNet50,
    "DenseNet121": DenseNet121,
    "DenseNet201": DenseNet201,
    "ConvNeXtTiny": ConvNeXtTiny,
    "SwinTiny": SwinTiny,
    "ViTBase16": ViTBase16,
    "MobileViTXXS": MobileViTXXS,
    "MobileViTXS": MobileViTXS,
    "MobileViTv2_050": MobileViTv2_050,
    "MobileViTv2_075": MobileViTv2_075,
    "MambaOutFemto": MambaOutFemto,
    "MambaOutTiny": MambaOutTiny,
    "MambaVisionT": MambaVisionT,
}

__all__ = [
    "ImageModel",
    "MODEL_REGISTRY",
    "MobileNetV2",
    "MobileNetV3Small",
    "EfficientNetB0",
    "ResNet18",
    "ResNet50",
    "DenseNet121",
    "DenseNet201",
    "ConvNeXtTiny",
    "SwinTiny",
    "ViTBase16",
    "MobileViTXXS",
    "MobileViTXS",
    "MobileViTv2_050",
    "MobileViTv2_075",
    "MambaOutFemto",
    "MambaOutTiny",
    "MambaVisionT",
]
