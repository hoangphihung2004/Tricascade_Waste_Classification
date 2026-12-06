import logging
from typing import Dict, Optional

import timm
import torch
import torch.nn as nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from configs.schema import LossConfig, StudentConfig
from models.cosine_head import NormedLinear, replace_classifier_with_cosine_head

logger = logging.getLogger(__name__)

# Canonical stage metadata (stride 4, 8, 16, 32)
MAMBAOUT_TINY_SPEC = {
    "stage_channels": {"s1": 96, "s2": 192, "s3": 384, "s4": 576},
    "pre_logits_dim": 2304,
}

MOBILEVIT_XXS_SPEC = {
    "stage_channels": {"s1": 24, "s2": 48, "s3": 64, "s4": 320},
    "pre_logits_dim": 320,
}

MOBILENET_V2_SPEC = {
    "stage_channels": {"s1": 24, "s2": 32, "s3": 96, "s4": 1280},
    "pre_logits_dim": 1280,
}


def _find_final_classifier(model: nn.Module, num_classes: int) -> nn.Module:
    last_mod: Optional[nn.Module] = None
    for _, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, NormedLinear)) and mod.out_features == num_classes:
            last_mod = mod
    if last_mod is None:
        raise RuntimeError(f"Could not locate final classifier with out_features={num_classes}.")
    return last_mod


class KDModelExtractor(nn.Module):
    """
    Zero-overhead forward-hook wrapper around timm MambaOutTiny or MobileViTXXS.

    A single forward pass returns:
      {
        "logits":     (B, 36),
        "pre_logits": (B, 2304) for MambaOutTiny | (B, 320) for MobileViTXXS,
        "stages": {
          "s1": (B, C1, H1, W1),  # stride 4
          "s2": (B, C2, H2, W2),  # stride 8
          "s3": (B, C3, H3, W3),  # stride 16
          "s4": (B, C4, H4, W4),  # stride 32
        }
      }
    All intermediate feature maps are guaranteed to be in NCHW format.
    """

    def __init__(self, model: nn.Module, backbone_type: str, num_classes: int = 36) -> None:
        super().__init__()
        self.model = model
        self.backbone_type = backbone_type
        self.num_classes = int(num_classes)

        self._stages_buf: Dict[str, torch.Tensor] = {}
        self._pre_logits_buf: Optional[torch.Tensor] = None
        self._handles = []

        if backbone_type == "MambaOutTiny":
            self.stage_channels = dict(MAMBAOUT_TINY_SPEC["stage_channels"])
            self.pre_logits_dim = int(MAMBAOUT_TINY_SPEC["pre_logits_dim"])
            stage_modules = {
                "s1": model.stages[0],
                "s2": model.stages[1],
                "s3": model.stages[2],
                "s4": model.stages[3],
            }
        elif backbone_type == "MobileViTXXS":
            self.stage_channels = dict(MOBILEVIT_XXS_SPEC["stage_channels"])
            self.pre_logits_dim = int(MOBILEVIT_XXS_SPEC["pre_logits_dim"])
            stage_modules = {
                "s1": model.stages[1],
                "s2": model.stages[2],
                "s3": model.stages[3],
                "s4": model.final_conv,
            }
        elif backbone_type == "MobileNetV2":
            self.stage_channels = dict(MOBILENET_V2_SPEC["stage_channels"])
            self.pre_logits_dim = int(MOBILENET_V2_SPEC["pre_logits_dim"])
            stage_modules = {
                "s1": model.features[3],
                "s2": model.features[6],
                "s3": model.features[13],
                "s4": model.features[18],
            }
        else:
            raise ValueError(f"Unsupported backbone_type='{backbone_type}'")

        for sname, mod in stage_modules.items():
            expected_c = self.stage_channels[sname]
            self._handles.append(mod.register_forward_hook(self._make_stage_hook(sname, expected_c)))

        final_cls = _find_final_classifier(model, num_classes=self.num_classes)
        self._handles.append(final_cls.register_forward_pre_hook(self._pre_logits_hook))

    def _make_stage_hook(self, stage_name: str, expected_c: int):
        def _hook(_module: nn.Module, _inputs, output: torch.Tensor) -> None:
            feat = output
            # timm MambaOut stages output NHWC (B, H, W, C); convert deterministically to NCHW
            if feat.ndim == 4 and feat.shape[1] != expected_c and feat.shape[-1] == expected_c:
                feat = feat.permute(0, 3, 1, 2).contiguous()
            self._stages_buf[stage_name] = feat

        return _hook

    def _pre_logits_hook(self, _module: nn.Module, inputs) -> None:
        feat = inputs[0]
        if feat.ndim > 2:
            feat = feat.flatten(1)
        self._pre_logits_buf = feat

    def forward(self, x: torch.Tensor) -> Dict[str, object]:
        self._stages_buf = {}
        self._pre_logits_buf = None
        logits = self.model(x)
        if self._pre_logits_buf is None:
            raise RuntimeError(f"Failed to capture pre_logits for {self.backbone_type}.")
        return {
            "logits": logits,
            "pre_logits": self._pre_logits_buf,
            "stages": dict(self._stages_buf),
        }

    def forward_logits_only(self, x: torch.Tensor) -> torch.Tensor:
        """Fast inference path returning only class logits."""
        return self.model(x)


def build_student_extractor(student_cfg: StudentConfig, loss_cfg: LossConfig) -> KDModelExtractor:
    if student_cfg.backbone == "MobileViTXXS":
        raw_model = timm.create_model(
            "mobilevit_xxs",
            pretrained=student_cfg.pretrained,
            num_classes=student_cfg.num_classes,
        )
        if student_cfg.stem_stride == 1:
            raw_model.stem.conv.stride = (1, 1)
            logger.info(
                "Student MobileViTXXS: set stem.conv.stride=(1, 1) "
                "(Stride-16 spatial preservation: s4=8x8 on 124x124, 0.96M params)."
            )
    elif student_cfg.backbone == "MobileNetV2":
        weights = MobileNet_V2_Weights.DEFAULT if student_cfg.pretrained else None
        raw_model = mobilenet_v2(weights=weights)
        raw_model.classifier[1] = nn.Linear(raw_model.classifier[1].in_features, student_cfg.num_classes)
    else:
        raise ValueError(f"Unsupported student backbone: {student_cfg.backbone}")

    if loss_cfg.use_cosine_head:
        replaced, desc = replace_classifier_with_cosine_head(
            raw_model,
            num_classes=student_cfg.num_classes,
            scale=loss_cfg.scale,
        )
        if not replaced:
            raise RuntimeError(f"Failed to install Cosine head on Student: {desc}")

    return KDModelExtractor(raw_model, backbone_type=student_cfg.backbone, num_classes=student_cfg.num_classes)
