import logging
from typing import Dict, Optional

import timm
import torch
import torch.nn as nn

from configs.schema import LossConfig, StudentConfig, TeacherConfig
from models.cosine_head import NormedLinear, replace_classifier_with_cosine_head

logger = logging.getLogger(__name__)

MAMBAOUT_TINY_SPEC = {
    "stage_channels": {"s1": 96, "s2": 192, "s3": 384, "s4": 576},
    "pre_logits_dim": 2304,
}

MOBILEVIT_XXS_SPEC = {
    "stage_channels": {"s1": 24, "s2": 48, "s3": 64, "s4": 320},
    "pre_logits_dim": 320,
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
    All intermediate stages ('s1'..'s4') are guaranteed to be in NCHW format.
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
        return self.model(x)


def build_student_extractor(student_cfg: StudentConfig, loss_cfg: LossConfig) -> KDModelExtractor:
    raw_model = timm.create_model(
        "mobilevit_xxs",
        pretrained=student_cfg.pretrained,
        num_classes=student_cfg.num_classes,
    )
    if loss_cfg.use_cosine_head:
        replaced, desc = replace_classifier_with_cosine_head(
            raw_model, num_classes=student_cfg.num_classes, scale=loss_cfg.scale
        )
        if not replaced:
            raise RuntimeError(f"Failed to install Cosine head on Student: {desc}")
    return KDModelExtractor(raw_model, backbone_type="MobileViTXXS", num_classes=student_cfg.num_classes)


def build_teacher_extractor(teacher_cfg: TeacherConfig, loss_cfg: LossConfig) -> KDModelExtractor:
    """Build trainable ImageNet-1K pretrained MambaOutTiny + NormedLinear for Online KD."""
    raw_model = timm.create_model(
        "mambaout_tiny",
        pretrained=teacher_cfg.pretrained,
        num_classes=teacher_cfg.num_classes,
    )
    if loss_cfg.use_cosine_head:
        replaced, desc = replace_classifier_with_cosine_head(
            raw_model, num_classes=teacher_cfg.num_classes, scale=loss_cfg.scale
        )
        if not replaced:
            raise RuntimeError(f"Failed to install Cosine head on Teacher: {desc}")
    return KDModelExtractor(raw_model, backbone_type="MambaOutTiny", num_classes=teacher_cfg.num_classes)
