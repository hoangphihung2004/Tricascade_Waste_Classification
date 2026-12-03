from typing import Dict

from configs.schema import KDMethodConfig
from losses.distillers.base import BaseDistiller, NullDistiller
from losses.distillers.logit import DKD, VanillaKD


def build_distiller(
    kd_cfg: KDMethodConfig,
    student_stage_channels: Dict[str, int],
    teacher_stage_channels: Dict[str, int],
    student_pre_logits_dim: int,
    teacher_pre_logits_dim: int,
) -> BaseDistiller:
    method = kd_cfg.method.lower().strip()
    if method == "none":
        return NullDistiller()
    if method == "kd":
        return VanillaKD(
            temperature=kd_cfg.temperature,
            kd_weight=kd_cfg.kd_weight,
            kd_warmup_epochs=kd_cfg.kd_warmup_epochs,
        )
    if method == "dkd":
        return DKD(
            temperature=kd_cfg.temperature,
            alpha=kd_cfg.dkd_alpha,
            beta=kd_cfg.dkd_beta,
            kd_weight=kd_cfg.kd_weight,
            kd_warmup_epochs=kd_cfg.kd_warmup_epochs,
        )
    raise ValueError(
        f"Unknown KD method '{method}' on branch 'kd_logit'. Supported: ['none', 'kd', 'dkd']."
    )


__all__ = ["BaseDistiller", "DKD", "NullDistiller", "VanillaKD", "build_distiller"]
