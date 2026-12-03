from typing import Dict

from configs.schema import KDMethodConfig
from losses.distillers.base import BaseDistiller, NullDistiller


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
    raise ValueError(
        f"KD method '{method}' is not available on branch 'kd_base'. "
        f"Switch to 'kd_logit' (kd, dkd), 'kd_relational' (rkd, sp, pkt), "
        f"or 'kd_feature' (fitnet_pooled, fitnet, at, reviewkd)."
    )


__all__ = ["BaseDistiller", "NullDistiller", "build_distiller"]
