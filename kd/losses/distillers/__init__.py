from typing import Dict

from configs.schema import KDMethodConfig
from losses.distillers.base import BaseDistiller, NullDistiller
from losses.distillers.proposal import LSDistiller, LSFeatDistiller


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
    if method == "ls_dkd":
        return LSDistiller(
            temperature=kd_cfg.temperature,
            alpha=kd_cfg.dkd_alpha,
            beta=kd_cfg.dkd_beta,
            kd_weight=kd_cfg.kd_weight,
            kd_warmup_epochs=kd_cfg.kd_warmup_epochs,
        )
    if method == "ls_dkd_feat":
        return LSFeatDistiller(
            student_stage_channels=student_stage_channels,
            teacher_stage_channels=teacher_stage_channels,
            feature_stages=kd_cfg.feature_stages,
            temperature=kd_cfg.temperature,
            alpha=kd_cfg.dkd_alpha,
            beta=kd_cfg.dkd_beta,
            feat_weight=kd_cfg.feat_weight,
            kd_weight=kd_cfg.kd_weight,
            kd_warmup_epochs=kd_cfg.kd_warmup_epochs,
        )
    raise ValueError(
        f"KD method '{method}' is not supported on branch 'kd_proposal'. "
        f"Supported methods: 'ls_dkd', 'ls_dkd_feat', 'none'."
    )


__all__ = ["BaseDistiller", "NullDistiller", "LSDistiller", "LSFeatDistiller", "build_distiller"]
