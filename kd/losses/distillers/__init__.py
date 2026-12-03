from typing import Dict

from configs.schema import KDMethodConfig
from losses.distillers.base import BaseDistiller, NullDistiller
from losses.distillers.feature import AttentionTransfer, FitNet2D, FitNetPooled, ReviewKD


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
    if method == "fitnet_pooled":
        return FitNetPooled(
            student_dim=student_pre_logits_dim,
            teacher_dim=teacher_pre_logits_dim,
            loss_mode=kd_cfg.fitnet_pooled_loss,
            kd_weight=kd_cfg.kd_weight,
            kd_warmup_epochs=kd_cfg.kd_warmup_epochs,
        )
    if method == "fitnet":
        return FitNet2D(
            feature_stages=kd_cfg.feature_stages,
            student_stage_channels=student_stage_channels,
            teacher_stage_channels=teacher_stage_channels,
            kd_weight=kd_cfg.kd_weight,
            kd_warmup_epochs=kd_cfg.kd_warmup_epochs,
        )
    if method == "at":
        return AttentionTransfer(
            feature_stages=kd_cfg.feature_stages,
            kd_weight=kd_cfg.kd_weight,
            kd_warmup_epochs=kd_cfg.kd_warmup_epochs,
        )
    if method == "reviewkd":
        return ReviewKD(
            feature_stages=kd_cfg.feature_stages,
            student_stage_channels=student_stage_channels,
            teacher_stage_channels=teacher_stage_channels,
            mid_channels=kd_cfg.reviewkd_mid_channels,
            kd_weight=kd_cfg.kd_weight,
            kd_warmup_epochs=kd_cfg.kd_warmup_epochs,
        )
    raise ValueError(
        f"Unknown KD method '{method}' on branch 'kd_feature'. "
        f"Supported: ['none', 'fitnet_pooled', 'fitnet', 'at', 'reviewkd']."
    )


__all__ = [
    "AttentionTransfer",
    "BaseDistiller",
    "FitNet2D",
    "FitNetPooled",
    "NullDistiller",
    "ReviewKD",
    "build_distiller",
]
