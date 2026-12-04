from typing import Dict

from configs.schema import OnlineKDMethodConfig
from losses.distillers.base import BaseOnlineDistiller, NullOnlineDistiller
from losses.distillers.feature import (
    OnlineAttentionTransfer,
    OnlineFitNet2D,
    OnlineFitNetPooled,
    OnlineReviewKD,
)


def build_online_distiller(
    kd_cfg: OnlineKDMethodConfig,
    student_stage_channels: Dict[str, int],
    teacher_stage_channels: Dict[str, int],
    student_pre_logits_dim: int,
    teacher_pre_logits_dim: int,
) -> BaseOnlineDistiller:
    method = kd_cfg.method.lower().strip()
    if method == "none":
        return NullOnlineDistiller()
    if method == "fitnet_pooled":
        return OnlineFitNetPooled(
            student_dim=student_pre_logits_dim,
            teacher_dim=teacher_pre_logits_dim,
            loss_mode=kd_cfg.fitnet_pooled_loss,
            student_kd_weight=kd_cfg.student_kd_weight,
            kd_warmup_epochs=kd_cfg.kd_warmup_epochs,
        )
    if method == "fitnet":
        return OnlineFitNet2D(
            feature_stages=kd_cfg.feature_stages,
            student_stage_channels=student_stage_channels,
            teacher_stage_channels=teacher_stage_channels,
            student_kd_weight=kd_cfg.student_kd_weight,
            kd_warmup_epochs=kd_cfg.kd_warmup_epochs,
        )
    if method == "at":
        return OnlineAttentionTransfer(
            feature_stages=kd_cfg.feature_stages,
            mutual=kd_cfg.mutual,
            student_kd_weight=kd_cfg.student_kd_weight,
            teacher_kd_weight=kd_cfg.teacher_kd_weight,
            kd_warmup_epochs=kd_cfg.kd_warmup_epochs,
        )
    if method == "reviewkd":
        return OnlineReviewKD(
            feature_stages=kd_cfg.feature_stages,
            student_stage_channels=student_stage_channels,
            teacher_stage_channels=teacher_stage_channels,
            mid_channels=kd_cfg.reviewkd_mid_channels,
            student_kd_weight=kd_cfg.student_kd_weight,
            kd_warmup_epochs=kd_cfg.kd_warmup_epochs,
        )
    raise ValueError(
        f"Unknown Online KD method '{method}' on branch 'online_kd_feature'. "
        f"Supported: ['none', 'fitnet_pooled', 'fitnet', 'at', 'reviewkd']."
    )


__all__ = [
    "BaseOnlineDistiller",
    "NullOnlineDistiller",
    "OnlineAttentionTransfer",
    "OnlineFitNet2D",
    "OnlineFitNetPooled",
    "OnlineReviewKD",
    "build_online_distiller",
]
