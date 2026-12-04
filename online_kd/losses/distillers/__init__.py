from typing import Dict

from configs.schema import OnlineKDMethodConfig
from losses.distillers.base import BaseOnlineDistiller, NullOnlineDistiller
from losses.distillers.logit import OnlineDKD, OnlineKD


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
    if method == "kd":
        return OnlineKD(
            temperature=kd_cfg.temperature,
            mutual=kd_cfg.mutual,
            student_kd_weight=kd_cfg.student_kd_weight,
            teacher_kd_weight=kd_cfg.teacher_kd_weight,
            kd_warmup_epochs=kd_cfg.kd_warmup_epochs,
        )
    if method == "dkd":
        return OnlineDKD(
            temperature=kd_cfg.temperature,
            alpha=kd_cfg.dkd_alpha,
            beta=kd_cfg.dkd_beta,
            mutual=kd_cfg.mutual,
            student_kd_weight=kd_cfg.student_kd_weight,
            teacher_kd_weight=kd_cfg.teacher_kd_weight,
            kd_warmup_epochs=kd_cfg.kd_warmup_epochs,
        )
    raise ValueError(
        f"Unknown Online KD method '{method}' on branch 'online_kd_logit'. Supported: ['none', 'kd', 'dkd']."
    )


__all__ = ["BaseOnlineDistiller", "NullOnlineDistiller", "OnlineDKD", "OnlineKD", "build_online_distiller"]
