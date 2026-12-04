from typing import Dict

from configs.schema import OnlineKDMethodConfig
from losses.distillers.base import BaseOnlineDistiller, NullOnlineDistiller
from losses.distillers.relational import OnlinePKT, OnlineRKD, OnlineSP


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
    if method == "rkd":
        return OnlineRKD(
            w_dist=kd_cfg.rkd_w_dist,
            w_angle=kd_cfg.rkd_w_angle,
            mutual=kd_cfg.mutual,
            student_kd_weight=kd_cfg.student_kd_weight,
            teacher_kd_weight=kd_cfg.teacher_kd_weight,
            kd_warmup_epochs=kd_cfg.kd_warmup_epochs,
        )
    if method == "sp":
        return OnlineSP(
            mutual=kd_cfg.mutual,
            student_kd_weight=kd_cfg.student_kd_weight,
            teacher_kd_weight=kd_cfg.teacher_kd_weight,
            kd_warmup_epochs=kd_cfg.kd_warmup_epochs,
        )
    if method == "pkt":
        return OnlinePKT(
            mutual=kd_cfg.mutual,
            student_kd_weight=kd_cfg.student_kd_weight,
            teacher_kd_weight=kd_cfg.teacher_kd_weight,
            kd_warmup_epochs=kd_cfg.kd_warmup_epochs,
        )
    raise ValueError(
        f"Unknown Online KD method '{method}' on branch 'online_kd_relational'. Supported: ['none', 'rkd', 'sp', 'pkt']."
    )


__all__ = [
    "BaseOnlineDistiller",
    "NullOnlineDistiller",
    "OnlinePKT",
    "OnlineRKD",
    "OnlineSP",
    "build_online_distiller",
]
