from typing import Dict

from configs.schema import OnlineKDMethodConfig
from losses.distillers.base import BaseOnlineDistiller, NullOnlineDistiller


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
    raise ValueError(
        f"Online KD method '{method}' is not available on branch 'online_kd_base'. "
        f"Switch to 'online_kd_logit' (kd, dkd), 'online_kd_relational' (rkd, sp, pkt), "
        f"or 'online_kd_feature' (fitnet_pooled, fitnet, at, reviewkd)."
    )


__all__ = ["BaseOnlineDistiller", "NullOnlineDistiller", "build_online_distiller"]
