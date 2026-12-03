from typing import Dict

from configs.schema import KDMethodConfig
from losses.distillers.base import BaseDistiller, NullDistiller
from losses.distillers.relational import PKT, RKD, SP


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
    if method == "rkd":
        return RKD(
            w_dist=kd_cfg.rkd_w_dist,
            w_angle=kd_cfg.rkd_w_angle,
            kd_weight=kd_cfg.kd_weight,
            kd_warmup_epochs=kd_cfg.kd_warmup_epochs,
        )
    if method == "sp":
        return SP(
            kd_weight=kd_cfg.kd_weight,
            kd_warmup_epochs=kd_cfg.kd_warmup_epochs,
        )
    if method == "pkt":
        return PKT(
            kd_weight=kd_cfg.kd_weight,
            kd_warmup_epochs=kd_cfg.kd_warmup_epochs,
        )
    raise ValueError(
        f"Unknown KD method '{method}' on branch 'kd_relational'. Supported: ['none', 'rkd', 'sp', 'pkt']."
    )


__all__ = ["BaseDistiller", "NullDistiller", "PKT", "RKD", "SP", "build_distiller"]
