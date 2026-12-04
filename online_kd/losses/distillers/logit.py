from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from losses.distillers.base import BaseOnlineDistiller


def _kl_div_t(logits_learner: torch.Tensor, logits_peer_detached: torch.Tensor, temperature: float) -> torch.Tensor:
    log_p = F.log_softmax(logits_learner / temperature, dim=1)
    q = F.softmax(logits_peer_detached / temperature, dim=1)
    return F.kl_div(log_p, q, reduction="batchmean") * (temperature * temperature)


class OnlineKD(BaseOnlineDistiller):
    """
    Online Logit KD / Deep Mutual Learning (Zhang et al., CVPR 2018):
      - Student learns from Teacher.detach()
      - If mutual=True, Teacher also learns from Student.detach()
    """

    def __init__(
        self,
        temperature: float = 4.0,
        mutual: bool = True,
        student_kd_weight: float = 1.0,
        teacher_kd_weight: float = 0.5,
        kd_warmup_epochs: int = 3,
    ) -> None:
        super().__init__(
            mutual=mutual,
            student_kd_weight=student_kd_weight,
            teacher_kd_weight=teacher_kd_weight,
            kd_warmup_epochs=kd_warmup_epochs,
        )
        self.temperature = float(temperature)

    def forward(
        self,
        s_out: Dict[str, Any],
        t_out: Dict[str, Any],
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
        epoch: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        z_s = s_out["logits"]
        z_t = t_out["logits"]
        w = self.warmup_factor(epoch)

        loss_s = w * self.student_kd_weight * _kl_div_t(z_s, z_t.detach(), self.temperature)
        if self.mutual and self.teacher_kd_weight > 0.0:
            loss_t = w * self.teacher_kd_weight * _kl_div_t(z_t, z_s.detach(), self.temperature)
        else:
            loss_t = z_t.new_zeros(())

        return loss_s, loss_t, {
            "kd_s": float(loss_s.detach().item()),
            "kd_t": float(loss_t.detach().item()),
        }


def _get_gt_mask(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target = target.reshape(-1)
    return torch.zeros_like(logits, dtype=torch.bool).scatter_(1, target.unsqueeze(1), True)


def _get_other_mask(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target = target.reshape(-1)
    return torch.ones_like(logits, dtype=torch.bool).scatter_(1, target.unsqueeze(1), False)


def _cat_mask(t: torch.Tensor, mask1: torch.Tensor, mask2: torch.Tensor) -> torch.Tensor:
    return torch.cat([(t * mask1).sum(dim=1, keepdim=True), (t * mask2).sum(dim=1, keepdim=True)], dim=1)


def _dkd_single(
    logits_learner: torch.Tensor,
    logits_peer_detached: torch.Tensor,
    target: torch.Tensor,
    temperature: float,
    alpha: float,
    beta: float,
) -> torch.Tensor:
    gt_mask = _get_gt_mask(logits_learner, target)
    other_mask = _get_other_mask(logits_learner, target)

    pred_l = F.softmax(logits_learner / temperature, dim=1)
    pred_p = F.softmax(logits_peer_detached / temperature, dim=1)

    pred_l_cat = _cat_mask(pred_l, gt_mask, other_mask)
    pred_p_cat = _cat_mask(pred_p, gt_mask, other_mask)

    tckd = F.kl_div(torch.log(pred_l_cat.clamp_min(1e-8)), pred_p_cat, reduction="batchmean") * (temperature * temperature)

    mask_val = -1000.0
    pred_p_other = F.softmax(logits_peer_detached / temperature + mask_val * gt_mask.float(), dim=1)
    log_pred_l_other = F.log_softmax(logits_learner / temperature + mask_val * gt_mask.float(), dim=1)
    nckd = F.kl_div(log_pred_l_other, pred_p_other, reduction="batchmean") * (temperature * temperature)

    return alpha * tckd + beta * nckd


class OnlineDKD(BaseOnlineDistiller):
    """Online Decoupled Knowledge Distillation (Mixup/CutMix compatible, optional mutual DML)."""

    def __init__(
        self,
        temperature: float = 4.0,
        alpha: float = 1.0,
        beta: float = 2.0,
        mutual: bool = True,
        student_kd_weight: float = 1.0,
        teacher_kd_weight: float = 0.5,
        kd_warmup_epochs: int = 3,
    ) -> None:
        super().__init__(
            mutual=mutual,
            student_kd_weight=student_kd_weight,
            teacher_kd_weight=teacher_kd_weight,
            kd_warmup_epochs=kd_warmup_epochs,
        )
        self.temperature = float(temperature)
        self.alpha = float(alpha)
        self.beta = float(beta)

    def _dkd_mixup(
        self,
        z_learner: torch.Tensor,
        z_peer_det: torch.Tensor,
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor],
        lam: float,
    ) -> torch.Tensor:
        if targets_b is not None and lam < 1.0:
            return lam * _dkd_single(z_learner, z_peer_det, targets_a, self.temperature, self.alpha, self.beta) + (
                1.0 - lam
            ) * _dkd_single(z_learner, z_peer_det, targets_b, self.temperature, self.alpha, self.beta)
        return _dkd_single(z_learner, z_peer_det, targets_a, self.temperature, self.alpha, self.beta)

    def forward(
        self,
        s_out: Dict[str, Any],
        t_out: Dict[str, Any],
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
        epoch: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        z_s = s_out["logits"]
        z_t = t_out["logits"]
        w = self.warmup_factor(epoch)

        loss_s = w * self.student_kd_weight * self._dkd_mixup(z_s, z_t.detach(), targets_a, targets_b, lam)
        if self.mutual and self.teacher_kd_weight > 0.0:
            loss_t = w * self.teacher_kd_weight * self._dkd_mixup(z_t, z_s.detach(), targets_a, targets_b, lam)
        else:
            loss_t = z_t.new_zeros(())

        return loss_s, loss_t, {
            "kd_s": float(loss_s.detach().item()),
            "kd_t": float(loss_t.detach().item()),
        }
