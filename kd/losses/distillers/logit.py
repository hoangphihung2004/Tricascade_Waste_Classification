from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from losses.distillers.base import BaseDistiller


class VanillaKD(BaseDistiller):
    """
    Hinton et al. (2015) Knowledge Distillation on logits Z (36 <-> 36).
    Naturally compatible with Mixup/CutMix since it relies only on Teacher soft targets.
    """

    def __init__(
        self,
        temperature: float = 4.0,
        kd_weight: float = 1.0,
        kd_warmup_epochs: int = 3,
    ) -> None:
        super().__init__(kd_weight=kd_weight, kd_warmup_epochs=kd_warmup_epochs)
        self.temperature = float(temperature)

    def forward(
        self,
        s_out: Dict[str, Any],
        t_out: Dict[str, Any],
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
        epoch: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        z_s = s_out["logits"]
        z_t = t_out["logits"].detach()
        T = self.temperature

        log_p_s = F.log_softmax(z_s / T, dim=1)
        p_t = F.softmax(z_t / T, dim=1)
        raw_loss = F.kl_div(log_p_s, p_t, reduction="batchmean") * (T * T)

        weight = self.kd_weight * self.warmup_factor(epoch)
        weighted = weight * raw_loss
        return weighted, {
            "kd_raw": float(raw_loss.detach().item()),
            "kd_weighted": float(weighted.detach().item()),
        }


def _get_gt_mask(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target = target.reshape(-1)
    return torch.zeros_like(logits, dtype=torch.bool).scatter_(1, target.unsqueeze(1), True)


def _get_other_mask(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target = target.reshape(-1)
    return torch.ones_like(logits, dtype=torch.bool).scatter_(1, target.unsqueeze(1), False)


def _cat_mask(t: torch.Tensor, mask1: torch.Tensor, mask2: torch.Tensor) -> torch.Tensor:
    t1 = (t * mask1).sum(dim=1, keepdim=True)
    t2 = (t * mask2).sum(dim=1, keepdim=True)
    return torch.cat([t1, t2], dim=1)


class DKD(BaseDistiller):
    """
    Decoupled Knowledge Distillation (Zhao et al., CVPR 2022 — official mdistiller formulation),
    extended cleanly for Mixup/CutMix batches:
      L_DKD = lam * DKD(z_s, z_t, y_a) + (1 - lam) * DKD(z_s, z_t, y_b).
    """

    def __init__(
        self,
        temperature: float = 4.0,
        alpha: float = 1.0,
        beta: float = 2.0,
        kd_weight: float = 1.0,
        kd_warmup_epochs: int = 3,
    ) -> None:
        super().__init__(kd_weight=kd_weight, kd_warmup_epochs=kd_warmup_epochs)
        self.temperature = float(temperature)
        self.alpha = float(alpha)
        self.beta = float(beta)

    def _dkd_single(
        self,
        logits_student: torch.Tensor,
        logits_teacher: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        T = self.temperature
        gt_mask = _get_gt_mask(logits_student, target)
        other_mask = _get_other_mask(logits_student, target)

        pred_student = F.softmax(logits_student / T, dim=1)
        pred_teacher = F.softmax(logits_teacher / T, dim=1)

        pred_student_cat = _cat_mask(pred_student, gt_mask, other_mask)
        pred_teacher_cat = _cat_mask(pred_teacher, gt_mask, other_mask)

        log_pred_student_cat = torch.log(pred_student_cat.clamp_min(1e-8))
        tckd_loss = F.kl_div(log_pred_student_cat, pred_teacher_cat, reduction="batchmean") * (T * T)

        # Mask out target class logits before computing Non-Target Class KD (NCKD)
        mask_val = -1000.0
        pred_teacher_part2 = F.softmax(logits_teacher / T + mask_val * gt_mask.float(), dim=1)
        log_pred_student_part2 = F.log_softmax(logits_student / T + mask_val * gt_mask.float(), dim=1)
        nckd_loss = F.kl_div(log_pred_student_part2, pred_teacher_part2, reduction="batchmean") * (T * T)

        return self.alpha * tckd_loss + self.beta * nckd_loss

    def forward(
        self,
        s_out: Dict[str, Any],
        t_out: Dict[str, Any],
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
        epoch: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        z_s = s_out["logits"]
        z_t = t_out["logits"].detach()

        if targets_b is not None and lam < 1.0:
            raw_loss = lam * self._dkd_single(z_s, z_t, targets_a) + (1.0 - lam) * self._dkd_single(z_s, z_t, targets_b)
        else:
            raw_loss = self._dkd_single(z_s, z_t, targets_a)

        weight = self.kd_weight * self.warmup_factor(epoch)
        weighted = weight * raw_loss
        return weighted, {
            "kd_raw": float(raw_loss.detach().item()),
            "kd_weighted": float(weighted.detach().item()),
        }
