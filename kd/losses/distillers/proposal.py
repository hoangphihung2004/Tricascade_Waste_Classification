from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from losses.distillers.base import BaseDistiller


def _zscore_logits(logits: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Zero-mean, unit-variance per-sample logit standardization (Sun et al., CVPR 2024)."""
    mean = logits.mean(dim=1, keepdim=True)
    std = logits.std(dim=1, keepdim=True).clamp_min(eps)
    return (logits - mean) / std


def _dkd_single(
    z_s: torch.Tensor,
    z_t: torch.Tensor,
    target: torch.Tensor,
    temperature: float,
    alpha: float,
    beta: float,
) -> Tuple[torch.Tensor, float, float]:
    target = target.reshape(-1)
    gt_mask = torch.zeros_like(z_s, dtype=torch.bool).scatter_(1, target.unsqueeze(1), True)
    other_mask = ~gt_mask

    ps = F.softmax(z_s / temperature, dim=1)
    pt = F.softmax(z_t / temperature, dim=1)
    ps_cat = torch.cat([(ps * gt_mask).sum(1, keepdim=True), (ps * other_mask).sum(1, keepdim=True)], dim=1)
    pt_cat = torch.cat([(pt * gt_mask).sum(1, keepdim=True), (pt * other_mask).sum(1, keepdim=True)], dim=1)
    tckd = F.kl_div(torch.log(ps_cat.clamp_min(1e-8)), pt_cat, reduction="batchmean") * (temperature * temperature)

    mask_val = -1000.0
    pt_other = F.softmax(z_t / temperature + mask_val * gt_mask.float(), dim=1)
    log_ps_other = F.log_softmax(z_s / temperature + mask_val * gt_mask.float(), dim=1)
    nckd = F.kl_div(log_ps_other, pt_other, reduction="batchmean") * (temperature * temperature)

    total = alpha * tckd + beta * nckd
    return total, float(tckd.item()), float(nckd.item())


class LSDistiller(BaseDistiller):
    """
    Logit-Standardized Decoupled Knowledge Distillation (LS-DKD).
    Solves logit-scale mismatch between NormedLinear (s=16) Teacher/Student and standard KD.
    """

    def __init__(
        self,
        temperature: float = 2.0,
        alpha: float = 0.5,
        beta: float = 4.0,
        kd_weight: float = 1.0,
        kd_warmup_epochs: int = 3,
    ) -> None:
        super().__init__(kd_weight=kd_weight, kd_warmup_epochs=kd_warmup_epochs)
        self.temperature = float(temperature)
        self.alpha = float(alpha)
        self.beta = float(beta)

    def _compute_ls_dkd(
        self,
        s_logits: torch.Tensor,
        t_logits: torch.Tensor,
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor],
        lam: float,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        z_s = _zscore_logits(s_logits)
        z_t = _zscore_logits(t_logits.detach())

        if targets_b is not None and lam < 1.0:
            loss_a, tckd_a, nckd_a = _dkd_single(z_s, z_t, targets_a, self.temperature, self.alpha, self.beta)
            loss_b, tckd_b, nckd_b = _dkd_single(z_s, z_t, targets_b, self.temperature, self.alpha, self.beta)
            loss = lam * loss_a + (1.0 - lam) * loss_b
            tckd_val = lam * tckd_a + (1.0 - lam) * tckd_b
            nckd_val = lam * nckd_a + (1.0 - lam) * nckd_b
        else:
            loss, tckd_val, nckd_val = _dkd_single(z_s, z_t, targets_a, self.temperature, self.alpha, self.beta)

        return loss, {"tckd": tckd_val, "nckd": nckd_val, "ls_dkd": float(loss.item())}

    def forward(
        self,
        s_out: Dict[str, Any],
        t_out: Dict[str, Any],
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
        epoch: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        raw_loss, stats = self._compute_ls_dkd(s_out["logits"], t_out["logits"], targets_a, targets_b, lam)
        w = self.kd_weight * self.warmup_factor(epoch)
        weighted = w * raw_loss
        stats["kd_raw"] = float(raw_loss.item())
        stats["kd_weighted"] = float(weighted.item())
        return weighted, stats


class LSFeatDistiller(LSDistiller):
    """
    LS-DKD + Spatial Cosine Feature Alignment (train-only 1x1 Conv projectors, discarded at inference).
    """

    def __init__(
        self,
        student_stage_channels: Dict[str, int],
        teacher_stage_channels: Dict[str, int],
        feature_stages: List[str],
        temperature: float = 2.0,
        alpha: float = 0.5,
        beta: float = 4.0,
        feat_weight: float = 2.0,
        kd_weight: float = 1.0,
        kd_warmup_epochs: int = 3,
    ) -> None:
        super().__init__(
            temperature=temperature,
            alpha=alpha,
            beta=beta,
            kd_weight=kd_weight,
            kd_warmup_epochs=kd_warmup_epochs,
        )
        self.feature_stages = list(feature_stages)
        self.feat_weight = float(feat_weight)
        self.projectors = nn.ModuleDict(
            {
                stage: nn.Conv2d(student_stage_channels[stage], teacher_stage_channels[stage], kernel_size=1, bias=False)
                for stage in self.feature_stages
            }
        )

    def forward(
        self,
        s_out: Dict[str, Any],
        t_out: Dict[str, Any],
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
        epoch: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        dkd_loss, stats = self._compute_ls_dkd(s_out["logits"], t_out["logits"], targets_a, targets_b, lam)

        feat_losses = []
        for stage in self.feature_stages:
            f_s = self.projectors[stage](s_out["stages"][stage])
            f_t = t_out["stages"][stage].detach()
            if f_t.shape[-2:] != f_s.shape[-2:]:
                f_t = F.adaptive_avg_pool2d(f_t, output_size=f_s.shape[-2:])
            f_s_n = F.normalize(f_s, p=2, dim=1)
            f_t_n = F.normalize(f_t, p=2, dim=1)
            feat_losses.append((1.0 - (f_s_n * f_t_n).sum(dim=1)).mean())

        feat_loss = sum(feat_losses) / max(1, len(feat_losses))
        raw_loss = dkd_loss + self.feat_weight * feat_loss
        w = self.kd_weight * self.warmup_factor(epoch)
        weighted = w * raw_loss

        stats["feat_loss"] = float(feat_loss.item())
        stats["kd_raw"] = float(raw_loss.item())
        stats["kd_weighted"] = float(weighted.item())
        return weighted, stats
