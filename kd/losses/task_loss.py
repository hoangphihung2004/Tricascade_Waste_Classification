import logging
import math
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from configs.schema import LossConfig, SchedulerConfig

logger = logging.getLogger(__name__)


def compute_ldam_margins(
    labels: Sequence[int],
    num_classes: int,
    max_m: float = 0.5,
) -> Tuple[torch.Tensor, np.ndarray]:
    """Compute per-class LDAM margins m_c = C / n_c^(1/4), normalized so max(m_c) == max_m."""
    labels_arr = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels_arr, minlength=num_classes).astype(np.float64)
    if labels_arr.size <= 0:
        raise ValueError("Cannot compute LDAM margins from an empty training label sequence.")
    safe_counts = np.maximum(counts, 1.0)
    m_list = 1.0 / np.power(safe_counts, 0.25)
    m_list = m_list * (float(max_m) / float(np.max(m_list)))
    return torch.tensor(m_list, dtype=torch.float32), counts


def compute_effective_num_weights(
    counts: np.ndarray,
    beta: float = 0.999,
) -> torch.Tensor:
    effective_num = 1.0 - np.power(float(beta), np.maximum(counts, 1.0))
    weights = (1.0 - float(beta)) / np.maximum(effective_num, 1e-12)
    weights = weights / np.sum(weights) * float(len(counts))
    return torch.tensor(weights, dtype=torch.float32)


class WasteLDAMLoss(nn.Module):
    """
    Mixup-compatible LDAM Loss (Cao et al., NeurIPS 2019), identical to teacher_ldam.
    Expects scaled cosine logits z = scale * cos(theta) from NormedLinear.
    """

    def __init__(
        self,
        margins: torch.Tensor,
        scale: float = 16.0,
        use_drw: bool = False,
        drw_start_epoch: int = 5,
        drw_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.register_buffer("margins", margins.float())
        self.scale = float(scale)
        self.use_drw = bool(use_drw)
        self.drw_start_epoch = int(drw_start_epoch)
        self._drw_active = False
        if drw_weights is not None:
            self.register_buffer("drw_weights", drw_weights.float())
        else:
            self.drw_weights = None

    def set_epoch(self, epoch: int) -> None:
        if self.use_drw and self.drw_weights is not None:
            should_be_active = epoch >= self.drw_start_epoch
            if should_be_active and not self._drw_active:
                logger.info(
                    f"LDAM-DRW activated at epoch {epoch} (drw_start_epoch={self.drw_start_epoch})."
                )
            self._drw_active = should_be_active

    def _active_weight(self) -> Optional[torch.Tensor]:
        if self.use_drw and self._drw_active and self.drw_weights is not None:
            return self.drw_weights
        return None

    def _ldam_single(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        margins_on_dev = self.margins.to(device=logits.device, dtype=logits.dtype)
        batch_m = margins_on_dev[targets] * self.scale
        adjusted_logits = logits.clone()
        row_idx = torch.arange(logits.size(0), device=logits.device)
        adjusted_logits[row_idx, targets] = adjusted_logits[row_idx, targets] - batch_m
        weight = self._active_weight()
        if weight is not None:
            weight = weight.to(device=logits.device, dtype=logits.dtype)
        return F.cross_entropy(adjusted_logits, targets, weight=weight)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
        apply_margin: bool = True,
    ) -> torch.Tensor:
        if not apply_margin:
            return F.cross_entropy(logits, targets)
        if targets_b is not None and lam < 1.0:
            return lam * self._ldam_single(logits, targets) + (1.0 - lam) * self._ldam_single(logits, targets_b)
        return self._ldam_single(logits, targets)


def build_task_criterion(
    loss_cfg: LossConfig,
    train_labels: Sequence[int],
    num_classes: int,
    device: torch.device,
) -> nn.Module:
    if loss_cfg.type == "ldam":
        margins, counts = compute_ldam_margins(train_labels, num_classes=num_classes, max_m=loss_cfg.max_m)
        drw_w = compute_effective_num_weights(counts, beta=loss_cfg.drw_beta) if loss_cfg.use_drw else None
        criterion = WasteLDAMLoss(
            margins=margins,
            scale=loss_cfg.scale,
            use_drw=loss_cfg.use_drw,
            drw_start_epoch=loss_cfg.drw_start_epoch,
            drw_weights=drw_w,
        ).to(device)
        logger.info(
            f"Built Student Task Loss: WasteLDAMLoss (max_m={loss_cfg.max_m}, scale={loss_cfg.scale}, "
            f"use_drw={loss_cfg.use_drw}, margin_range=[{margins.min():.4f}, {margins.max():.4f}])"
        )
        return criterion

    if loss_cfg.type == "ce":
        logger.info(f"Built Student Task Loss: CrossEntropyLoss (label_smoothing={loss_cfg.label_smoothing})")
        return nn.CrossEntropyLoss(label_smoothing=loss_cfg.label_smoothing)

    raise ValueError(f"Unsupported loss.type='{loss_cfg.type}'")


def build_lr_scheduler(
    optimizer: optim.Optimizer,
    scheduler_cfg: SchedulerConfig,
    total_epochs: int,
    base_lr: float,
    steps_per_epoch: int = 1,
) -> Optional[optim.lr_scheduler.LRScheduler]:
    if scheduler_cfg.type == "constant":
        return None
    if scheduler_cfg.type == "onecycle":
        sched = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=float(base_lr),
            epochs=max(1, int(total_epochs)),
            steps_per_epoch=max(1, int(steps_per_epoch)),
            pct_start=float(scheduler_cfg.pct_start),
            anneal_strategy="cos",
            div_factor=float(scheduler_cfg.div_factor),
            final_div_factor=float(scheduler_cfg.final_div_factor),
        )
        init_lr = float(base_lr) / float(scheduler_cfg.div_factor)
        end_lr = init_lr / float(scheduler_cfg.final_div_factor)
        logger.info(
            f"Built OneCycleLR: init_lr={init_lr:.2e} -> max_lr={base_lr:.2e} -> min_lr={end_lr:.2e} "
            f"(epochs={total_epochs}, steps/ep={steps_per_epoch}, pct_start={scheduler_cfg.pct_start}, "
            f"div={scheduler_cfg.div_factor}, final_div={scheduler_cfg.final_div_factor})"
        )
        return sched
    if scheduler_cfg.type == "cosine":
        warmup_epochs = max(0, int(scheduler_cfg.warmup_epochs))
        min_lr_ratio = float(scheduler_cfg.min_lr) / max(float(base_lr), 1e-12)
        total_epochs = max(1, int(total_epochs))

        def _lr_lambda(epoch: int) -> float:
            if warmup_epochs > 0 and epoch < warmup_epochs:
                return float(epoch + 1) / float(warmup_epochs)
            if total_epochs <= warmup_epochs:
                return 1.0
            progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
            progress = min(max(progress, 0.0), 1.0)
            cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_factor

        return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    raise ValueError(f"Unsupported scheduler.type='{scheduler_cfg.type}'")
