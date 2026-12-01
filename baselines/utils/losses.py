import logging
import math
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

logger = logging.getLogger(__name__)


def compute_log_prior(labels: Sequence[int], num_classes: int, eps: float = 1e-12) -> torch.Tensor:
    """
    Compute log class prior log(pi_c) = log(N_c / N_train) strictly from a fold's
    training labels (0% data leakage).
    """
    labels_arr = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels_arr, minlength=num_classes).astype(np.float64)
    total = float(labels_arr.size)
    if total <= 0:
        raise ValueError("Cannot compute class priors from an empty training label sequence.")
    priors = np.maximum(counts / total, eps)
    return torch.tensor(np.log(priors), dtype=torch.float32)


def _soft_or_hard_ce(logits: torch.Tensor, targets: torch.Tensor, label_smoothing: float = 0.0) -> torch.Tensor:
    """Compute Cross-Entropy supporting both integer class indices and Mixup/CutMix soft targets."""
    if targets.dim() == 2 and targets.is_floating_point():
        log_probs = F.log_softmax(logits, dim=1)
        if label_smoothing > 0.0:
            num_classes = logits.size(1)
            targets = targets * (1.0 - label_smoothing) + label_smoothing / float(num_classes)
        return -(targets * log_probs).sum(dim=1).mean()

    if targets.dim() > 1:
        targets = targets.argmax(dim=1)
    return F.cross_entropy(logits, targets.long(), label_smoothing=float(label_smoothing))


class WasteCELoss(nn.Module):
    """Standard Multi-class Cross Entropy Loss (supports both hard labels and Mixup/CutMix soft targets)."""

    def __init__(self, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.label_smoothing = float(label_smoothing)

    def compute_train_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return _soft_or_hard_ce(logits, targets, label_smoothing=self.label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return _soft_or_hard_ce(logits, targets, label_smoothing=self.label_smoothing)


class WasteLogitAdjustedCELoss(nn.Module):
    """
    Logit-Adjusted Cross-Entropy Loss (Menon et al., ICLR 2021):
      - Training (`compute_train_loss`): CE(logits + tau * log_prior, targets)
        (supports both hard integer targets and soft Mixup/CutMix targets).
      - Validation / Test (`forward`): standard CE on raw logits `logits`, since the
        trained model directly produces prior-balanced logits at inference time.
    """

    def __init__(
        self,
        log_prior: torch.Tensor,
        tau: float = 0.5,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.tau = float(tau)
        self.label_smoothing = float(label_smoothing)
        self.register_buffer("log_prior", log_prior.float())

    def compute_train_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        adjusted_logits = logits + self.tau * self.log_prior.unsqueeze(0)
        return _soft_or_hard_ce(adjusted_logits, targets, label_smoothing=self.label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return _soft_or_hard_ce(logits, targets, label_smoothing=0.0)


def build_loss_criterion(
    loss_config,
    train_labels: Optional[Sequence[int]],
    num_classes: int,
    device: torch.device,
) -> nn.Module:
    """Factory creating the configured loss criterion on the target device."""
    loss_type = loss_config.type
    label_smoothing = float(loss_config.label_smoothing)

    if loss_type == "ce":
        criterion: nn.Module = WasteCELoss(label_smoothing=label_smoothing).to(device)
        logger.info(f"Loss criterion: WasteCELoss (label_smoothing={label_smoothing})")
        return criterion

    if loss_type == "logit_adjusted_ce":
        if train_labels is None:
            raise ValueError("Logit-Adjusted CE requires train_labels to compute per-fold class priors.")
        log_prior = compute_log_prior(train_labels, num_classes=num_classes)
        tau = float(loss_config.tau)
        criterion = WasteLogitAdjustedCELoss(
            log_prior=log_prior,
            tau=tau,
            label_smoothing=label_smoothing,
        ).to(device)
        logger.info(
            f"Loss criterion: WasteLogitAdjustedCELoss (tau={tau}, "
            f"min_prior={torch.exp(log_prior).min().item():.5f}, "
            f"max_prior={torch.exp(log_prior).max().item():.5f}, "
            f"label_smoothing={label_smoothing})"
        )
        return criterion

    raise ValueError(f"Unknown loss type '{loss_type}'. Expected 'ce' or 'logit_adjusted_ce'.")


def build_lr_scheduler(
    optimizer: optim.Optimizer,
    scheduler_config,
    total_epochs: int,
    base_lr: float,
) -> Optional[optim.lr_scheduler.LRScheduler]:
    """Build optional epoch-level LR scheduler ('constant' -> None, 'cosine' -> Linear Warmup + Cosine)."""
    if scheduler_config.type == "constant":
        logger.info(f"LR scheduler: constant (fixed lr={base_lr})")
        return None

    if scheduler_config.type == "cosine":
        warmup_epochs = min(int(scheduler_config.warmup_epochs), max(0, total_epochs - 1))
        min_lr_ratio = float(scheduler_config.min_lr) / max(float(base_lr), 1e-12)

        def lr_lambda(epoch_idx: int) -> float:
            # epoch_idx is 0-based (0 .. total_epochs - 1)
            if warmup_epochs > 0 and epoch_idx < warmup_epochs:
                return min_lr_ratio + (1.0 - min_lr_ratio) * float(epoch_idx + 1) / float(warmup_epochs)
            decay_epochs = max(1, total_epochs - warmup_epochs)
            progress = min(1.0, float(epoch_idx - warmup_epochs) / float(decay_epochs))
            cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_factor

        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        logger.info(
            f"LR scheduler: cosine (warmup_epochs={warmup_epochs}, "
            f"base_lr={base_lr}, min_lr={scheduler_config.min_lr}, total_epochs={total_epochs})"
        )
        return scheduler

    raise ValueError(f"Unknown scheduler type '{scheduler_config.type}'. Expected 'constant' or 'cosine'.")


def _rand_bbox(height: int, width: int, lam: float) -> Tuple[int, int, int, int]:
    cut_rat = math.sqrt(max(0.0, 1.0 - lam))
    cut_w = int(width * cut_rat)
    cut_h = int(height * cut_rat)

    cx = int(np.random.randint(width))
    cy = int(np.random.randint(height))

    x1 = max(0, cx - cut_w // 2)
    y1 = max(0, cy - cut_h // 2)
    x2 = min(width, cx + cut_w // 2)
    y2 = min(height, cy + cut_h // 2)
    return y1, y2, x1, x2


def apply_mixup_cutmix(
    images: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    mixup_alpha: float = 0.0,
    cutmix_alpha: float = 0.0,
    mix_prob: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, bool]:
    """
    Apply batch-level Mixup and/or CutMix returning (mixed_images, soft_or_hard_targets, applied).
    Disabled cleanly when both mixup_alpha == 0 and cutmix_alpha == 0.
    """
    use_mixup = mixup_alpha > 0.0
    use_cutmix = cutmix_alpha > 0.0
    if not (use_mixup or use_cutmix) or np.random.rand() > mix_prob or images.size(0) < 2:
        return images, targets, False

    if use_mixup and use_cutmix:
        mode = "cutmix" if np.random.rand() < 0.5 else "mixup"
    elif use_cutmix:
        mode = "cutmix"
    else:
        mode = "mixup"

    batch_size = images.size(0)
    perm = torch.randperm(batch_size, device=images.device)
    targets_onehot = F.one_hot(targets.long(), num_classes=num_classes).float()

    if mode == "mixup":
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        mixed_images = lam * images + (1.0 - lam) * images[perm]
        mixed_targets = lam * targets_onehot + (1.0 - lam) * targets_onehot[perm]
        return mixed_images, mixed_targets, True

    # CutMix
    lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
    _, _, h, w = images.shape
    y1, y2, x1, x2 = _rand_bbox(h, w, lam)
    mixed_images = images.clone()
    mixed_images[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
    lam_adj = 1.0 - float((y2 - y1) * (x2 - x1)) / float(h * w)
    mixed_targets = lam_adj * targets_onehot + (1.0 - lam_adj) * targets_onehot[perm]
    return mixed_images, mixed_targets, True
