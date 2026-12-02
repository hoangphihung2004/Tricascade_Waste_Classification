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
    labels_arr = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels_arr, minlength=num_classes).astype(np.float64)
    total = float(labels_arr.size)
    if total <= 0:
        raise ValueError("Cannot compute class priors from an empty training label sequence.")
    priors = np.maximum(counts / total, eps)
    return torch.tensor(np.log(priors), dtype=torch.float32)


def compute_cb_weights(
    labels: Sequence[int],
    num_classes: int,
    beta: float = 0.99,
) -> torch.Tensor:
    """
    Compute Class-Balanced effective-number weights (Cui et al., CVPR 2019) strictly
    from a fold's training labels (0% data leakage):
        E_{N_c} = (1 - beta^{N_c}) / (1 - beta)
        w_c = (1 - beta) / (1 - beta^{N_c})
    Normalized so mean(w_c) = 1.0 (sum(w_c) = num_classes) to preserve LR scale.
    """
    labels_arr = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels_arr, minlength=num_classes).astype(np.float64)
    if labels_arr.size <= 0:
        raise ValueError("Cannot compute Class-Balanced weights from an empty training label sequence.")

    safe_counts = np.maximum(counts, 1.0)
    effective_num = 1.0 - np.power(float(beta), safe_counts)
    weights = (1.0 - float(beta)) / np.maximum(effective_num, 1e-12)
    weights = weights / np.sum(weights) * float(num_classes)
    return torch.tensor(weights, dtype=torch.float32)


def _ce_loss(logits: torch.Tensor, targets: torch.Tensor, label_smoothing: float = 0.0) -> torch.Tensor:
    if targets.dim() > 1:
        targets = targets.argmax(dim=1)
    return F.cross_entropy(logits, targets.long(), label_smoothing=float(label_smoothing))


class WasteCELoss(nn.Module):
    """Standard Multi-class Cross Entropy Loss supporting both hard and Mixup/CutMix pairs."""

    def __init__(self, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.label_smoothing = float(label_smoothing)

    def compute_train_loss(
        self,
        logits: torch.Tensor,
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
    ) -> torch.Tensor:
        if targets_b is not None and lam < 1.0:
            return lam * _ce_loss(logits, targets_a, self.label_smoothing) + (1.0 - lam) * _ce_loss(
                logits, targets_b, self.label_smoothing
            )
        return _ce_loss(logits, targets_a, self.label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return _ce_loss(logits, targets, label_smoothing=0.0)


class WasteLogitAdjustedCELoss(nn.Module):
    """Logit-Adjusted Cross-Entropy Loss (Menon et al., ICLR 2021)."""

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

    def compute_train_loss(
        self,
        logits: torch.Tensor,
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
    ) -> torch.Tensor:
        adjusted_logits = logits + self.tau * self.log_prior.unsqueeze(0)
        if targets_b is not None and lam < 1.0:
            return lam * _ce_loss(adjusted_logits, targets_a, self.label_smoothing) + (1.0 - lam) * _ce_loss(
                adjusted_logits, targets_b, self.label_smoothing
            )
        return _ce_loss(adjusted_logits, targets_a, self.label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return _ce_loss(logits, targets, label_smoothing=0.0)


class WasteClassBalancedLoss(nn.Module):
    """
    Class-Balanced Loss Based on Effective Number of Samples (Cui et al., CVPR 2019).
    Supports:
      - cb_variant='softmax': Class-Balanced Softmax Cross-Entropy
      - cb_variant='focal':   Class-Balanced Focal Loss (gamma=2.0)
      - Exact Mixup/CutMix training: lam * L_cb(z, y_a) + (1 - lam) * L_cb(z, y_b)
      - Standard unweighted CE in `forward` for fair val/test loss monitoring.
    """

    def __init__(
        self,
        cb_weights: torch.Tensor,
        variant: str = "softmax",
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.variant = variant
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        self.register_buffer("cb_weights", cb_weights.float())

    def _single_cb(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.dim() > 1:
            targets = targets.argmax(dim=1)
        targets = targets.long()

        if self.variant == "softmax":
            return F.cross_entropy(
                logits,
                targets,
                weight=self.cb_weights,
                label_smoothing=self.label_smoothing,
            )

        if self.variant == "focal":
            log_probs = F.log_softmax(logits, dim=1)
            target_log_probs = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
            pt = torch.exp(target_log_probs)
            if self.label_smoothing > 0.0:
                ce = F.cross_entropy(logits, targets, reduction="none", label_smoothing=self.label_smoothing)
            else:
                ce = -target_log_probs
            focal_factor = (1.0 - pt).clamp(min=0.0).pow(self.gamma)
            alpha_t = self.cb_weights.gather(0, targets)
            return (alpha_t * focal_factor * ce).mean()

        raise ValueError(f"Unknown cb_variant='{self.variant}'. Expected 'softmax' or 'focal'.")

    def compute_train_loss(
        self,
        logits: torch.Tensor,
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
    ) -> torch.Tensor:
        if targets_b is not None and lam < 1.0:
            return lam * self._single_cb(logits, targets_a) + (1.0 - lam) * self._single_cb(logits, targets_b)
        return self._single_cb(logits, targets_a)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return _ce_loss(logits, targets, label_smoothing=0.0)


def build_loss_criterion(
    loss_config,
    train_labels: Optional[Sequence[int]],
    num_classes: int,
    device: torch.device,
) -> nn.Module:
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
        logger.info(f"Loss criterion: WasteLogitAdjustedCELoss (tau={tau}, label_smoothing={label_smoothing})")
        return criterion

    if loss_type == "class_balanced":
        if train_labels is None:
            raise ValueError("Class-Balanced Loss requires train_labels to compute per-fold effective weights.")
        cb_weights = compute_cb_weights(train_labels, num_classes=num_classes, beta=loss_config.cb_beta)
        criterion = WasteClassBalancedLoss(
            cb_weights=cb_weights,
            variant=loss_config.cb_variant,
            gamma=loss_config.cb_gamma,
            label_smoothing=label_smoothing,
        ).to(device)
        ratio = cb_weights.max().item() / max(cb_weights.min().item(), 1e-12)
        logger.info(
            f"Loss criterion: WasteClassBalancedLoss (variant={loss_config.cb_variant}, "
            f"beta={loss_config.cb_beta}, gamma={loss_config.cb_gamma}, "
            f"min_w={cb_weights.min().item():.4f}, max_w={cb_weights.max().item():.4f}, "
            f"ratio={ratio:.2f}x, label_smoothing={label_smoothing})"
        )
        return criterion

    raise ValueError(f"Unknown loss type '{loss_type}'. Expected 'ce', 'logit_adjusted_ce', or 'class_balanced'.")


def build_lr_scheduler(
    optimizer: optim.Optimizer,
    scheduler_config,
    total_epochs: int,
    base_lr: float,
) -> Optional[optim.lr_scheduler.LRScheduler]:
    if scheduler_config.type == "constant":
        logger.info(f"LR scheduler: constant (fixed lr={base_lr})")
        return None

    if scheduler_config.type == "cosine":
        warmup_epochs = min(int(scheduler_config.warmup_epochs), max(0, total_epochs - 1))
        min_lr_ratio = float(scheduler_config.min_lr) / max(float(base_lr), 1e-12)

        def lr_lambda(epoch_idx: int) -> float:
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
    mixup_alpha: float = 0.0,
    cutmix_alpha: float = 0.0,
    mix_prob: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], float, bool]:
    use_mixup = mixup_alpha > 0.0
    use_cutmix = cutmix_alpha > 0.0
    if not (use_mixup or use_cutmix) or np.random.rand() > mix_prob or images.size(0) < 2:
        return images, targets, None, 1.0, False

    if use_mixup and use_cutmix:
        mode = "cutmix" if np.random.rand() < 0.5 else "mixup"
    elif use_cutmix:
        mode = "cutmix"
    else:
        mode = "mixup"

    batch_size = images.size(0)
    perm = torch.randperm(batch_size, device=images.device)
    targets_b = targets[perm]

    if mode == "mixup":
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        mixed_images = lam * images + (1.0 - lam) * images[perm]
        return mixed_images, targets, targets_b, lam, True

    lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
    _, _, h, w = images.shape
    y1, y2, x1, x2 = _rand_bbox(h, w, lam)
    mixed_images = images.clone()
    mixed_images[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
    lam_adj = 1.0 - float((y2 - y1) * (x2 - x1)) / float(h * w)
    return mixed_images, targets, targets_b, lam_adj, True
