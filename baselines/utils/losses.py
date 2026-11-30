import logging
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def compute_class_weights(
    labels: Sequence[int],
    num_classes: int,
    mode: str = "balanced",
) -> Optional[torch.Tensor]:
    """
    Compute per-class weights strictly from a fold's training labels (0% data leakage).

    Modes:
      - 'none':     returns None (uniform weight = 1.0).
      - 'balanced': N / (C * N_c), identical to sklearn balanced class weights.
      - 'sqrt_inv': sqrt(N / (C * N_c)), normalized so mean weight across classes = 1.0.
    """
    if mode == "none":
        return None

    labels_arr = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels_arr, minlength=num_classes).astype(np.float64)
    total = float(labels_arr.size)

    if total <= 0:
        raise ValueError("Cannot compute class weights from an empty training label sequence.")

    safe_counts = np.maximum(counts, 1.0)
    balanced = total / (float(num_classes) * safe_counts)

    if mode == "balanced":
        weights = balanced
    elif mode == "sqrt_inv":
        weights = np.sqrt(balanced)
        weights = weights / np.mean(weights)
    else:
        raise ValueError(f"Unsupported weight_mode='{mode}'. Expected 'none', 'balanced', or 'sqrt_inv'.")

    return torch.tensor(weights, dtype=torch.float32)


class WasteCELoss(nn.Module):
    """Standard Multi-class Cross Entropy Loss for 36-class waste classification."""

    def __init__(self, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(label_smoothing=float(label_smoothing))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.dim() > 1:
            targets = targets.argmax(dim=1)
        return self.criterion(logits, targets.long())


class WasteWeightedCELoss(nn.Module):
    """Class-Weighted Multi-class Cross Entropy Loss for imbalanced 36-class waste classification."""

    def __init__(self, class_weights: torch.Tensor, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(
            weight=class_weights.float(),
            label_smoothing=float(label_smoothing),
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.dim() > 1:
            targets = targets.argmax(dim=1)
        return self.criterion(logits, targets.long())


class WasteFocalLoss(nn.Module):
    """
    Multi-class Focal Loss (Lin et al., ICCV 2017):
        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    Supports optional per-class alpha weights and optional label smoothing.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.dim() > 1:
            targets = targets.argmax(dim=1)
        targets = targets.long()

        log_probs = F.log_softmax(logits, dim=1)
        target_log_probs = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = torch.exp(target_log_probs)

        if self.label_smoothing > 0.0:
            ce = F.cross_entropy(logits, targets, reduction="none", label_smoothing=self.label_smoothing)
        else:
            ce = -target_log_probs

        focal_factor = (1.0 - pt).clamp(min=0.0).pow(self.gamma)
        loss = focal_factor * ce

        if self.alpha is not None:
            alpha_t = self.alpha.gather(0, targets)
            loss = alpha_t * loss

        return loss.mean()


def build_loss_criterion(
    loss_config,
    train_labels: Optional[Sequence[int]],
    num_classes: int,
    device: torch.device,
) -> nn.Module:
    """Factory creating the configured loss criterion on the target device."""
    loss_type = loss_config.type
    weight_mode = loss_config.weight_mode
    gamma = float(loss_config.gamma)
    label_smoothing = float(loss_config.label_smoothing)

    if loss_type == "ce":
        criterion: nn.Module = WasteCELoss(label_smoothing=label_smoothing)
        logger.info(f"Loss criterion: WasteCELoss (label_smoothing={label_smoothing})")
        return criterion.to(device)

    if loss_type == "weighted_ce":
        if train_labels is None:
            raise ValueError("WeightedCE requires train_labels to compute per-fold class weights.")
        effective_mode = "balanced" if weight_mode == "none" else weight_mode
        weights = compute_class_weights(train_labels, num_classes=num_classes, mode=effective_mode)
        assert weights is not None
        criterion = WasteWeightedCELoss(class_weights=weights, label_smoothing=label_smoothing)
        logger.info(
            f"Loss criterion: WasteWeightedCELoss (weight_mode={effective_mode}, "
            f"min_w={weights.min().item():.4f}, max_w={weights.max().item():.4f}, "
            f"mean_w={weights.mean().item():.4f}, label_smoothing={label_smoothing})"
        )
        return criterion.to(device)

    if loss_type == "focal":
        alpha = None
        if weight_mode != "none":
            if train_labels is None:
                raise ValueError("Alpha-weighted FocalLoss requires train_labels to compute per-fold class weights.")
            alpha = compute_class_weights(train_labels, num_classes=num_classes, mode=weight_mode)
            assert alpha is not None
            # Normalize alpha to mean 1.0 for stable loss magnitude with lr=1e-4
            alpha = alpha / alpha.mean()
            alpha_info = f"weight_mode={weight_mode}, min_a={alpha.min().item():.4f}, max_a={alpha.max().item():.4f}"
        else:
            alpha_info = "alpha=1.0 (unweighted)"

        criterion = WasteFocalLoss(gamma=gamma, alpha=alpha, label_smoothing=label_smoothing)
        logger.info(f"Loss criterion: WasteFocalLoss (gamma={gamma}, {alpha_info}, label_smoothing={label_smoothing})")
        return criterion.to(device)

    raise ValueError(f"Unknown loss type '{loss_type}'. Expected 'ce', 'weighted_ce', or 'focal'.")
