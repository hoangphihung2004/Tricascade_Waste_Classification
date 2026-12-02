import logging
import math
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

logger = logging.getLogger(__name__)


class NormedLinear(nn.Module):
    """
    Cosine Classifier (NormedLinear) from LDAM (Cao et al., NeurIPS 2019).
    Normalizes both input features and class weights to unit L2 norm, then scales by `scale`.
    """

    def __init__(self, in_features: int, out_features: int, scale: float = 16.0) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.scale = float(scale)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, p=2, dim=-1)
        w_norm = F.normalize(self.weight, p=2, dim=-1)
        return self.scale * F.linear(x_norm, w_norm)


def replace_classifier_with_cosine_head(
    model: nn.Module,
    num_classes: int,
    scale: float = 16.0,
) -> Tuple[bool, str]:
    """Locate the final nn.Linear(in_features, num_classes) and replace it with NormedLinear."""
    last_name: Optional[str] = None
    last_module: Optional[nn.Linear] = None
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and module.out_features == num_classes:
            last_name = name
            last_module = module

    if last_name is None or last_module is None:
        logger.warning(
            f"Could not find final nn.Linear(out_features={num_classes}) to replace with Cosine head."
        )
        return False, "unchanged"

    parts = last_name.split(".")
    parent: nn.Module = model
    for attr in parts[:-1]:
        parent = getattr(parent, attr)

    device = last_module.weight.device
    dtype = last_module.weight.dtype
    cosine_head = NormedLinear(
        in_features=last_module.in_features,
        out_features=last_module.out_features,
        scale=scale,
    ).to(device=device, dtype=dtype)
    setattr(parent, parts[-1], cosine_head)
    desc = f"{last_name} ({last_module.in_features} -> {num_classes}, scale={scale})"
    logger.info(f"Replaced final classifier with Cosine NormedLinear head: {desc}")
    return True, desc


def compute_log_prior(labels: Sequence[int], num_classes: int, eps: float = 1e-12) -> torch.Tensor:
    labels_arr = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels_arr, minlength=num_classes).astype(np.float64)
    total = float(labels_arr.size)
    if total <= 0:
        raise ValueError("Cannot compute class priors from an empty training label sequence.")
    priors = np.maximum(counts / total, eps)
    return torch.tensor(np.log(priors), dtype=torch.float32)


def compute_ldam_margins(
    labels: Sequence[int],
    num_classes: int,
    max_m: float = 0.5,
) -> Tuple[torch.Tensor, np.ndarray]:
    labels_arr = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels_arr, minlength=num_classes).astype(np.float64)
    if labels_arr.size <= 0:
        raise ValueError("Cannot compute LDAM margins from an empty training label sequence.")
    safe_counts = np.maximum(counts, 1.0)
    m_list = 1.0 / np.power(safe_counts, 0.25)
    m_list = m_list * (float(max_m) / float(np.max(m_list)))
    return torch.tensor(m_list, dtype=torch.float32), safe_counts


def compute_drw_weights(counts: np.ndarray, beta: float = 0.999) -> torch.Tensor:
    effective_num = 1.0 - np.power(float(beta), counts)
    weights = (1.0 - float(beta)) / np.maximum(effective_num, 1e-12)
    weights = weights / np.sum(weights) * float(len(counts))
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
        epoch: int = 1,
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
        epoch: int = 1,
    ) -> torch.Tensor:
        adjusted_logits = logits + self.tau * self.log_prior.unsqueeze(0)
        if targets_b is not None and lam < 1.0:
            return lam * _ce_loss(adjusted_logits, targets_a, self.label_smoothing) + (1.0 - lam) * _ce_loss(
                adjusted_logits, targets_b, self.label_smoothing
            )
        return _ce_loss(adjusted_logits, targets_a, self.label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return _ce_loss(logits, targets, label_smoothing=0.0)


class WasteLDAMLoss(nn.Module):
    """
    Label-Distribution-Aware Margin (LDAM) Loss with optional DRW and exact Mixup/CutMix support:
        L_mix_ldam = lam * L_ldam(z, y_a) + (1 - lam) * L_ldam(z, y_b)
    """

    def __init__(
        self,
        margins: torch.Tensor,
        scale: float = 16.0,
        use_cosine_head: bool = True,
        drw_weights: Optional[torch.Tensor] = None,
        use_drw: bool = False,
        drw_start_epoch: int = 5,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.scale = float(scale)
        self.use_cosine_head = bool(use_cosine_head)
        self.use_drw = bool(use_drw)
        self.drw_start_epoch = int(drw_start_epoch)
        self.label_smoothing = float(label_smoothing)
        self.register_buffer("margins", margins.float())
        if drw_weights is not None:
            self.register_buffer("drw_weights", drw_weights.float())
        else:
            self.drw_weights = None

    def _single_ldam(self, logits: torch.Tensor, targets: torch.Tensor, weight: Optional[torch.Tensor]) -> torch.Tensor:
        if targets.dim() > 1:
            targets = targets.argmax(dim=1)
        targets = targets.long()

        batch_m = self.margins.gather(0, targets)
        margin_shift = (self.scale * batch_m) if self.use_cosine_head else batch_m
        adjusted_logits = logits.clone()
        adjusted_logits.scatter_add_(1, targets.unsqueeze(1), -margin_shift.unsqueeze(1))
        return F.cross_entropy(
            adjusted_logits,
            targets,
            weight=weight,
            label_smoothing=self.label_smoothing,
        )

    def compute_train_loss(
        self,
        logits: torch.Tensor,
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
        epoch: int = 1,
    ) -> torch.Tensor:
        weight = None
        if self.use_drw and self.drw_weights is not None and epoch >= self.drw_start_epoch:
            weight = self.drw_weights

        if targets_b is not None and lam < 1.0:
            return lam * self._single_ldam(logits, targets_a, weight) + (1.0 - lam) * self._single_ldam(
                logits, targets_b, weight
            )
        return self._single_ldam(logits, targets_a, weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return _ce_loss(logits, targets, label_smoothing=0.0)


def build_loss_criterion(
    loss_config,
    model: nn.Module,
    train_labels: Optional[Sequence[int]],
    num_classes: int,
    device: torch.device,
) -> nn.Module:
    """Factory creating the configured loss criterion and optionally swapping in the Cosine head."""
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

    if loss_type == "ldam":
        if train_labels is None:
            raise ValueError("LDAM requires train_labels to compute per-fold class margins.")
        cosine_active = False
        if loss_config.use_cosine_head:
            cosine_active, _ = replace_classifier_with_cosine_head(
                model=model,
                num_classes=num_classes,
                scale=loss_config.scale,
            )
        margins, counts = compute_ldam_margins(
            labels=train_labels,
            num_classes=num_classes,
            max_m=loss_config.max_m,
        )
        drw_weights = compute_drw_weights(counts, beta=loss_config.drw_beta) if loss_config.use_drw else None
        criterion = WasteLDAMLoss(
            margins=margins,
            scale=loss_config.scale,
            use_cosine_head=cosine_active,
            drw_weights=drw_weights,
            use_drw=loss_config.use_drw,
            drw_start_epoch=loss_config.drw_start_epoch,
            label_smoothing=label_smoothing,
        ).to(device)
        logger.info(
            f"Loss criterion: WasteLDAMLoss (cosine_head={cosine_active}, max_m={loss_config.max_m}, "
            f"scale={loss_config.scale}, min_m={margins.min().item():.4f}, max_m_val={margins.max().item():.4f}, "
            f"use_drw={loss_config.use_drw}, label_smoothing={label_smoothing})"
        )
        return criterion

    raise ValueError(f"Unknown loss type '{loss_type}'. Expected 'ce', 'logit_adjusted_ce', or 'ldam'.")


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
    """
    Apply batch-level Mixup and/or CutMix returning (mixed_images, targets_a, targets_b, lam, applied).
    Returning (targets_a, targets_b, lam) enables exact Mixup-LDAM margin computation for both classes.
    """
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
