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
        logger.warning(f"Could not find final nn.Linear(out_features={num_classes}) to replace with Cosine head.")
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
    logger.info(f"Replaced final classifier with NormedLinear: {desc}")
    return True, desc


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


def compute_effective_num_weights(counts: np.ndarray, beta: float = 0.999) -> torch.Tensor:
    effective_num = 1.0 - np.power(float(beta), np.maximum(counts, 1.0))
    weights = (1.0 - float(beta)) / np.maximum(effective_num, 1e-12)
    weights = weights / np.sum(weights) * float(len(counts))
    return torch.tensor(weights, dtype=torch.float32)


class WasteCELoss(nn.Module):
    """Standard Multi-class Cross Entropy Loss (supports optional Mixup/CutMix)."""

    def __init__(self, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(label_smoothing=float(label_smoothing))

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
        apply_margin: bool = False,
    ) -> torch.Tensor:
        if targets.dim() > 1:
            targets = targets.argmax(dim=1)
        targets = targets.long()
        if targets_b is not None and lam < 1.0:
            if targets_b.dim() > 1:
                targets_b = targets_b.argmax(dim=1)
            return lam * self.criterion(logits, targets) + (1.0 - lam) * self.criterion(logits, targets_b.long())
        return self.criterion(logits, targets)


class WasteLDAMLoss(nn.Module):
    """
    Mixup/CutMix-compatible LDAM Loss (Cao et al., NeurIPS 2019), matching teacher_ldam & kd_proposal.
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
                logger.info(f"LDAM-DRW activated at epoch {epoch} (drw_start_epoch={self.drw_start_epoch}).")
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
        if targets.dim() > 1:
            targets = targets.argmax(dim=1)
        targets = targets.long()

        if not apply_margin:
            return F.cross_entropy(logits, targets)

        if targets_b is not None and lam < 1.0:
            if targets_b.dim() > 1:
                targets_b = targets_b.argmax(dim=1)
            return lam * self._ldam_single(logits, targets) + (1.0 - lam) * self._ldam_single(logits, targets_b.long())
        return self._ldam_single(logits, targets)


def build_task_criterion(
    loss_cfg,
    train_labels: Sequence[int],
    num_classes: int,
    device: torch.device,
) -> nn.Module:
    if loss_cfg.type == "ldam":
        margins, counts = compute_ldam_margins(train_labels, num_classes=num_classes, max_m=loss_cfg.max_m)
        drw_weights = compute_effective_num_weights(counts, beta=loss_cfg.drw_beta) if loss_cfg.use_drw else None
        crit = WasteLDAMLoss(
            margins=margins,
            scale=loss_cfg.scale,
            use_drw=loss_cfg.use_drw,
            drw_start_epoch=loss_cfg.drw_start_epoch,
            drw_weights=drw_weights,
        ).to(device)
        logger.info(
            f"Built WasteLDAMLoss (max_m={loss_cfg.max_m}, scale={loss_cfg.scale}, "
            f"use_drw={loss_cfg.use_drw}, margin_range=[{margins.min():.4f}, {margins.max():.4f}])"
        )
        return crit

    logger.info(f"Built WasteCELoss (label_smoothing={loss_cfg.label_smoothing})")
    return WasteCELoss(label_smoothing=loss_cfg.label_smoothing)


def build_lr_scheduler(
    optimizer: optim.Optimizer,
    scheduler_cfg,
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
        logger.info(
            f"Built OneCycleLR (max_lr={base_lr:.2e}, epochs={total_epochs}, steps/ep={steps_per_epoch}, "
            f"pct_start={scheduler_cfg.pct_start}, div={scheduler_cfg.div_factor}, final_div={scheduler_cfg.final_div_factor})"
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


def apply_mixup_cutmix(
    images: torch.Tensor,
    targets: torch.Tensor,
    mixup_alpha: float = 0.2,
    cutmix_alpha: float = 1.0,
    mix_prob: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], float]:
    """Batch-level Mixup / CutMix augmentation."""
    if mix_prob <= 0.0 or (mixup_alpha <= 0.0 and cutmix_alpha <= 0.0) or images.size(0) < 2:
        return images, targets, None, 1.0
    if float(np.random.rand()) > float(mix_prob):
        return images, targets, None, 1.0

    use_cutmix = False
    if mixup_alpha > 0.0 and cutmix_alpha > 0.0:
        use_cutmix = bool(np.random.rand() < 0.5)
    elif cutmix_alpha > 0.0:
        use_cutmix = True

    bsz = images.size(0)
    perm = torch.randperm(bsz, device=images.device)
    targets_b = targets[perm]

    if not use_cutmix:
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        mixed = lam * images + (1.0 - lam) * images[perm]
        return mixed, targets, targets_b, lam

    lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
    _, _, h, w = images.shape
    cut_ratio = math.sqrt(max(0.0, 1.0 - lam))
    cut_w = int(round(w * cut_ratio))
    cut_h = int(round(h * cut_ratio))
    cx = int(np.random.randint(0, w))
    cy = int(np.random.randint(0, h))
    x1 = max(0, cx - cut_w // 2)
    y1 = max(0, cy - cut_h // 2)
    x2 = min(w, cx + cut_w // 2)
    y2 = min(h, cy + cut_h // 2)

    mixed = images.clone()
    if x2 > x1 and y2 > y1:
        mixed[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
        lam = 1.0 - float((x2 - x1) * (y2 - y1)) / float(h * w)
    else:
        lam = 1.0
    return mixed, targets, targets_b, lam
