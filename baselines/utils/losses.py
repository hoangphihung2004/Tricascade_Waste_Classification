import logging
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class NormedLinear(nn.Module):
    """
    Cosine Classifier (NormedLinear) from LDAM (Cao et al., NeurIPS 2019).
    Eliminates classifier weight-norm bias across imbalanced classes by normalizing
    both input features and class weight vectors to unit L2 norm, then scaling by `scale`.
    """

    def __init__(self, in_features: int, out_features: int, scale: float = 30.0) -> None:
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
    scale: float = 30.0,
) -> Tuple[bool, str]:
    """
    Universally locate the final classification nn.Linear(in_features, num_classes)
    on any backbone in MODEL_REGISTRY and replace it with NormedLinear(in_features, num_classes, scale).
    """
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


def compute_ldam_margins(
    labels: Sequence[int],
    num_classes: int,
    max_m: float = 0.5,
) -> Tuple[torch.Tensor, np.ndarray]:
    """
    Compute per-class LDAM margins strictly from a fold's training labels (0% leakage):
        m_c = C / (N_c ** (1/4)), normalized so max_c(m_c) = max_m.
    """
    labels_arr = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels_arr, minlength=num_classes).astype(np.float64)
    if labels_arr.size <= 0:
        raise ValueError("Cannot compute LDAM margins from an empty training label sequence.")

    safe_counts = np.maximum(counts, 1.0)
    m_list = 1.0 / np.power(safe_counts, 0.25)
    m_list = m_list * (float(max_m) / float(np.max(m_list)))
    return torch.tensor(m_list, dtype=torch.float32), safe_counts


def compute_drw_weights(counts: np.ndarray, beta: float = 0.999) -> torch.Tensor:
    """
    Compute Class-Balanced effective-number weights (Cui et al., CVPR 2019; used in LDAM-DRW):
        w_c = (1 - beta) / (1 - beta^N_c), normalized so mean(w_c) = 1.0.
    """
    effective_num = 1.0 - np.power(float(beta), counts)
    weights = (1.0 - float(beta)) / np.maximum(effective_num, 1e-12)
    weights = weights / np.sum(weights) * float(len(counts))
    return torch.tensor(weights, dtype=torch.float32)


class WasteCELoss(nn.Module):
    """Standard Multi-class Cross Entropy Loss for 36-class waste classification."""

    def __init__(self, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(label_smoothing=float(label_smoothing))

    def compute_train_loss(self, logits: torch.Tensor, targets: torch.Tensor, epoch: int = 1) -> torch.Tensor:
        return self.forward(logits, targets)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.dim() > 1:
            targets = targets.argmax(dim=1)
        return self.criterion(logits, targets.long())


class WasteLDAMLoss(nn.Module):
    """
    Label-Distribution-Aware Margin (LDAM) Loss with optional Deferred Re-Weighting (DRW)
    (Cao et al., NeurIPS 2019).

    Expects `logits` already scaled by `scale` (e.g. from NormedLinear(scale=s)):
      - Training (`compute_train_loss`): subtracts `scale * m_y` from the ground-truth logit
        and computes CE (with optional DRW class weights when `use_drw=True` and `epoch >= drw_start_epoch`).
      - Validation / Test (`forward`): computes standard CE on raw `logits` (no margin subtraction),
        giving properly calibrated evaluation loss & probabilities.
    """

    def __init__(
        self,
        margins: torch.Tensor,
        scale: float = 30.0,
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

    def compute_train_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        epoch: int = 1,
    ) -> torch.Tensor:
        if targets.dim() > 1:
            targets = targets.argmax(dim=1)
        targets = targets.long()

        # Subtract class-specific margin on ground-truth logit
        batch_m = self.margins.gather(0, targets)
        margin_shift = (self.scale * batch_m) if self.use_cosine_head else batch_m
        adjusted_logits = logits.clone()
        adjusted_logits.scatter_add_(
            1,
            targets.unsqueeze(1),
            -margin_shift.unsqueeze(1),
        )

        weight = None
        if self.use_drw and self.drw_weights is not None and epoch >= self.drw_start_epoch:
            weight = self.drw_weights

        return F.cross_entropy(
            adjusted_logits,
            targets,
            weight=weight,
            label_smoothing=self.label_smoothing,
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.dim() > 1:
            targets = targets.argmax(dim=1)
        return F.cross_entropy(logits, targets.long())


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

        drw_msg = (
            f"DRW=ON (start_ep={loss_config.drw_start_epoch}, beta={loss_config.drw_beta}, "
            f"min_w={drw_weights.min().item():.3f}, max_w={drw_weights.max().item():.3f})"
            if loss_config.use_drw and drw_weights is not None
            else "DRW=OFF"
        )
        logger.info(
            f"Loss criterion: WasteLDAMLoss (cosine_head={cosine_active}, max_m={loss_config.max_m}, "
            f"scale={loss_config.scale}, min_m={margins.min().item():.4f}, max_m={margins.max().item():.4f}, "
            f"{drw_msg}, label_smoothing={label_smoothing})"
        )
        return criterion

    raise ValueError(f"Unknown loss type '{loss_type}'. Expected 'ce' or 'ldam'.")
