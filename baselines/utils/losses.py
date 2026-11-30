import logging
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class WasteCELoss(nn.Module):
    """Standard Multi-class Cross Entropy Loss for 36-class waste classification."""

    def __init__(self, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(label_smoothing=float(label_smoothing))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.dim() > 1:
            targets = targets.argmax(dim=1)
        return self.criterion(logits, targets.long())


def resolve_grad_params(
    model: nn.Module,
    num_classes: int,
    grad_scope: str = "all",
) -> Tuple[List[nn.Parameter], str]:
    """
    Resolve which parameters to differentiate with respect to for gradient-norm scoring.
      - 'all':  all trainable parameters of the model (original proposed formulation).
      - 'head': final classification nn.Linear layer (out_features == num_classes),
                falling back to all trainable parameters if not found.
    """
    if grad_scope == "head":
        last_head_name = None
        last_head_module = None
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear) and module.out_features == num_classes:
                last_head_name = name
                last_head_module = module

        if last_head_module is not None:
            head_params = [p for p in last_head_module.parameters() if p.requires_grad]
            if head_params:
                total_head = sum(p.numel() for p in head_params)
                return head_params, f"head:{last_head_name} ({total_head:,} params)"

        logger.warning(
            f"Could not locate final nn.Linear(out_features={num_classes}) for grad_scope='head'; "
            f"falling back to grad_scope='all'."
        )

    all_params = [p for p in model.parameters() if p.requires_grad]
    total_all = sum(p.numel() for p in all_params)
    return all_params, f"all ({total_all:,} params)"


class DynamicGradAdaptiveCELoss(nn.Module):
    """
    Dynamic Hard-Class Gradient-Adaptive Cross-Entropy Loss.

    Training step (`compute_train_loss`):
      1. Compute per-sample Cross-Entropy loss.
      2. Compute per-class mean CE loss for each class present in the mini-batch.
      3. Select Top-K hardest classes (highest class mean CE loss).
      4. Compute L2 gradient norm of each hard class's mean loss w.r.t. `grad_params`.
      5. Map gradient scores to adaptive class weights:
         - 'softmax_scaled' (original): w_j = K * softmax(g)_j
         - 'additive_norm'  (v2):       g_hat = g / (mean(g) + eps),
                                        w_j = 1.0 + lambda * softmax(g_hat)_j
      6. Assign adaptive weights to samples of Top-K hard classes (1.0 for other classes)
         and return mean(sample_weights * sample_losses).

    Validation / Test step (`forward`):
      - Returns standard unweighted Cross-Entropy loss (`sample_losses.mean()`).
    """

    def __init__(
        self,
        top_k: int = 3,
        weight_formula: str = "softmax_scaled",
        boost_lambda: float = 1.0,
        label_smoothing: float = 0.0,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.top_k = int(top_k)
        self.weight_formula = weight_formula
        self.boost_lambda = float(boost_lambda)
        self.eps = float(eps)
        self.per_sample_ce = nn.CrossEntropyLoss(
            reduction="none",
            label_smoothing=float(label_smoothing),
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Standard unweighted CE used during validation/test evaluation."""
        if targets.dim() > 1:
            targets = targets.argmax(dim=1)
        return self.per_sample_ce(logits, targets.long()).mean()

    def compute_train_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        grad_params: Sequence[nn.Parameter],
    ) -> torch.Tensor:
        if targets.dim() > 1:
            targets = targets.argmax(dim=1)
        targets = targets.long()

        # 1. Per-sample CE loss
        sample_losses = self.per_sample_ce(logits, targets)

        # 2. Mean CE loss per unique class in current mini-batch
        unique_classes = torch.unique(targets)
        class_losses = []
        class_ids = []
        for class_id in unique_classes:
            mask = targets == class_id
            class_losses.append(sample_losses[mask].mean())
            class_ids.append(class_id)

        class_losses_tensor = torch.stack(class_losses)
        class_ids_tensor = torch.stack(class_ids)

        # 3. Select Top-K hardest classes
        num_hard_classes = min(self.top_k, len(class_losses))
        _, top_indices = torch.topk(class_losses_tensor, k=num_hard_classes)
        hard_class_ids = class_ids_tensor[top_indices]
        hard_class_losses = class_losses_tensor[top_indices]

        # 4. Gradient L2 norm score for each hard class
        gradient_scores = []
        for hard_loss in hard_class_losses:
            grads = torch.autograd.grad(
                hard_loss,
                grad_params,
                retain_graph=True,
                create_graph=False,
                allow_unused=True,
            )
            grad_norm_sq = sum(
                (g.detach() ** 2).sum() for g in grads if g is not None
            )
            if not isinstance(grad_norm_sq, torch.Tensor):
                grad_norm_sq = torch.tensor(0.0, device=logits.device, dtype=logits.dtype)
            gradient_scores.append(torch.sqrt(grad_norm_sq + self.eps))

        gradient_scores_tensor = torch.stack(gradient_scores)

        # 5. Adaptive weights
        if self.weight_formula == "softmax_scaled":
            adaptive_weights = torch.softmax(gradient_scores_tensor, dim=0) * num_hard_classes
        elif self.weight_formula == "additive_norm":
            norm_scores = gradient_scores_tensor / (gradient_scores_tensor.mean() + self.eps)
            adaptive_weights = 1.0 + self.boost_lambda * torch.softmax(norm_scores, dim=0)
        else:
            raise ValueError(
                f"Unknown weight_formula='{self.weight_formula}'. Expected 'softmax_scaled' or 'additive_norm'."
            )

        adaptive_weights = adaptive_weights.detach()

        # 6. Assign weights to samples (1.0 for non-hard classes)
        sample_weights = torch.ones_like(sample_losses)
        for i, class_id in enumerate(hard_class_ids):
            sample_weights[targets == class_id] = adaptive_weights[i]

        return torch.mean(sample_weights * sample_losses)


def build_loss_criterion(
    loss_config,
    model: nn.Module,
    num_classes: int,
    device: torch.device,
) -> Tuple[nn.Module, List[nn.Parameter]]:
    """Factory creating the configured loss criterion and its gradient parameter list."""
    loss_type = loss_config.type
    label_smoothing = float(loss_config.label_smoothing)

    if loss_type == "ce":
        criterion: nn.Module = WasteCELoss(label_smoothing=label_smoothing).to(device)
        logger.info(f"Loss criterion: WasteCELoss (label_smoothing={label_smoothing})")
        return criterion, []

    if loss_type in ("grad_adaptive_ce_orig", "grad_adaptive_ce_v2"):
        grad_params, scope_desc = resolve_grad_params(
            model=model,
            num_classes=num_classes,
            grad_scope=loss_config.grad_scope,
        )
        criterion = DynamicGradAdaptiveCELoss(
            top_k=loss_config.top_k,
            weight_formula=loss_config.weight_formula,
            boost_lambda=loss_config.boost_lambda,
            label_smoothing=label_smoothing,
        ).to(device)
        logger.info(
            f"Loss criterion: DynamicGradAdaptiveCELoss [{loss_type}] "
            f"(top_k={loss_config.top_k}, formula={loss_config.weight_formula}, "
            f"lambda={loss_config.boost_lambda}, grad_scope={scope_desc}, "
            f"label_smoothing={label_smoothing})"
        )
        return criterion, grad_params

    raise ValueError(
        f"Unknown loss type '{loss_type}'. Expected 'ce', 'grad_adaptive_ce_orig', or 'grad_adaptive_ce_v2'."
    )
