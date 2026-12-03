from typing import Any, Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn


class BaseDistiller(nn.Module):
    """
    Base interface for all Offline Knowledge Distillation modules.

    Subclasses receive:
      s_out: {"logits": (B,C), "pre_logits": (B,320), "stages": {"s1".."s4"}}
      t_out: {"logits": (B,C), "pre_logits": (B,2304), "stages": {"s1".."s4"}}
      targets_a, targets_b, lam: ground-truth targets (supporting Mixup/CutMix)
    and return:
      (kd_loss_scalar, extra_metrics_dict)
    """

    def __init__(self, kd_weight: float = 1.0, kd_warmup_epochs: int = 3) -> None:
        super().__init__()
        self.kd_weight = float(kd_weight)
        self.kd_warmup_epochs = max(0, int(kd_warmup_epochs))

    def warmup_factor(self, epoch: int) -> float:
        if self.kd_warmup_epochs <= 0:
            return 1.0
        return min(1.0, float(epoch + 1) / float(self.kd_warmup_epochs))

    def trainable_parameters(self) -> Iterable[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def forward(
        self,
        s_out: Dict[str, Any],
        t_out: Dict[str, Any],
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
        epoch: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        raise NotImplementedError


class NullDistiller(BaseDistiller):
    """No-KD passthrough (used for sanity/baseline runs on kd_base)."""

    def __init__(self) -> None:
        super().__init__(kd_weight=0.0, kd_warmup_epochs=0)

    def forward(
        self,
        s_out: Dict[str, Any],
        t_out: Dict[str, Any],
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
        epoch: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        zero = s_out["logits"].new_zeros(())
        return zero, {"kd_raw": 0.0, "kd_weighted": 0.0}
