from typing import Any, Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn


class BaseOnlineDistiller(nn.Module):
    """
    Base interface for Online Cross-Resolution KD modules.

    Returns (loss_kd_student, loss_kd_teacher, metrics_dict):
      - loss_kd_student: flows into Student (+ any train-only projector), Teacher targets detached.
      - loss_kd_teacher: flows into Teacher when mutual=True (Student targets detached); 0 when mutual=False.
    """

    def __init__(
        self,
        mutual: bool = True,
        student_kd_weight: float = 1.0,
        teacher_kd_weight: float = 0.5,
        kd_warmup_epochs: int = 3,
    ) -> None:
        super().__init__()
        self.mutual = bool(mutual)
        self.student_kd_weight = float(student_kd_weight)
        self.teacher_kd_weight = float(teacher_kd_weight)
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
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        raise NotImplementedError


class NullOnlineDistiller(BaseOnlineDistiller):
    def __init__(self) -> None:
        super().__init__(mutual=False, student_kd_weight=0.0, teacher_kd_weight=0.0, kd_warmup_epochs=0)

    def forward(
        self,
        s_out: Dict[str, Any],
        t_out: Dict[str, Any],
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
        epoch: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        zero = s_out["logits"].new_zeros(())
        return zero, zero, {"kd_s": 0.0, "kd_t": 0.0}
