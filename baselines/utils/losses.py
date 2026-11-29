import torch
import torch.nn as nn


class WasteCELoss(nn.Module):
    """Standard Multi-class Cross Entropy Loss for 36-class waste classification."""

    def __init__(self) -> None:
        super().__init__()
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.dim() > 1:
            targets = targets.argmax(dim=1)
        return self.criterion(logits, targets.long())
