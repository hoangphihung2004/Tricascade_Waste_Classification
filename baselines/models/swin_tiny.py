import torch
import torch.nn as nn
from torchvision.models import Swin_T_Weights, swin_t


class SwinTiny(nn.Module):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__()
        weights = Swin_T_Weights.DEFAULT if pretrained else None
        self.model = swin_t(weights=weights)
        self.model.head = nn.Linear(self.model.head.in_features, classes_num)
        self.model_name = "swin_tiny"

    def get_name(self) -> str:
        return self.model_name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
