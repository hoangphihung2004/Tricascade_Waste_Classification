import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


class EfficientNetB0(nn.Module):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.model = efficientnet_b0(weights=weights)
        self.model.classifier[1] = nn.Linear(self.model.classifier[1].in_features, classes_num)
        self.model_name = "efficientnet_b0"

    def get_name(self) -> str:
        return self.model_name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
