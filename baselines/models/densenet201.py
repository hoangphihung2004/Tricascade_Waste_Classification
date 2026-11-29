import torch
import torch.nn as nn
from torchvision.models import DenseNet201_Weights, densenet201


class DenseNet201(nn.Module):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__()
        weights = DenseNet201_Weights.DEFAULT if pretrained else None
        self.model = densenet201(weights=weights)
        self.model.classifier = nn.Linear(self.model.classifier.in_features, classes_num)
        self.model_name = "densenet201"

    def get_name(self) -> str:
        return self.model_name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
