import timm
import torch
import torch.nn as nn


class MobileViTv2_075(nn.Module):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__()
        self.model = timm.create_model("mobilevitv2_075", pretrained=pretrained, num_classes=classes_num)
        self.model_name = "mobilevitv2_075"

    def get_name(self) -> str:
        return self.model_name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
