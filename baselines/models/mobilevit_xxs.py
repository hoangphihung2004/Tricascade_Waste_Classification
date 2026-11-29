import timm
import torch
import torch.nn as nn


class MobileViTXXS(nn.Module):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__()
        self.model = timm.create_model("mobilevit_xxs", pretrained=pretrained, num_classes=classes_num)
        self.model_name = "mobilevit_xxs"

    def get_name(self) -> str:
        return self.model_name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
