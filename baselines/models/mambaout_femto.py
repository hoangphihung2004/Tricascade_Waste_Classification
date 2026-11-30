import timm
import torch
import torch.nn as nn


class MambaOutFemto(nn.Module):
    """MambaOut-Femto (CVPR 2025) via timm — pure PyTorch Gated CNN, Jetson TensorRT friendly."""

    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__()
        self.model = timm.create_model("mambaout_femto", pretrained=pretrained, num_classes=classes_num)
        self.model_name = "mambaout_femto"

    def get_name(self) -> str:
        return self.model_name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
