import os
import tempfile

import torch
import torch.nn as nn

from .mambavision.mamba_vision import mamba_vision_T


class MambaVisionT(nn.Module):
    """
    NVIDIA MambaVision-T (CVPR 2025) hybrid Mamba + Self-Attention image classifier.
    Uses bundled NVlabs/MambaVision core with pure-PyTorch selective_scan fallback
    so it runs seamlessly on PyTorch 2.11 + Python 3.13 + CUDA 13 without mamba-ssm.
    """

    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__()
        cache_path = os.path.join(tempfile.gettempdir(), "mamba_vision_T.pth.tar")
        self.model = mamba_vision_T(pretrained=pretrained, model_path=cache_path)
        if hasattr(self.model, "head") and isinstance(self.model.head, nn.Linear):
            self.model.head = nn.Linear(self.model.head.in_features, classes_num)
        else:
            raise AttributeError("Expected Linear 'head' on MambaVision-T model.")
        self.model_name = "mamba_vision_t"

    def get_name(self) -> str:
        return self.model_name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
