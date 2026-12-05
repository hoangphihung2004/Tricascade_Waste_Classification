import logging
from typing import Dict

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class ImageModel(nn.Module):
    """
    Thin wrapper around a 36-class image classification backbone.
    Input:  [Batch, 3, H, W] float32 ImageNet-normalized tensor.
    Output: {"logits": [Batch, Num_Classes]}
    """

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.model_name = (
            backbone.get_name()
            if hasattr(backbone, "get_name")
            else getattr(backbone, "model_name", backbone.__class__.__name__.lower())
        )
        logger.info("==================================================")
        logger.info(f"Initialized ImageModel wrapper | Backbone: {self.model_name}")
        logger.info("==================================================")

    def get_name(self) -> str:
        return self.model_name

    def supports_reparameterize(self) -> bool:
        return hasattr(self.backbone, "supports_reparameterize") and bool(
            self.backbone.supports_reparameterize()
        )

    def switch_to_deploy(self) -> None:
        if hasattr(self.backbone, "switch_to_deploy"):
            self.backbone.switch_to_deploy()

    def get_stem_stats(self) -> Dict[str, float]:
        if hasattr(self.backbone, "get_stem_stats"):
            return self.backbone.get_stem_stats()
        return {}

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.backbone(x)
        if isinstance(out, dict):
            logits = out.get("logits", out)
        elif isinstance(out, (tuple, list)):
            logits = out[0]
        else:
            logits = out
        return {"logits": logits}
