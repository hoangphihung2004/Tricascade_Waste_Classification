import logging
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class NormedLinear(nn.Module):
    """
    Cosine Classifier (NormedLinear) from LDAM (Cao et al., NeurIPS 2019).
    Normalizes both input features and class weights to unit L2 norm, then scales by `scale`.
    """

    def __init__(self, in_features: int, out_features: int, scale: float = 16.0) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.scale = float(scale)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, p=2, dim=-1)
        w_norm = F.normalize(self.weight, p=2, dim=-1)
        return self.scale * F.linear(x_norm, w_norm)


def replace_classifier_with_cosine_head(
    model: nn.Module,
    num_classes: int,
    scale: float = 16.0,
) -> Tuple[bool, str]:
    """Locate the final nn.Linear(in_features, num_classes) and replace it with NormedLinear."""
    last_name: Optional[str] = None
    last_module: Optional[nn.Linear] = None
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and module.out_features == num_classes:
            last_name = name
            last_module = module

    if last_name is None or last_module is None:
        logger.warning(
            f"Could not find final nn.Linear(out_features={num_classes}) to replace with Cosine head."
        )
        return False, "unchanged"

    parts = last_name.split(".")
    parent: nn.Module = model
    for attr in parts[:-1]:
        parent = getattr(parent, attr)

    device = last_module.weight.device
    dtype = last_module.weight.dtype
    cosine_head = NormedLinear(
        in_features=last_module.in_features,
        out_features=last_module.out_features,
        scale=scale,
    ).to(device=device, dtype=dtype)
    setattr(parent, parts[-1], cosine_head)
    desc = f"{last_name} ({last_module.in_features} -> {num_classes}, scale={scale})"
    logger.info(f"Replaced final classifier with NormedLinear: {desc}")
    return True, desc
