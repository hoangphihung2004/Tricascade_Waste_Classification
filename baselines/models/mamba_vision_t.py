import torch
import torch.nn as nn


def _replace_mambavision_head(model: nn.Module, classes_num: int) -> None:
    """Replace the 1000-class classification head of MambaVision with a new linear head for classes_num."""
    if hasattr(model, "head") and isinstance(model.head, nn.Linear):
        if model.head.out_features != classes_num:
            model.head = nn.Linear(model.head.in_features, classes_num)
        return
    if hasattr(model, "model") and hasattr(model.model, "head") and isinstance(model.model.head, nn.Linear):
        if model.model.head.out_features != classes_num:
            model.model.head = nn.Linear(model.model.head.in_features, classes_num)
        return
    raise AttributeError("Could not locate Linear classification head on MambaVision model.")


class MambaVisionT(nn.Module):
    """
    NVIDIA MambaVision-T (CVPR 2025) hybrid Mamba + Self-Attention image classifier.
    Loads via the official `mambavision` package (or Hugging Face `transformers` fallback).
    """

    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__()
        self.model_name = "mamba_vision_t"
        self.model = self._build_model(classes_num=classes_num, pretrained=pretrained)

    @staticmethod
    def _build_model(classes_num: int, pretrained: bool) -> nn.Module:
        try:
            from mambavision import create_model

            try:
                model = create_model("mamba_vision_T", pretrained=pretrained, num_classes=classes_num)
            except RuntimeError:
                model = create_model("mamba_vision_T", pretrained=pretrained)
                _replace_mambavision_head(model, classes_num)
            _replace_mambavision_head(model, classes_num)
            return model
        except ImportError:
            from transformers import AutoConfig, AutoModelForImageClassification

            if pretrained:
                model = AutoModelForImageClassification.from_pretrained(
                    "nvidia/MambaVision-T-1K",
                    trust_remote_code=True,
                )
            else:
                cfg = AutoConfig.from_pretrained("nvidia/MambaVision-T-1K", trust_remote_code=True)
                model = AutoModelForImageClassification.from_config(cfg, trust_remote_code=True)
            _replace_mambavision_head(model, classes_num)
            return model

    def get_name(self) -> str:
        return self.model_name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        if hasattr(out, "logits"):
            return out.logits
        if isinstance(out, dict) and "logits" in out:
            return out["logits"]
        return out
