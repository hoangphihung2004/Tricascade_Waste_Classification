from typing import Dict

import timm
import torch
import torch.nn as nn

from .tricue_stem import TriCueStem


class MobileViTStemVariant(nn.Module):
    """
    Step A Ablation wrapper for MobileViT-XXS (124x124) on exact Baseline CE:
      - T0_Baseline_CE:       Original Conv 3x3 (s=2) -> s4=4x4 (0.163 GFLOPs)
      - T0_Stride1_3x3:       Single-branch Conv 3x3 (s=1) -> s4=8x8 (0.644 GFLOPs)
      - T1_Dual_Local_Max:    2-path (Local 3x3 + MaxPool->1x1) -> Concat 32 -> Conv 1x1
      - T2_Dual_Local_Smooth: 2-path (Local 3x3 + AvgPool->3x3) -> Concat 32 -> Conv 1x1
      - T3_TriCueStem:        3-path (Local 3x3 + MaxPool->1x1 + AvgPool->3x3) -> Concat 48 -> Conv 1x1
    """

    def __init__(
        self,
        stem_mode: str,
        model_name: str,
        classes_num: int = 36,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.stem_mode = stem_mode
        self.model_name = model_name

        self.model = timm.create_model(
            "mobilevit_xxs",
            pretrained=pretrained,
            num_classes=classes_num,
        )

        if stem_mode == "orig_s2":
            pass
        elif stem_mode == "s1_3x3":
            self.model.stem.conv.stride = (1, 1)
        elif stem_mode == "dual_max":
            self.model.stem = TriCueStem(self.model.stem, use_max=True, use_smooth=False)
        elif stem_mode == "dual_smooth":
            self.model.stem = TriCueStem(self.model.stem, use_max=False, use_smooth=True)
        elif stem_mode == "tricue":
            self.model.stem = TriCueStem(self.model.stem, use_max=True, use_smooth=True)
        else:
            raise ValueError(f"Unsupported stem_mode='{stem_mode}'")

    def get_name(self) -> str:
        return self.model_name

    def get_stem_stats(self) -> Dict[str, float]:
        if isinstance(self.model.stem, TriCueStem):
            return self.model.stem.get_stem_stats()
        return {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class T0_Baseline_CE(MobileViTStemVariant):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            stem_mode="orig_s2",
            model_name="t0_baseline_ce",
            classes_num=classes_num,
            pretrained=pretrained,
        )


class T0_Stride1_3x3(MobileViTStemVariant):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            stem_mode="s1_3x3",
            model_name="t0_stride1_3x3",
            classes_num=classes_num,
            pretrained=pretrained,
        )


class T1_Dual_Local_Max(MobileViTStemVariant):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            stem_mode="dual_max",
            model_name="t1_dual_local_max",
            classes_num=classes_num,
            pretrained=pretrained,
        )


class T2_Dual_Local_Smooth(MobileViTStemVariant):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            stem_mode="dual_smooth",
            model_name="t2_dual_local_smooth",
            classes_num=classes_num,
            pretrained=pretrained,
        )


class T3_TriCueStem(MobileViTStemVariant):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            stem_mode="tricue",
            model_name="t3_tricue_stem",
            classes_num=classes_num,
            pretrained=pretrained,
        )
