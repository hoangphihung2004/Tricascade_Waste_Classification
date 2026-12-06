from typing import Dict

import timm
import torch
import torch.nn as nn

from .tricue_stem import Align96TriCueStem


class MobileViTStemVariant(nn.Module):
    """
    Step A Ablation wrapper for MobileViT-XXS (124x124, GFLOPs <= 0.51) on exact Baseline CE,
    modifying ONLY the input stem (stages[0..4] & head 100% untouched):
      - A0_Baseline_CE:         Original Conv 3x3 (s=2) -> 62x62 (0.1635 GFLOPs)
      - A1_Align96_Local:       1-path Local 3x3 -> AvgPool(96)  (0.3786 GFLOPs)
      - A2_Align96_DualMax:     2-path Local + MaxPool(96)->1x1  (0.3921 GFLOPs)
      - A3_Align96_DualSmooth:  2-path Local + AvgPool(96)->3x3  (0.3993 GFLOPs)
      - A4_Align96_TriCueStem:  3-path Align96-TriCue (Single-SiLU, 0.4061 GFLOPs < 0.51)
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
        elif stem_mode == "align96_local":
            self.model.stem = Align96TriCueStem(self.model.stem, target_size=96, use_max=False, use_smooth=False)
        elif stem_mode == "align96_dual_max":
            self.model.stem = Align96TriCueStem(self.model.stem, target_size=96, use_max=True, use_smooth=False)
        elif stem_mode == "align96_dual_smooth":
            self.model.stem = Align96TriCueStem(self.model.stem, target_size=96, use_max=False, use_smooth=True)
        elif stem_mode == "align96_tricue":
            self.model.stem = Align96TriCueStem(self.model.stem, target_size=96, use_max=True, use_smooth=True)
        else:
            raise ValueError(f"Unsupported stem_mode='{stem_mode}'")

    def get_name(self) -> str:
        return self.model_name

    def get_stem_stats(self) -> Dict[str, float]:
        if isinstance(self.model.stem, Align96TriCueStem):
            return self.model.stem.get_stem_stats()
        return {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class A0_Baseline_CE(MobileViTStemVariant):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            stem_mode="orig_s2",
            model_name="a0_baseline_ce",
            classes_num=classes_num,
            pretrained=pretrained,
        )


class A1_Align96_Local(MobileViTStemVariant):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            stem_mode="align96_local",
            model_name="a1_align96_local",
            classes_num=classes_num,
            pretrained=pretrained,
        )


class A2_Align96_DualMax(MobileViTStemVariant):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            stem_mode="align96_dual_max",
            model_name="a2_align96_dual_max",
            classes_num=classes_num,
            pretrained=pretrained,
        )


class A3_Align96_DualSmooth(MobileViTStemVariant):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            stem_mode="align96_dual_smooth",
            model_name="a3_align96_dual_smooth",
            classes_num=classes_num,
            pretrained=pretrained,
        )


class A4_Align96_TriCueStem(MobileViTStemVariant):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            stem_mode="align96_tricue",
            model_name="a4_align96_tricue_stem",
            classes_num=classes_num,
            pretrained=pretrained,
        )
