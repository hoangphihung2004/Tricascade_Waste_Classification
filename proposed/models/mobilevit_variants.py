from typing import Dict

import timm
import torch
import torch.nn as nn

from .tridown_stem import TriDownStem


class MobileViTStemVariant(nn.Module):
    """
    Step A Ablation wrapper for MobileViT-XXS (124x124, GFLOPs <= 0.51) on exact Baseline CE:
      - S0_Baseline_CE:      Original Conv 3x3 (s=2) -> s2=16x16, s3=8x8, s4=4x4 (~0.163 GFLOPs)
      - S1_Stem_SPD:         2-branch Orig 3x3 (s=2) + PixelUnshuffle(2)->1x1    (~0.165 GFLOPs)
      - S2_Stem_MaxPool:     2-branch Orig 3x3 (s=2) + MaxPool(2x2)->1x1         (~0.164 GFLOPs)
      - S3_TriDownStem:      3-branch TriDown-Stem (Orig + SPD + MaxPool, s=2)   (~0.166 GFLOPs)
      - S4_Ref_Stage3S1:     Orig 3x3 (s=2) + stage3_stride=1 (s3=16x16, s4=8x8) (~0.35 GFLOPs)
      - S4_TriDown_Stage3S1: TriDown-Stem + stage3_stride=1   (s3=16x16, s4=8x8) (~0.35 GFLOPs)
    """

    def __init__(
        self,
        stem_mode: str,
        model_name: str,
        stage3_stride: int = 2,
        classes_num: int = 36,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.stem_mode = stem_mode
        self.stage3_stride = int(stage3_stride)
        self.model_name = model_name

        self.model = timm.create_model(
            "mobilevit_xxs",
            pretrained=pretrained,
            num_classes=classes_num,
        )

        if stem_mode == "orig":
            pass
        elif stem_mode == "spd":
            self.model.stem = TriDownStem(self.model.stem, use_spd=True, use_max=False)
        elif stem_mode == "max":
            self.model.stem = TriDownStem(self.model.stem, use_spd=False, use_max=True)
        elif stem_mode == "tridown":
            self.model.stem = TriDownStem(self.model.stem, use_spd=True, use_max=True)
        else:
            raise ValueError(f"Unsupported stem_mode='{stem_mode}'")

        if self.stage3_stride == 1:
            for mod in self.model.stages[3][0].modules():
                if isinstance(mod, nn.Conv2d) and mod.stride == (2, 2):
                    mod.stride = (1, 1)

    def get_name(self) -> str:
        return self.model_name

    def get_stem_stats(self) -> Dict[str, float]:
        if isinstance(self.model.stem, TriDownStem):
            return self.model.stem.get_stem_stats()
        return {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class S0_Baseline_CE(MobileViTStemVariant):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            stem_mode="orig",
            model_name="s0_baseline_ce",
            stage3_stride=2,
            classes_num=classes_num,
            pretrained=pretrained,
        )


class S1_Stem_SPD(MobileViTStemVariant):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            stem_mode="spd",
            model_name="s1_stem_spd",
            stage3_stride=2,
            classes_num=classes_num,
            pretrained=pretrained,
        )


class S2_Stem_MaxPool(MobileViTStemVariant):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            stem_mode="max",
            model_name="s2_stem_maxpool",
            stage3_stride=2,
            classes_num=classes_num,
            pretrained=pretrained,
        )


class S3_TriDownStem(MobileViTStemVariant):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            stem_mode="tridown",
            model_name="s3_tridown_stem",
            stage3_stride=2,
            classes_num=classes_num,
            pretrained=pretrained,
        )


class S4_Ref_Stage3S1(MobileViTStemVariant):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            stem_mode="orig",
            model_name="s4_ref_stage3s1",
            stage3_stride=1,
            classes_num=classes_num,
            pretrained=pretrained,
        )


class S4_TriDown_Stage3S1(MobileViTStemVariant):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            stem_mode="tridown",
            model_name="s4_tridown_stage3s1",
            stage3_stride=1,
            classes_num=classes_num,
            pretrained=pretrained,
        )
