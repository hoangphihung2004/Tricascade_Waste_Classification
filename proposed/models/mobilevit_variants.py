from typing import Dict

import timm
import torch
import torch.nn as nn

from .repcross_stem import RepCrossStem, SingleWide5x5Stem


class MobileViTStemVariant(nn.Module):
    """
    Step A Ablation wrapper for MobileViT-XXS keeping stages[0..4], final_conv, and head
    100% identical to Baseline CE, varying ONLY the input stem:
      - E0_Baseline_CE:        Original Conv 3x3 (stride=2) -> s4 = 4x4 on 124x124
      - E1_Stride1_3x3:        Single-branch Conv 3x3 (stride=1) -> s4 = 8x8
      - E2_Single_5x5:         Single-branch Conv 5x5 (stride=1, center 3x3 pretrained)
      - E3a_TwoBranch_3x3_1x5: 2-branch RepCrossStem (3x3 + 1x5)
      - E3b_TwoBranch_3x3_5x1: 2-branch RepCrossStem (3x3 + 5x1)
      - E4_RepCrossStem:       3-branch RepCrossStem (3x3 + 1x5 + 5x1, deploys as 1x Conv 5x5)
    """

    def __init__(
        self,
        stem_mode: str,
        model_name: str,
        classes_num: int = 36,
        pretrained: bool = True,
        init_aux_bn_weight: float = 0.1,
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
        elif stem_mode == "s1_5x5":
            self.model.stem = SingleWide5x5Stem(self.model.stem)
        elif stem_mode == "repcross_h":
            self.model.stem = RepCrossStem(
                self.model.stem,
                use_h_branch=True,
                use_v_branch=False,
                init_aux_bn_weight=init_aux_bn_weight,
            )
        elif stem_mode == "repcross_v":
            self.model.stem = RepCrossStem(
                self.model.stem,
                use_h_branch=False,
                use_v_branch=True,
                init_aux_bn_weight=init_aux_bn_weight,
            )
        elif stem_mode == "repcross_hv":
            self.model.stem = RepCrossStem(
                self.model.stem,
                use_h_branch=True,
                use_v_branch=True,
                init_aux_bn_weight=init_aux_bn_weight,
            )
        else:
            raise ValueError(f"Unsupported stem_mode='{stem_mode}'")

    def get_name(self) -> str:
        return self.model_name

    def supports_reparameterize(self) -> bool:
        return isinstance(self.model.stem, RepCrossStem)

    def switch_to_deploy(self) -> None:
        if isinstance(self.model.stem, RepCrossStem):
            self.model.stem.switch_to_deploy()

    def get_stem_stats(self) -> Dict[str, float]:
        if isinstance(self.model.stem, RepCrossStem):
            return self.model.stem.get_stem_stats()
        return {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class E0_Baseline_CE(MobileViTStemVariant):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            stem_mode="orig_s2",
            model_name="e0_baseline_ce",
            classes_num=classes_num,
            pretrained=pretrained,
        )


class E1_Stride1_3x3(MobileViTStemVariant):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            stem_mode="s1_3x3",
            model_name="e1_stride1_3x3",
            classes_num=classes_num,
            pretrained=pretrained,
        )


class E2_Single_5x5(MobileViTStemVariant):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            stem_mode="s1_5x5",
            model_name="e2_single_5x5",
            classes_num=classes_num,
            pretrained=pretrained,
        )


class E3a_TwoBranch_3x3_1x5(MobileViTStemVariant):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            stem_mode="repcross_h",
            model_name="e3a_twobranch_3x3_1x5",
            classes_num=classes_num,
            pretrained=pretrained,
        )


class E3b_TwoBranch_3x3_5x1(MobileViTStemVariant):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            stem_mode="repcross_v",
            model_name="e3b_twobranch_3x3_5x1",
            classes_num=classes_num,
            pretrained=pretrained,
        )


class E4_RepCrossStem(MobileViTStemVariant):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            stem_mode="repcross_hv",
            model_name="e4_repcross_stem",
            classes_num=classes_num,
            pretrained=pretrained,
        )
