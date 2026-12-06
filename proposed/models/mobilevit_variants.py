from typing import Callable, Dict, Sequence

import timm
import torch
import torch.nn as nn

from .ls_sana import LSSANABlock, attach_lssana_to_mobilevit
from .lsconv import LSConv, attach_lsconv_to_mobilevit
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


class MobileViTAlign96LSConv(nn.Module):
    """
    Step B1 Ablation wrapper (M2: Locked Stem #3 Align96-TriCue + LSConv 'See Large, Focus Small'):
      - Stem:     Locked Align96-TriCue (Single-SiLU, 96x96 -> 48 -> 24 -> 12 -> 6)
      - Stages:   LSConv attached to MobileViT stages[2, 3, 4] (NO Hybrid Linear Attention yet)
      - Protocol: Exact Baseline CE (Linear head, CrossEntropyLoss, GFLOPs <= 0.51)
    """

    def __init__(
        self,
        model_name: str,
        placement: str = "local_residual",
        kernel_type: str = "square",
        rf: int = 7,
        use_ska: bool = True,
        stages: Sequence[int] = (2, 3, 4),
        residual_init_gamma: float = 0.0,
        classes_num: int = 36,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.placement = placement
        self.kernel_type = kernel_type
        self.rf = int(rf)
        self.use_ska = bool(use_ska)

        self.model = timm.create_model(
            "mobilevit_xxs",
            pretrained=pretrained,
            num_classes=classes_num,
        )
        self.model.stem = Align96TriCueStem(self.model.stem, target_size=96, use_max=True, use_smooth=True)
        self._lsconv_modules: Dict[str, LSConv] = attach_lsconv_to_mobilevit(
            self.model,
            placement=placement,
            kernel_type=kernel_type,
            rf=rf,
            use_ska=use_ska,
            stages=stages,
            residual_init_gamma=residual_init_gamma,
        )

    def get_name(self) -> str:
        return self.model_name

    def get_stem_stats(self) -> Dict[str, float]:
        stats: Dict[str, float] = {}
        if isinstance(self.model.stem, Align96TriCueStem):
            stats.update(self.model.stem.get_stem_stats())
        for tag, mod in self._lsconv_modules.items():
            for k, v in mod.get_stats().items():
                stats[f"lsconv_{tag}_{k}"] = v
        return stats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class MobileViTAlign96LSSANA(nn.Module):
    """
    Proposed LS-SANA Architecture (Locked Stem #3 Align96-TriCue + LS-SANA Block on stages[2, 3, 4]):
      - Stem:   Align96-TriCue (Single-SiLU, 96x96 -> 48 -> 24 -> 12 -> 6, 0.4061 GFLOPs)
      - Stages: Sequential MS-LSConv -> SANA Gated Linear Attention -> SANA GLUMBConv + Depth AttnRes
      - Zero MaxPool in stages[2..4], 100% Xavier uniform init, strictly <= 0.51 GFLOPs!
    """

    def __init__(
        self,
        model_name: str,
        use_ls: bool = True,
        use_gla: bool = True,
        use_glumb: bool = True,
        use_attnres: bool = True,
        expand_ratio: float = 1.5,
        init_gamma: float = 0.0,
        stages: Sequence[int] = (2, 3, 4),
        gla_stages: Sequence[int] = (2, 3, 4),
        unified_slhla: bool = False,
        stage4_stride1: bool = False,
        classes_num: int = 36,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.model = timm.create_model(
            "mobilevit_xxs",
            pretrained=pretrained,
            num_classes=classes_num,
        )
        self.model.stem = Align96TriCueStem(self.model.stem, target_size=96, use_max=True, use_smooth=True)
        self._lssana_modules: Dict[str, nn.Module] = attach_lssana_to_mobilevit(
            self.model,
            use_ls=use_ls,
            use_gla=use_gla,
            use_glumb=use_glumb,
            use_attnres=use_attnres,
            expand_ratio=expand_ratio,
            init_gamma=init_gamma,
            stages=stages,
            gla_stages=gla_stages,
            unified_slhla=unified_slhla,
            stage4_stride1=stage4_stride1,
        )

    def get_name(self) -> str:
        return self.model_name

    def get_stem_stats(self) -> Dict[str, float]:
        stats: Dict[str, float] = {}
        if isinstance(self.model.stem, Align96TriCueStem):
            stats.update(self.model.stem.get_stem_stats())
        for tag, mod in self._lssana_modules.items():
            for k, v in mod.get_stats().items():
                stats[f"lssana_{tag}_{k}"] = v
        return stats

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


def _make_b1_factory(
    preset_name: str,
    placement: str,
    kernel_type: str,
    rf: int,
    use_ska: bool,
    residual_init_gamma: float = 0.0,
) -> Callable[..., MobileViTAlign96LSConv]:
    model_name = preset_name.lower()

    def _builder(classes_num: int = 36, pretrained: bool = True) -> MobileViTAlign96LSConv:
        return MobileViTAlign96LSConv(
            model_name=model_name,
            placement=placement,
            kernel_type=kernel_type,
            rf=rf,
            use_ska=use_ska,
            stages=(2, 3, 4),
            residual_init_gamma=residual_init_gamma,
            classes_num=classes_num,
            pretrained=pretrained,
        )

    _builder.__name__ = preset_name
    return _builder


def build_step_b1_registry() -> Dict[str, Callable[..., MobileViTAlign96LSConv]]:
    """
    Build config-driven registry entries for all Step B1 (M2: LSConv, Xavier init) ablations:
      - Placements:   LocalRes | LocalRep | PostBlk
      - Kernel forms: Sq (original KxK) | Strip (1xK + Kx1) | Dil (stacked dilated 3x3)
      - RFs:          5 | 7 | 9 | 11
      - SKA ablation: LKP_Sq | LKP_Strip | LKP_Dil (use_ska=False)
      - BN init:      default B1_* (zero-init BN=0.0) & B1X_*_BN1 (standard BN=1.0)
    """
    placements = {
        "LocalRes": "local_residual",
        "LocalRep": "local_replace",
        "PostBlk": "post_block",
    }
    kernel_tags = {
        "Sq": "square",
        "Strip": "strip",
        "Dil": "dilated3x3",
    }
    registry: Dict[str, Callable[..., MobileViTAlign96LSConv]] = {}
    for pos_tag, placement in placements.items():
        for k_tag, kernel_type in kernel_tags.items():
            for rf in (5, 7, 9, 11):
                full_key = f"B1_{pos_tag}_{k_tag}{rf}"
                registry[full_key] = _make_b1_factory(
                    preset_name=full_key,
                    placement=placement,
                    kernel_type=kernel_type,
                    rf=rf,
                    use_ska=True,
                    residual_init_gamma=0.0,
                )
                lkp_key = f"B1_{pos_tag}_LKP_{k_tag}{rf}"
                registry[lkp_key] = _make_b1_factory(
                    preset_name=lkp_key,
                    placement=placement,
                    kernel_type=kernel_type,
                    rf=rf,
                    use_ska=False,
                    residual_init_gamma=0.0,
                )
                bn0_key = f"B1X_{pos_tag}_{k_tag}{rf}_BN0"
                registry[bn0_key] = _make_b1_factory(
                    preset_name=bn0_key,
                    placement=placement,
                    kernel_type=kernel_type,
                    rf=rf,
                    use_ska=True,
                    residual_init_gamma=0.0,
                )
                bn1_key = f"B1X_{pos_tag}_{k_tag}{rf}_BN1"
                registry[bn1_key] = _make_b1_factory(
                    preset_name=bn1_key,
                    placement=placement,
                    kernel_type=kernel_type,
                    rf=rf,
                    use_ska=True,
                    residual_init_gamma=1.0,
                )
                lkp_bn0_key = f"B1X_{pos_tag}_LKP_{k_tag}{rf}_BN0"
                registry[lkp_bn0_key] = _make_b1_factory(
                    preset_name=lkp_bn0_key,
                    placement=placement,
                    kernel_type=kernel_type,
                    rf=rf,
                    use_ska=False,
                    residual_init_gamma=0.0,
                )
    return registry


STEP_B1_REGISTRY = build_step_b1_registry()


def _make_lssana_factory(preset_name: str, **kwargs) -> Callable[..., MobileViTAlign96LSSANA]:
    model_name = preset_name.lower()

    def _builder(classes_num: int = 36, pretrained: bool = True) -> MobileViTAlign96LSSANA:
        return MobileViTAlign96LSSANA(
            model_name=model_name,
            classes_num=classes_num,
            pretrained=pretrained,
            **kwargs,
        )

    _builder.__name__ = preset_name
    return _builder


LS_SANA_REGISTRY: Dict[str, Callable[..., MobileViTAlign96LSSANA]] = {
    "LSSANA_M2_LS_GLUMB": _make_lssana_factory(
        "LSSANA_M2_LS_GLUMB", use_ls=True, use_gla=False, use_glumb=True, use_attnres=False, init_gamma=0.0
    ),
    "LSSANA_M2_LS_GLUMB_AR": _make_lssana_factory(
        "LSSANA_M2_LS_GLUMB_AR", use_ls=True, use_gla=False, use_glumb=True, use_attnres=True, init_gamma=0.0
    ),
    "LSSANA_M2_LS_GLUMB_AR_G05": _make_lssana_factory(
        "LSSANA_M2_LS_GLUMB_AR_G05", use_ls=True, use_gla=False, use_glumb=True, use_attnres=True, init_gamma=0.05
    ),
    "LSSANA_M3_GLA_Only": _make_lssana_factory(
        "LSSANA_M3_GLA_Only", use_ls=False, use_gla=True, use_glumb=False, use_attnres=False, init_gamma=0.0
    ),
    "LSSANA_M3_GLA_GLUMB_AR": _make_lssana_factory(
        "LSSANA_M3_GLA_GLUMB_AR", use_ls=False, use_gla=True, use_glumb=True, use_attnres=True, init_gamma=0.0
    ),
    "LSSANA_M4_Full_NoAR": _make_lssana_factory(
        "LSSANA_M4_Full_NoAR", use_ls=True, use_gla=True, use_glumb=True, use_attnres=False, init_gamma=0.0
    ),
    "LSSANA_M4_Full_AR": _make_lssana_factory(
        "LSSANA_M4_Full_AR", use_ls=True, use_gla=True, use_glumb=True, use_attnres=True, init_gamma=0.0
    ),
    "LSSANA_M4_Full_AR_G05": _make_lssana_factory(
        "LSSANA_M4_Full_AR_G05", use_ls=True, use_gla=True, use_glumb=True, use_attnres=True, init_gamma=0.05
    ),
    # Clean no-GLUMBConv variants (avoiding +63k FFN overfit!) + User's Unified SL-HLA + Stage4 12x12 (<=0.51 GF)
    "LSSANA_M2_MSLS_AR": _make_lssana_factory(
        "LSSANA_M2_MSLS_AR", use_ls=True, use_gla=False, use_glumb=False, use_attnres=True, init_gamma=0.0
    ),
    "LSSANA_M4_LS_GLA_NoAR": _make_lssana_factory(
        "LSSANA_M4_LS_GLA_NoAR", use_ls=True, use_gla=True, use_glumb=False, use_attnres=False, init_gamma=0.0
    ),
    "LSSANA_M4_LS_GLA_AR": _make_lssana_factory(
        "LSSANA_M4_LS_GLA_AR", use_ls=True, use_gla=True, use_glumb=False, use_attnres=True, init_gamma=0.0
    ),
    "LSSANA_M4_Unified_SLHLA": _make_lssana_factory(
        "LSSANA_M4_Unified_SLHLA", unified_slhla=True, use_attnres=True, init_gamma=0.0
    ),
    "LSSANA_M4_S4_12x12_LS_GLA_AR": _make_lssana_factory(
        "LSSANA_M4_S4_12x12_LS_GLA_AR",
        use_ls=True,
        use_gla=True,
        use_glumb=False,
        use_attnres=True,
        gla_stages=(3, 4),
        stage4_stride1=True,
        init_gamma=0.0,
    ),
}
