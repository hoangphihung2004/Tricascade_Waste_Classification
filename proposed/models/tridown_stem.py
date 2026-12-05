from typing import Dict, Optional

import torch
import torch.nn as nn


class TriDownStem(nn.Module):
    """
    Lossless Tri-Branch Downsampling Stem (TriDown-Stem, stride=2: 3x124x124 -> 16x62x62).

    Designed strictly for lightweight low-resolution waste classification (keeping total model
    GFLOPs <= 0.51) with 3 independent, non-redundant branches using MobileViT-native
    BatchNorm2d + SiLU and zero-initialized auxiliary BNs (0% epoch-0 pretrained perturbation):
      - Branch 1 (Pretrained Local):  Original MobileViT Conv3x3 (stride=2) -> BN -> SiLU
      - Branch 2 (Lossless SPD):      PixelUnshuffle(2) (3->12) -> Conv1x1 (12->16) -> BN(gamma=0) -> SiLU
      - Branch 3 (Salient MaxPool):   MaxPool2d(2, 2) (3->3) -> Conv1x1 (3->16) -> BN(gamma=0) -> SiLU
      - Output:                       F1 + F2 + F3  ->  (B, 16, 62, 62)
    """

    def __init__(
        self,
        orig_stem: nn.Module,
        use_spd: bool = True,
        use_max: bool = True,
    ) -> None:
        super().__init__()
        orig_conv: nn.Conv2d = orig_stem.conv
        orig_bn: nn.BatchNorm2d = orig_stem.bn

        self.in_channels = int(orig_conv.in_channels)
        self.out_channels = int(orig_conv.out_channels)
        self.use_spd = bool(use_spd)
        self.use_max = bool(use_max)

        # Branch 1: 100% untouched pretrained MobileViT stem (Conv3x3 s=2 -> BN -> SiLU)
        self.orig_stem = orig_stem

        # Branch 2: Lossless Space-to-Depth (PixelUnshuffle r=2) preserving all 4 sub-pixel phases
        if self.use_spd:
            self.spd_unshuffle: Optional[nn.PixelUnshuffle] = nn.PixelUnshuffle(downscale_factor=2)
            self.spd_conv: Optional[nn.Conv2d] = nn.Conv2d(
                self.in_channels * 4,
                self.out_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False,
            )
            nn.init.kaiming_normal_(self.spd_conv.weight, mode="fan_out", nonlinearity="relu")
            self.spd_bn: Optional[nn.BatchNorm2d] = nn.BatchNorm2d(
                self.out_channels, eps=orig_bn.eps, momentum=orig_bn.momentum
            )
            with torch.no_grad():
                self.spd_bn.weight.zero_()
                self.spd_bn.bias.zero_()
            self.spd_act: Optional[nn.SiLU] = nn.SiLU(inplace=True)
        else:
            self.spd_unshuffle = None
            self.spd_conv = None
            self.spd_bn = None
            self.spd_act = None

        # Branch 3: Non-linear MaxPool 2x2 preserving sharpest highlights and edge contrast
        if self.use_max:
            self.max_pool: Optional[nn.MaxPool2d] = nn.MaxPool2d(kernel_size=2, stride=2)
            self.max_conv: Optional[nn.Conv2d] = nn.Conv2d(
                self.in_channels,
                self.out_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False,
            )
            nn.init.kaiming_normal_(self.max_conv.weight, mode="fan_out", nonlinearity="relu")
            self.max_bn: Optional[nn.BatchNorm2d] = nn.BatchNorm2d(
                self.out_channels, eps=orig_bn.eps, momentum=orig_bn.momentum
            )
            with torch.no_grad():
                self.max_bn.weight.zero_()
                self.max_bn.bias.zero_()
            self.max_act: Optional[nn.SiLU] = nn.SiLU(inplace=True)
        else:
            self.max_pool = None
            self.max_conv = None
            self.max_bn = None
            self.max_act = None

    @torch.no_grad()
    def get_stem_stats(self) -> Dict[str, float]:
        """Return learned BN gamma magnitudes per branch for paper diagnostics."""
        stats: Dict[str, float] = {
            "orig_bn_abs_gamma_mean": round(float(self.orig_stem.bn.weight.abs().mean().item()), 5),
        }
        if self.spd_bn is not None:
            stats["spd_bn_abs_gamma_mean"] = round(float(self.spd_bn.weight.abs().mean().item()), 5)
        if self.max_bn is not None:
            stats["max_bn_abs_gamma_mean"] = round(float(self.max_bn.weight.abs().mean().item()), 5)
        return stats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.orig_stem(x)
        if self.use_spd and self.spd_unshuffle is not None and self.spd_conv is not None and self.spd_bn is not None and self.spd_act is not None:
            f_spd = self.spd_act(self.spd_bn(self.spd_conv(self.spd_unshuffle(x))))
            out = out + f_spd
        if self.use_max and self.max_pool is not None and self.max_conv is not None and self.max_bn is not None and self.max_act is not None:
            f_max = self.max_act(self.max_bn(self.max_conv(self.max_pool(x))))
            out = out + f_max
        return out
