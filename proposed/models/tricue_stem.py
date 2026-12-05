from typing import Dict, List, Optional

import torch
import torch.nn as nn


class Align96TriCueStem(nn.Module):
    """
    Patch-Aligned Tri-Path Stem (Align96-TriCueStem: 3x124x124 -> 16x96x96).

    Maps 124x124 input to 96x96 (= 3 * 32, strictly divisible by 2^5 so every downstream
    MobileViT stage 96 -> 48 -> 24 -> 12 -> 6 is even with zero bilinear resize blur),
    keeping total model GFLOPs ~0.42 (< 0.51, 35% lighter than stride=1 E1 at 0.644 GFLOPs)
    while leaving ~0.09 GFLOPs budget for Step B (LSConv + Hybrid Linear Attention).

    Uses 100% MobileViT-native BatchNorm2d + SiLU (no alpha coefficients, no foreign norms):
      - Path 1 (Pretrained Local):  Orig Conv3x3 (s=1, 124^2) -> BN -> SiLU -> AdaptiveAvgPool2d(96)
      - Path 2 (Salient Max):       AdaptiveMaxPool2d(96) -> Conv1x1 (3->16) -> BN -> SiLU
      - Path 3 (Smooth Context):    AdaptiveAvgPool2d(96) -> Conv3x3 (3->16, p=1) -> BN -> SiLU
      - Aggregation (when >=2 paths): Concat -> Conv1x1 (16*K -> 16) -> BN -> SiLU
    """

    def __init__(
        self,
        orig_stem: nn.Module,
        target_size: int = 96,
        use_max: bool = True,
        use_smooth: bool = True,
        aux_fuse_scale: float = 0.05,
    ) -> None:
        super().__init__()
        orig_conv: nn.Conv2d = orig_stem.conv
        orig_bn: nn.BatchNorm2d = orig_stem.bn

        self.in_channels = int(orig_conv.in_channels)
        self.out_channels = int(orig_conv.out_channels)
        self.target_size = int(target_size)
        self.use_max = bool(use_max)
        self.use_smooth = bool(use_smooth)

        # Path 1: Pretrained MobileViT stem run at full 124x124 (preserves exact BN stats),
        # followed by anti-aliased AdaptiveAvgPool2d(96).
        orig_conv.stride = (1, 1)
        self.local_branch = orig_stem
        self.local_pool = nn.AdaptiveAvgPool2d((self.target_size, self.target_size))

        n_branches = 1

        # Path 2: Non-linear AdaptiveMaxPool2d(96) -> Conv 1x1 (salient highlights & sharp edges)
        if self.use_max:
            self.max_branch: Optional[nn.Sequential] = nn.Sequential(
                nn.AdaptiveMaxPool2d((self.target_size, self.target_size)),
                nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(self.out_channels, eps=orig_bn.eps, momentum=orig_bn.momentum),
                nn.SiLU(inplace=True),
            )
            nn.init.kaiming_normal_(self.max_branch[1].weight, mode="fan_out", nonlinearity="relu")
            n_branches += 1
        else:
            self.max_branch = None

        # Path 3: Anti-aliased AdaptiveAvgPool2d(96) -> Conv 3x3 (smooth wide context on 96x96 grid)
        if self.use_smooth:
            self.smooth_branch: Optional[nn.Sequential] = nn.Sequential(
                nn.AdaptiveAvgPool2d((self.target_size, self.target_size)),
                nn.Conv2d(self.in_channels, self.out_channels, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(self.out_channels, eps=orig_bn.eps, momentum=orig_bn.momentum),
                nn.SiLU(inplace=True),
            )
            nn.init.kaiming_normal_(self.smooth_branch[1].weight, mode="fan_out", nonlinearity="relu")
            n_branches += 1
        else:
            self.smooth_branch = None

        # Cross-path 1x1 Fusion when multiple paths are active (no alpha weights)
        if n_branches > 1:
            self.fuse_conv: Optional[nn.Conv2d] = nn.Conv2d(
                self.out_channels * n_branches,
                self.out_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False,
            )
            with torch.no_grad():
                nn.init.kaiming_normal_(self.fuse_conv.weight, mode="fan_out", nonlinearity="relu")
                self.fuse_conv.weight.mul_(float(aux_fuse_scale))
                eye = torch.eye(self.out_channels, dtype=self.fuse_conv.weight.dtype).reshape(
                    self.out_channels, self.out_channels, 1, 1
                )
                self.fuse_conv.weight[:, : self.out_channels].copy_(eye)
            self.fuse_bn: Optional[nn.BatchNorm2d] = nn.BatchNorm2d(
                self.out_channels, eps=orig_bn.eps, momentum=orig_bn.momentum
            )
            self.fuse_act: Optional[nn.SiLU] = nn.SiLU(inplace=True)
        else:
            self.fuse_conv = None
            self.fuse_bn = None
            self.fuse_act = None

    @torch.no_grad()
    def get_stem_stats(self) -> Dict[str, float]:
        """Return L2 norms of fuse_conv weights assigned to each path for paper diagnostics."""
        if self.fuse_conv is None:
            return {"target_size": float(self.target_size), "single_path": 1.0}
        w = self.fuse_conv.weight
        c = self.out_channels
        stats: Dict[str, float] = {
            "target_size": float(self.target_size),
            "fuse_local_l2": round(float(w[:, 0:c].norm().item()), 4),
        }
        offset = c
        if self.use_max:
            stats["fuse_max_l2"] = round(float(w[:, offset : offset + c].norm().item()), 4)
            offset += c
        if self.use_smooth:
            stats["fuse_smooth_l2"] = round(float(w[:, offset : offset + c].norm().item()), 4)
        return stats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_local = self.local_pool(self.local_branch(x))
        if self.fuse_conv is None or self.fuse_bn is None or self.fuse_act is None:
            return f_local

        feats: List[torch.Tensor] = [f_local]
        if self.use_max and self.max_branch is not None:
            feats.append(self.max_branch(x))
        if self.use_smooth and self.smooth_branch is not None:
            feats.append(self.smooth_branch(x))
        return self.fuse_act(self.fuse_bn(self.fuse_conv(torch.cat(feats, dim=1))))
