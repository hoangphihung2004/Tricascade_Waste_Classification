from typing import Dict, List, Optional

import torch
import torch.nn as nn


class TriCueStem(nn.Module):
    """
    Tri-Path Resolution-Preserving Stem (TriCue-Stem, stride=1: 3x124x124 -> 16x124x124).

    Uses 100% MobileViT-native BatchNorm2d + SiLU (no alpha coefficients, no foreign norms):
      - Path 1 (Local 3x3):       Pretrained MobileViT Conv3x3 (stride=1) -> BN -> SiLU
      - Path 2 (Salient Max):     MaxPool3x3 (s=1, p=1) -> Conv1x1 (3->16) -> BN -> SiLU
      - Path 3 (Smooth Context):  AvgPool3x3 (s=1, p=1) -> Conv3x3 (3->16, p=1) -> BN -> SiLU  (RF=5x5)
      - Aggregation:              Concat([F1, F2, F3]) -> Conv1x1 (16*K -> 16) -> BN -> SiLU
    """

    def __init__(
        self,
        orig_stem: nn.Module,
        use_max: bool = True,
        use_smooth: bool = True,
        aux_fuse_scale: float = 0.05,
    ) -> None:
        super().__init__()
        orig_conv: nn.Conv2d = orig_stem.conv
        orig_bn: nn.BatchNorm2d = orig_stem.bn

        self.in_channels = int(orig_conv.in_channels)
        self.out_channels = int(orig_conv.out_channels)
        self.use_max = bool(use_max)
        self.use_smooth = bool(use_smooth)

        # Path 1: Pretrained MobileViT stem switched to stride=1 (preserves 124x124)
        orig_conv.stride = (1, 1)
        self.local_branch = orig_stem

        n_branches = 1

        # Path 2: Non-linear MaxPool 3x3 -> Conv 1x1 (salient highlights & sharp edge contrast)
        if self.use_max:
            self.max_branch: Optional[nn.Sequential] = nn.Sequential(
                nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
                nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(self.out_channels, eps=orig_bn.eps, momentum=orig_bn.momentum),
                nn.SiLU(inplace=True),
            )
            nn.init.kaiming_normal_(self.max_branch[1].weight, mode="fan_out", nonlinearity="relu")
            n_branches += 1
        else:
            self.max_branch = None

        # Path 3: Anti-aliased AvgPool 3x3 -> Conv 3x3 (effective RF 5x5 smooth broad context)
        if self.use_smooth:
            self.smooth_branch: Optional[nn.Sequential] = nn.Sequential(
                nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
                nn.Conv2d(self.in_channels, self.out_channels, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(self.out_channels, eps=orig_bn.eps, momentum=orig_bn.momentum),
                nn.SiLU(inplace=True),
            )
            nn.init.kaiming_normal_(self.smooth_branch[1].weight, mode="fan_out", nonlinearity="relu")
            n_branches += 1
        else:
            self.smooth_branch = None

        # Cross-path 1x1 Fusion: Concat(16 * n_branches) -> Conv1x1 -> BN -> SiLU
        self.fuse_conv = nn.Conv2d(
            self.out_channels * n_branches,
            self.out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )
        with torch.no_grad():
            # Identity init on Path 1 slice preserves pretrained flow; small Kaiming on aux slices avoids freeze
            nn.init.kaiming_normal_(self.fuse_conv.weight, mode="fan_out", nonlinearity="relu")
            self.fuse_conv.weight.mul_(float(aux_fuse_scale))
            eye = torch.eye(self.out_channels, dtype=self.fuse_conv.weight.dtype).reshape(
                self.out_channels, self.out_channels, 1, 1
            )
            self.fuse_conv.weight[:, : self.out_channels].copy_(eye)

        self.fuse_bn = nn.BatchNorm2d(self.out_channels, eps=orig_bn.eps, momentum=orig_bn.momentum)
        self.fuse_act = nn.SiLU(inplace=True)

    @torch.no_grad()
    def get_stem_stats(self) -> Dict[str, float]:
        """Return L2 norms of fuse_conv weights assigned to each path for paper diagnostics."""
        w = self.fuse_conv.weight  # (16, 16 * n_branches, 1, 1)
        c = self.out_channels
        stats: Dict[str, float] = {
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
        feats: List[torch.Tensor] = [self.local_branch(x)]
        if self.use_max and self.max_branch is not None:
            feats.append(self.max_branch(x))
        if self.use_smooth and self.smooth_branch is not None:
            feats.append(self.smooth_branch(x))
        fused = self.fuse_conv(torch.cat(feats, dim=1))
        return self.fuse_act(self.fuse_bn(fused))
