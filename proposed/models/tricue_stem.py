from typing import Dict, List, Optional

import torch
import torch.nn as nn


def _copy_bn_to_plain(src_bn: nn.BatchNorm2d) -> nn.BatchNorm2d:
    """Copy pretrained timm BatchNormAct2d parameters/stats into a plain nn.BatchNorm2d (no internal SiLU)."""
    out_ch = int(src_bn.num_features)
    dst = nn.BatchNorm2d(out_ch, eps=src_bn.eps, momentum=src_bn.momentum)
    with torch.no_grad():
        if src_bn.weight is not None:
            dst.weight.copy_(src_bn.weight)
        if src_bn.bias is not None:
            dst.bias.copy_(src_bn.bias)
        if src_bn.running_mean is not None:
            dst.running_mean.copy_(src_bn.running_mean)
        if src_bn.running_var is not None:
            dst.running_var.copy_(src_bn.running_var)
        if src_bn.num_batches_tracked is not None:
            dst.num_batches_tracked.copy_(src_bn.num_batches_tracked)
    return dst


class Align96TriCueStem(nn.Module):
    """
    Patch-Aligned Tri-Path Stem (Align96-TriCue, Single-SiLU: 3x124x124 -> 16x96x96).

    Maps 124x124 input to 96x96 (= 3 * 32, strictly divisible by 2^5 so every downstream
    MobileViT stage 96 -> 48 -> 24 -> 12 -> 6 is even with zero bilinear resize blur),
    keeping total model GFLOPs at 0.4061 (< 0.51, 37% lighter than stride=1 E1 at 0.6443 GFLOPs)
    while leaving +0.104 GFLOPs headroom for Step B (LSConv + Hybrid Linear Attention).

    100% pure CNN + Pooling (zero F.interpolate), 100% MobileViT-native BatchNorm2d + SiLU,
    no manual alpha weights, and SINGLE SiLU after fusion (avoiding double-SiLU distortion):
      - Path 1 (Full-Res Local):  Orig Conv3x3 (s=1, 124^2) -> BN1 -> AdaptiveAvgPool2d(96)
      - Path 2 (Salient Max):     AdaptiveMaxPool2d(96) -> Conv1x1 (3->16) -> BN2
      - Path 3 (Smooth Context):  AdaptiveAvgPool2d(96) -> Conv3x3 (3->16, p=1) -> BN3
      - Aggregation (>=2 paths):  Concat(16*K) -> Conv1x1 (16*K -> 16) [I_16 init on Path 1] -> SiLU
      - Single-path (K=1):        Orig Conv3x3 (s=1, 124^2) -> BN1 -> SiLU -> AdaptiveAvgPool2d(96)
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

        n_branches = 1 + int(self.use_max) + int(self.use_smooth)
        self.local_pool = nn.AdaptiveAvgPool2d((self.target_size, self.target_size))

        if n_branches == 1:
            # 1-path ablation reference (A1): Pretrained Conv3x3(s=1) -> BN -> SiLU -> AvgPool(96)
            orig_conv.stride = (1, 1)
            self.single_stem: Optional[nn.Module] = orig_stem
            self.conv_local: Optional[nn.Conv2d] = None
            self.bn_local: Optional[nn.BatchNorm2d] = None
            self.max_branch: Optional[nn.Sequential] = None
            self.smooth_branch: Optional[nn.Sequential] = None
            self.fuse_conv: Optional[nn.Conv2d] = None
            self.act: Optional[nn.SiLU] = None
            return

        # Multi-path Single-SiLU (PreAct): Path 1 keeps 100% pretrained Conv3x3 + plain BN1 (no internal SiLU)
        self.single_stem = None
        self.conv_local = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        with torch.no_grad():
            self.conv_local.weight.copy_(orig_conv.weight)
        self.bn_local = _copy_bn_to_plain(orig_bn)

        # Path 2: Salient peaks & specular edges via AdaptiveMaxPool2d(96) -> Conv 1x1 -> BN2
        if self.use_max:
            self.max_branch = nn.Sequential(
                nn.AdaptiveMaxPool2d((self.target_size, self.target_size)),
                nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(self.out_channels, eps=orig_bn.eps, momentum=orig_bn.momentum),
            )
            nn.init.kaiming_normal_(self.max_branch[1].weight, mode="fan_out", nonlinearity="relu")
        else:
            self.max_branch = None

        # Path 3: Smooth regional context via AdaptiveAvgPool2d(96) -> Conv 3x3 -> BN3
        if self.use_smooth:
            self.smooth_branch = nn.Sequential(
                nn.AdaptiveAvgPool2d((self.target_size, self.target_size)),
                nn.Conv2d(self.in_channels, self.out_channels, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(self.out_channels, eps=orig_bn.eps, momentum=orig_bn.momentum),
            )
            nn.init.kaiming_normal_(self.smooth_branch[1].weight, mode="fan_out", nonlinearity="relu")
        else:
            self.smooth_branch = None

        # Cross-path 1x1 linear mixing + SINGLE SiLU (I_16 init on Path 1 preserves pretrained stats at epoch 0)
        self.fuse_conv = nn.Conv2d(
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
        self.act = nn.SiLU(inplace=True)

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
        if self.single_stem is not None:
            return self.local_pool(self.single_stem(x))

        assert self.conv_local is not None and self.bn_local is not None
        assert self.fuse_conv is not None and self.act is not None

        feats: List[torch.Tensor] = [self.local_pool(self.bn_local(self.conv_local(x)))]
        if self.use_max and self.max_branch is not None:
            feats.append(self.max_branch(x))
        if self.use_smooth and self.smooth_branch is not None:
            feats.append(self.smooth_branch(x))
        return self.act(self.fuse_conv(torch.cat(feats, dim=1)))
