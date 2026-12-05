from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


def _copy_bn_params(dst_bn: nn.BatchNorm2d, src_bn: nn.BatchNorm2d) -> None:
    """Copy affine weights and running statistics from a pretrained (BatchNormAct2d / BatchNorm2d)."""
    with torch.no_grad():
        if dst_bn.weight is not None and src_bn.weight is not None:
            dst_bn.weight.copy_(src_bn.weight)
        if dst_bn.bias is not None and src_bn.bias is not None:
            dst_bn.bias.copy_(src_bn.bias)
        if dst_bn.running_mean is not None and src_bn.running_mean is not None:
            dst_bn.running_mean.copy_(src_bn.running_mean)
        if dst_bn.running_var is not None and src_bn.running_var is not None:
            dst_bn.running_var.copy_(src_bn.running_var)
        if dst_bn.num_batches_tracked is not None and src_bn.num_batches_tracked is not None:
            dst_bn.num_batches_tracked.copy_(src_bn.num_batches_tracked)


def _fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fold an eval-mode BatchNorm2d into its preceding Conv2d exactly."""
    w = conv.weight
    mean = bn.running_mean
    var = bn.running_var
    gamma = bn.weight
    beta = bn.bias
    std = torch.sqrt(var + bn.eps)
    scale = (gamma / std).reshape(-1, 1, 1, 1)
    w_fused = w * scale
    b_fused = beta - mean * (gamma / std)
    if conv.bias is not None:
        b_fused = b_fused + conv.bias * (gamma / std)
    return w_fused, b_fused


class SingleWide5x5Stem(nn.Module):
    """
    Single-branch Conv 5x5 (stride=1) stem used for ablation E2.
    Center 3x3 weights and BatchNorm2d statistics are inherited from the pretrained MobileViT stem
    (outer 5x5 ring zero-initialized) for apples-to-apples fairness against RepCrossStem.
    """

    def __init__(self, orig_stem: nn.Module) -> None:
        super().__init__()
        orig_conv: nn.Conv2d = orig_stem.conv
        orig_bn: nn.BatchNorm2d = orig_stem.bn

        in_ch = int(orig_conv.in_channels)
        out_ch = int(orig_conv.out_channels)

        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=5, stride=1, padding=2, bias=False)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, :, 1:4, 1:4].copy_(orig_conv.weight)

        self.bn = nn.BatchNorm2d(out_ch, eps=orig_bn.eps, momentum=orig_bn.momentum)
        _copy_bn_params(self.bn, orig_bn)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class RepCrossStem(nn.Module):
    """
    Asymmetric Cross-Scale Re-parameterizable Resolution-Preserving Stem (RepCross-Stem).

    Training graph (all branches use MobileViT-native BatchNorm2d + shared post-sum SiLU, stride=1):
      - Branch 1 (core 3x3):       Pretrained MobileViT Conv3x3 (stride=1, padding=1) + BN1
      - Branch 2 (horizontal 1x5): Conv1x5 (stride=1, padding=(0, 2)) + BN2  [if use_h_branch]
      - Branch 3 (vertical 5x1):   Conv5x1 (stride=1, padding=(2, 0)) + BN3  [if use_v_branch]
      - Output:                    SiLU(Z1 + Z2 + Z3)  ->  (B, 16, 124, 124)

    Inference / Deploy graph (via `switch_to_deploy()`):
      - Algebraically folds all active Conv+BN branches into a SINGLE Conv(kh, kw) + SiLU
        with zero multi-branch latency and bit-exact output (including image borders).
    """

    def __init__(
        self,
        orig_stem: nn.Module,
        use_h_branch: bool = True,
        use_v_branch: bool = True,
        init_aux_bn_weight: float = 0.1,
    ) -> None:
        super().__init__()
        orig_conv: nn.Conv2d = orig_stem.conv
        orig_bn: nn.BatchNorm2d = orig_stem.bn

        self.in_channels = int(orig_conv.in_channels)
        self.out_channels = int(orig_conv.out_channels)
        self.use_h_branch = bool(use_h_branch)
        self.use_v_branch = bool(use_v_branch)
        self.deploy = False

        # Branch 1: 100% pretrained 3x3 Conv + plain BatchNorm2d (no built-in act)
        self.conv_3x3 = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        with torch.no_grad():
            self.conv_3x3.weight.copy_(orig_conv.weight)

        self.bn_3x3 = nn.BatchNorm2d(self.out_channels, eps=orig_bn.eps, momentum=orig_bn.momentum)
        _copy_bn_params(self.bn_3x3, orig_bn)

        # Branch 2: Horizontal 1x5 strip conv + BN
        if self.use_h_branch:
            self.conv_1x5: Optional[nn.Conv2d] = nn.Conv2d(
                self.in_channels,
                self.out_channels,
                kernel_size=(1, 5),
                stride=1,
                padding=(0, 2),
                bias=False,
            )
            nn.init.kaiming_normal_(self.conv_1x5.weight, mode="fan_out", nonlinearity="relu")
            self.bn_1x5: Optional[nn.BatchNorm2d] = nn.BatchNorm2d(
                self.out_channels, eps=orig_bn.eps, momentum=orig_bn.momentum
            )
            with torch.no_grad():
                self.bn_1x5.weight.fill_(float(init_aux_bn_weight))
                self.bn_1x5.bias.zero_()
        else:
            self.conv_1x5 = None
            self.bn_1x5 = None

        # Branch 3: Vertical 5x1 strip conv + BN
        if self.use_v_branch:
            self.conv_5x1: Optional[nn.Conv2d] = nn.Conv2d(
                self.in_channels,
                self.out_channels,
                kernel_size=(5, 1),
                stride=1,
                padding=(2, 0),
                bias=False,
            )
            nn.init.kaiming_normal_(self.conv_5x1.weight, mode="fan_out", nonlinearity="relu")
            self.bn_5x1: Optional[nn.BatchNorm2d] = nn.BatchNorm2d(
                self.out_channels, eps=orig_bn.eps, momentum=orig_bn.momentum
            )
            with torch.no_grad():
                self.bn_5x1.weight.fill_(float(init_aux_bn_weight))
                self.bn_5x1.bias.zero_()
        else:
            self.conv_5x1 = None
            self.bn_5x1 = None

        self.reparam_conv: Optional[nn.Conv2d] = None
        self.act = nn.SiLU(inplace=True)

    def get_equivalent_kernel_bias(self) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
        """Compute exact equivalent single-conv kernel and bias in eval mode."""
        kh = 5 if self.use_v_branch else 3
        kw = 5 if self.use_h_branch else 3
        cy, cx = kh // 2, kw // 2

        w3, b3 = _fuse_conv_bn(self.conv_3x3, self.bn_3x3)
        w_eq = torch.zeros(
            (self.out_channels, self.in_channels, kh, kw),
            dtype=w3.dtype,
            device=w3.device,
        )
        w_eq[:, :, cy - 1 : cy + 2, cx - 1 : cx + 2] += w3
        b_eq = b3.clone()

        if self.use_h_branch and self.conv_1x5 is not None and self.bn_1x5 is not None:
            wh, bh = _fuse_conv_bn(self.conv_1x5, self.bn_1x5)
            w_eq[:, :, cy : cy + 1, cx - 2 : cx + 3] += wh
            b_eq = b_eq + bh

        if self.use_v_branch and self.conv_5x1 is not None and self.bn_5x1 is not None:
            wv, bv = _fuse_conv_bn(self.conv_5x1, self.bn_5x1)
            w_eq[:, :, cy - 2 : cy + 3, cx : cx + 1] += wv
            b_eq = b_eq + bv

        return w_eq, b_eq, (kh, kw)

    def switch_to_deploy(self) -> None:
        """Convert multi-branch training graph into a single equivalent Conv2d + SiLU in-place."""
        if self.deploy:
            return
        self.eval()
        w_eq, b_eq, (kh, kw) = self.get_equivalent_kernel_bias()
        reparam = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            kernel_size=(kh, kw),
            stride=1,
            padding=(kh // 2, kw // 2),
            bias=True,
        ).to(device=w_eq.device, dtype=w_eq.dtype)
        with torch.no_grad():
            reparam.weight.copy_(w_eq)
            reparam.bias.copy_(b_eq)

        self.reparam_conv = reparam
        # Remove training-only branches to free memory and simplify deployment graph
        self.conv_3x3 = None
        self.bn_3x3 = None
        self.conv_1x5 = None
        self.bn_1x5 = None
        self.conv_5x1 = None
        self.bn_5x1 = None
        self.deploy = True

    @torch.no_grad()
    def get_stem_stats(self) -> Dict[str, float]:
        """Return learned BN gamma magnitudes per branch for paper diagnostics."""
        if self.deploy:
            return {"deploy": 1.0}
        stats: Dict[str, float] = {
            "bn_3x3_abs_gamma_mean": round(float(self.bn_3x3.weight.abs().mean().item()), 5),
        }
        if self.bn_1x5 is not None:
            stats["bn_1x5_abs_gamma_mean"] = round(float(self.bn_1x5.weight.abs().mean().item()), 5)
        if self.bn_5x1 is not None:
            stats["bn_5x1_abs_gamma_mean"] = round(float(self.bn_5x1.weight.abs().mean().item()), 5)
        return stats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy and self.reparam_conv is not None:
            return self.act(self.reparam_conv(x))

        z = self.bn_3x3(self.conv_3x3(x))
        if self.use_h_branch and self.conv_1x5 is not None and self.bn_1x5 is not None:
            z = z + self.bn_1x5(self.conv_1x5(x))
        if self.use_v_branch and self.conv_5x1 is not None and self.bn_5x1 is not None:
            z = z + self.bn_5x1(self.conv_5x1(x))
        return self.act(z)
