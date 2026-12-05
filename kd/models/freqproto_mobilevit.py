import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.cosine_head import NormedLinear


@dataclass
class ArchVariantConfig:
    """Principled architectural switches for LR / FreqProto-MobileViT & MobileSwin-FPN."""

    name: str = "A0_baseline_s16"
    stem_stride: int = 1
    stage4_stride: int = 2          # 2 -> Stride-16 (s4=8x8); 1 -> Stride-8 (s4=16x16)
    hf_stem: bool = False           # High-frequency detail residual branch at 124x124 stem
    pad_aligned: bool = False       # Replace bilinear resize on odd 31x31 (s2) with reflect pad
    dense_patch_s3: bool = False    # patch_size=(1,1) in stage[3] (16x16 full global attention)
    dense_patch_s4: bool = False    # patch_size=(1,1) in stage[4] (8x8 or 16x16 full global attention)
    freq_decoupled: bool = False    # FD-MobileViTBlock in stages[2,3,4]
    use_swin: bool = False          # Replace MobileViT sub-lattice unfold with Swin W-MSA / SW-MSA
    swin_window_size: int = 8       # Window size for MobileSwinBlock (4 or 8)
    use_bifpn: bool = False         # Lightweight Bi-Directional Feature Pyramid (s2, s3, s4)
    bifpn_channels: int = 96        # Compact pyramid width
    use_lsconv_s2: bool = False     # LSNet "See Large 7x7, Focus Small Dynamic 3x3" at stage[2]
    use_lsconv_s3: bool = False     # LSConv at stage[3]
    use_lsconv_s4: bool = False     # LSConv at stage[4]
    use_twin_grn: bool = False      # Twin (Feature + H/W Slice) Attention + GRN at s4
    head_dim: int = 320             # 320 (default) or 512 (expanded Cosine hypersphere)
    hybrid_gem: bool = False        # Stable 0.5*GAP + 0.5*GeM (p clamped to [1, 4])
    pgsa_head: bool = False         # Prototype-Guided Spatial Aggregation head
    pgsa_use_s3: bool = True        # Fuse s3 mid-level features into PGSA head (when not using BiFPN)
    pgsa_init_alpha: float = 0.25   # Initial blend between GAP and PGSA
    drop_rate: float = 0.1
    num_classes: int = 36
    cosine_scale: float = 16.0


class HFResidualStem(nn.Module):
    """
    Wraps pretrained stem ConvNormAct with an explicit high-frequency residual branch:
        x_hf = x - AvgPool3x3(x)
        out  = stem(x) + gamma * BN(Conv3x3(x_hf))
    Zero-initialized gamma preserves pretrained ImageNet representations at epoch 0.
    """

    def __init__(self, orig_stem: nn.Module, out_chs: int = 16) -> None:
        super().__init__()
        self.orig_stem = orig_stem
        self.hf_conv = nn.Sequential(
            nn.Conv2d(3, out_chs, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_chs),
            nn.SiLU(inplace=True),
        )
        self.gamma = nn.Parameter(torch.zeros(1, out_chs, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.orig_stem(x)
        x_hf = x - F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        hf_feat = self.hf_conv(x_hf)
        if hf_feat.shape[-2:] != base.shape[-2:]:
            hf_feat = F.adaptive_avg_pool2d(hf_feat, output_size=base.shape[-2:])
        return base + self.gamma * hf_feat


class FDMobileVitBlock(nn.Module):
    """
    Frequency-Decoupled, Blur-Free MobileViTBlock wrapper around a pretrained timm MobileVitBlock.
    """

    def __init__(
        self,
        orig_block: nn.Module,
        pad_aligned: bool = True,
        dense_patch: bool = False,
        freq_decoupled: bool = True,
    ) -> None:
        super().__init__()
        self.blk = orig_block
        self.pad_aligned = bool(pad_aligned)
        self.dense_patch = bool(dense_patch)
        self.freq_decoupled = bool(freq_decoupled)

        if self.dense_patch:
            self.patch_size = (1, 1)
            self.patch_area = 1
        else:
            self.patch_size = tuple(orig_block.patch_size)
            self.patch_area = int(orig_block.patch_area)

        if self.freq_decoupled:
            chs = int(orig_block.conv_proj.conv.out_channels)
            mid = max(16, chs // 4)
            self.cross_mix = nn.Sequential(
                nn.Conv2d(chs, chs, kernel_size=3, stride=1, padding=1, groups=chs, bias=False),
                nn.BatchNorm2d(chs),
            )
            self.spectral_gate = nn.Sequential(
                nn.Conv2d(chs * 2, mid, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid),
                nn.SiLU(inplace=True),
                nn.Conv2d(mid, chs, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )
            self.gamma = nn.Parameter(torch.zeros(1, chs, 1, 1))
        else:
            self.cross_mix = None
            self.spectral_gate = None
            self.gamma = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x

        x_local = self.blk.conv_kxk(x)
        x_t = self.blk.conv_1x1(x_local)

        patch_h, patch_w = self.patch_size
        B, C, H, W = x_t.shape
        new_h = math.ceil(H / patch_h) * patch_h
        new_w = math.ceil(W / patch_w) * patch_w
        num_patch_h, num_patch_w = new_h // patch_h, new_w // patch_w
        num_patches = num_patch_h * num_patch_w

        pad_h, pad_w = new_h - H, new_w - W
        need_resize = (pad_h != 0) or (pad_w != 0)
        if need_resize:
            if self.pad_aligned:
                x_t = F.pad(x_t, (0, pad_w, 0, pad_h), mode="reflect")
            else:
                x_t = F.interpolate(x_t, size=(new_h, new_w), mode="bilinear", align_corners=False)

        x_t = x_t.reshape(B * C * num_patch_h, patch_h, num_patch_w, patch_w).transpose(1, 2)
        x_t = x_t.reshape(B, C, num_patches, self.patch_area).transpose(1, 3).reshape(
            B * self.patch_area, num_patches, -1
        )

        x_t = self.blk.transformer(x_t)
        x_t = self.blk.norm(x_t)

        x_t = x_t.contiguous().view(B, self.patch_area, num_patches, -1)
        x_t = x_t.transpose(1, 3).reshape(B * C * num_patch_h, num_patch_w, patch_h, patch_w)
        x_t = x_t.transpose(1, 2).reshape(B, C, new_h, new_w)

        if need_resize:
            if self.pad_aligned:
                x_t = x_t[:, :, :H, :W].contiguous()
            else:
                x_t = F.interpolate(x_t, size=(H, W), mode="bilinear", align_corners=False)

        x_global = self.blk.conv_proj(x_t)

        if self.blk.conv_fusion is not None:
            base_out = self.blk.conv_fusion(torch.cat((shortcut, x_global), dim=1))
        else:
            base_out = x_global

        if not self.freq_decoupled:
            return base_out

        x_hf = x_local - F.avg_pool2d(x_local, kernel_size=3, stride=1, padding=1)
        x_g_mix = self.cross_mix(x_global)
        gate = self.spectral_gate(torch.cat((x_hf, x_g_mix), dim=1))
        fd_res = gate * x_hf + (1.0 - gate) * x_g_mix
        return base_out + self.gamma * fd_res


def _window_partition(x: torch.Tensor, win: int) -> torch.Tensor:
    """(B, H, W, C) -> (B * num_win, win * win, C)."""
    B, H, W, C = x.shape
    x = x.view(B, H // win, win, W // win, win, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, win * win, C)
    return windows


def _window_reverse(windows: torch.Tensor, win: int, H: int, W: int) -> torch.Tensor:
    """(B * num_win, win * win, C) -> (B, H, W, C)."""
    B = int(windows.shape[0] / (H * W / win / win))
    x = windows.view(B, H // win, W // win, win, win, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class MobileSwinBlock(nn.Module):
    """
    MobileSwin Block: replaces MobileViT's isolated 2x2 sub-lattice unfold with Swin-style
    alternating Regular Window Attention (W-MSA) and Shifted Window Attention (SW-MSA),
    reusing 100% of the pretrained MobileViT TransformerBlock weights (+0 extra transformer params).

    - Uses reflect-padding on odd feature maps (e.g. 31x31 -> 32x32) to prevent bilinear blurring.
    - Alternates W-MSA (even layers) and cyclic-shifted SW-MSA (odd layers, shift = win // 2)
      across the L Transformer blocks inside each stage, enabling contiguous local-to-global
      cross-window interaction with dramatically lower SDPA cost than sub-lattice unfold.
    - Optionally pairs with Frequency-Decoupled Spectral Gate fusion.
    """

    def __init__(
        self,
        orig_block: nn.Module,
        window_size: int = 8,
        freq_decoupled: bool = False,
    ) -> None:
        super().__init__()
        self.blk = orig_block
        self.window_size = int(window_size)
        self.freq_decoupled = bool(freq_decoupled)

        if self.freq_decoupled:
            chs = int(orig_block.conv_proj.conv.out_channels)
            mid = max(16, chs // 4)
            self.spectral_gate = nn.Sequential(
                nn.Conv2d(chs * 2, mid, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid),
                nn.SiLU(inplace=True),
                nn.Conv2d(mid, chs, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )
            self.gamma = nn.Parameter(torch.zeros(1, chs, 1, 1))
        else:
            self.spectral_gate = None
            self.gamma = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x_local = self.blk.conv_kxk(x)
        x_t = self.blk.conv_1x1(x_local)  # (B, d, H, W)

        B, C, H, W = x_t.shape
        win = min(self.window_size, H, W)
        # Ensure H, W are multiples of win via reflect padding (blur-free)
        pad_h = (win - H % win) % win
        pad_w = (win - W % win) % win
        if pad_h > 0 or pad_w > 0:
            x_t = F.pad(x_t, (0, pad_w, 0, pad_h), mode="reflect")
        _, _, Hp, Wp = x_t.shape

        # (B, Hp, Wp, C)
        x_hwc = x_t.permute(0, 2, 3, 1).contiguous()
        shift = win // 2 if (Hp > win or Wp > win) else 0

        for idx, tblock in enumerate(self.blk.transformer):
            use_shift = (shift > 0) and (idx % 2 == 1)
            if use_shift:
                x_in = torch.roll(x_hwc, shifts=(-shift, -shift), dims=(1, 2))
            else:
                x_in = x_hwc

            x_win = _window_partition(x_in, win)  # (B * nW, win*win, C)
            x_win = tblock(x_win)
            x_out = _window_reverse(x_win, win, Hp, Wp)

            if use_shift:
                x_hwc = torch.roll(x_out, shifts=(shift, shift), dims=(1, 2))
            else:
                x_hwc = x_out

        x_hwc = self.blk.norm(x_hwc)
        x_t = x_hwc.permute(0, 3, 1, 2).contiguous()
        if pad_h > 0 or pad_w > 0:
            x_t = x_t[:, :, :H, :W].contiguous()

        x_global = self.blk.conv_proj(x_t)
        if self.blk.conv_fusion is not None:
            base_out = self.blk.conv_fusion(torch.cat((shortcut, x_global), dim=1))
        else:
            base_out = x_global

        if not self.freq_decoupled:
            return base_out

        x_hf = x_local - F.avg_pool2d(x_local, kernel_size=3, stride=1, padding=1)
        gate = self.spectral_gate(torch.cat((x_hf, x_global), dim=1))
        fd_res = gate * x_hf + (1.0 - gate) * x_global
        return base_out + self.gamma * fd_res


class _DepthwiseSepConv(nn.Module):
    def __init__(self, chs: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(chs, chs, kernel_size=3, stride=1, padding=1, groups=chs, bias=False),
            nn.Conv2d(chs, chs, kernel_size=1, bias=False),
            nn.BatchNorm2d(chs),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LiteBiFPNNeck(nn.Module):
    """
    Lightweight Bi-Directional Feature Pyramid Neck (s2, s3, s4) with fast-normalized
    learnable fusion weights for multi-scale small-object waste recognition at 124x124.

    Enriches final_conv(s4) (320ch) via a zero-initialized residual projection so pretrained
    backbone & final_conv representations are preserved at epoch 0.
    """

    def __init__(
        self,
        s2_chs: int = 48,
        s3_chs: int = 64,
        s4_chs: int = 80,
        fpn_chs: int = 96,
        out_chs: int = 320,
    ) -> None:
        super().__init__()
        self.lat2 = nn.Sequential(nn.Conv2d(s2_chs, fpn_chs, 1, bias=False), nn.BatchNorm2d(fpn_chs))
        self.lat3 = nn.Sequential(nn.Conv2d(s3_chs, fpn_chs, 1, bias=False), nn.BatchNorm2d(fpn_chs))
        self.lat4 = nn.Sequential(nn.Conv2d(s4_chs, fpn_chs, 1, bias=False), nn.BatchNorm2d(fpn_chs))

        # Fast-normalized fusion weights (BiFPN)
        self.w_td3 = nn.Parameter(torch.ones(2))
        self.w_td2 = nn.Parameter(torch.ones(2))
        self.w_bu3 = nn.Parameter(torch.ones(3))
        self.w_bu4 = nn.Parameter(torch.ones(2))

        self.conv_td3 = _DepthwiseSepConv(fpn_chs)
        self.conv_td2 = _DepthwiseSepConv(fpn_chs)
        self.conv_bu3 = _DepthwiseSepConv(fpn_chs)
        self.conv_bu4 = _DepthwiseSepConv(fpn_chs)

        self.out_proj = nn.Sequential(
            nn.Conv2d(fpn_chs, out_chs, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_chs),
            nn.SiLU(inplace=True),
        )
        self.gamma = nn.Parameter(torch.zeros(1, out_chs, 1, 1))

    @staticmethod
    def _norm_w(w: torch.Tensor) -> torch.Tensor:
        w_pos = F.relu(w)
        return w_pos / (w_pos.sum() + 1e-4)

    def forward(self, s2: torch.Tensor, s3: torch.Tensor, s4_pre: torch.Tensor, s4_final: torch.Tensor) -> torch.Tensor:
        p2 = self.lat2(s2)
        p3 = self.lat3(s3)
        p4 = self.lat4(s4_pre)

        # Top-down semantic enrichment
        w = self._norm_w(self.w_td3)
        p4_to_3 = F.interpolate(p4, size=p3.shape[-2:], mode="bilinear", align_corners=False) if p4.shape[-2:] != p3.shape[-2:] else p4
        p3_td = self.conv_td3(w[0] * p3 + w[1] * p4_to_3)

        w = self._norm_w(self.w_td2)
        p3_to_2 = F.interpolate(p3_td, size=p2.shape[-2:], mode="bilinear", align_corners=False)
        p2_td = self.conv_td2(w[0] * p2 + w[1] * p3_to_2)

        # Bottom-up fine-detail aggregation
        w = self._norm_w(self.w_bu3)
        p2_to_3 = F.adaptive_avg_pool2d(p2_td, output_size=p3.shape[-2:])
        p3_out = self.conv_bu3(w[0] * p3 + w[1] * p3_td + w[2] * p2_to_3)

        w = self._norm_w(self.w_bu4)
        p3_to_4 = F.adaptive_avg_pool2d(p3_out, output_size=p4.shape[-2:]) if p3_out.shape[-2:] != p4.shape[-2:] else p3_out
        p4_out = self.conv_bu4(w[0] * p4 + w[1] * p3_to_4)

        return s4_final + self.gamma * self.out_proj(p4_out)


class PGSAHead(nn.Module):
    """
    Prototype-Guided Spatial Aggregation (PGSA) Head with Cosine Classifier.
    """

    def __init__(
        self,
        in_chs: int = 320,
        num_classes: int = 36,
        scale: float = 16.0,
        drop_rate: float = 0.1,
        s3_chs: int = 64,
        use_s3: bool = True,
        init_alpha: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_chs = int(in_chs)
        self.num_classes = int(num_classes)
        self.use_s3 = bool(use_s3)

        if self.use_s3:
            self.s3_proj = nn.Sequential(
                nn.Conv2d(s3_chs, in_chs, kernel_size=1, bias=False),
                nn.BatchNorm2d(in_chs),
                nn.SiLU(inplace=True),
            )
            self.s3_gamma = nn.Parameter(torch.zeros(1, in_chs, 1, 1))
        else:
            self.s3_proj = None
            self.s3_gamma = None

        self.beta = nn.Parameter(torch.tensor(6.0))
        self.tau = nn.Parameter(torch.tensor(1.0))
        self.pgsa_alpha = nn.Parameter(torch.tensor(float(init_alpha)))

        self.drop = nn.Dropout(p=float(drop_rate)) if drop_rate > 0 else nn.Identity()
        self.fc = NormedLinear(in_features=in_chs, out_features=num_classes, scale=scale)
        self.last_attn_map: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, s3: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.use_s3 and s3 is not None:
            if s3.shape[-2:] != x.shape[-2:]:
                s3 = F.adaptive_avg_pool2d(s3, output_size=x.shape[-2:])
            x = x + self.s3_gamma * self.s3_proj(s3)

        B, C, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, HW, C)

        t_norm = F.normalize(tokens, p=2, dim=-1)
        w_norm = F.normalize(self.fc.weight, p=2, dim=-1)
        sim = torch.matmul(t_norm, w_norm.t())

        beta = self.beta.clamp(1.0, 20.0)
        tau = self.tau.clamp(0.1, 10.0)
        energy = tau * torch.logsumexp(beta * sim, dim=-1)
        attn = F.softmax(energy, dim=-1)
        self.last_attn_map = attn.detach().view(B, H, W)

        z_pgsa = torch.sum(attn.unsqueeze(-1) * tokens, dim=1)
        z_gap = tokens.mean(dim=1)
        blend = self.pgsa_alpha.clamp(0.0, 1.0)
        z = z_gap + blend * (z_pgsa - z_gap)

        z = self.drop(z)
        return self.fc(z)


class LSConvResidual(nn.Module):
    """
    "See Large, Focus Small" (LSConv, inspired by LSNet CVPR 2025) as a zero-init residual
    wrapper that preserves 100% of pretrained backbone weights at epoch 0:
      - See Large (LKP): 7x7 depthwise perception + lightweight bottleneck generates
        spatially-adaptive 3x3 aggregation kernels W(i, j) per channel group.
      - Focus Small (SKA): applies the context-generated 3x3 dynamic kernel onto each
        spatial neighborhood via unfold + weighted sum.
    """

    def __init__(self, chs: int, lkp_k: int = 7, ska_k: int = 3, group_chs: int = 8) -> None:
        super().__init__()
        self.chs = int(chs)
        self.ska_k = int(ska_k)
        self.groups = max(1, chs // group_chs)
        assert chs % self.groups == 0, f"chs={chs} must be divisible by groups={self.groups}"
        self.c_per_g = chs // self.groups
        mid = max(16, chs // 2)

        # Large-Kernel Perception ("See Large")
        self.lkp = nn.Sequential(
            nn.Conv2d(chs, chs, kernel_size=lkp_k, stride=1, padding=lkp_k // 2, groups=chs, bias=False),
            nn.BatchNorm2d(chs),
            nn.Conv2d(chs, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, self.groups * (ska_k * ska_k), kernel_size=1, bias=True),
        )
        self.out_bn = nn.BatchNorm2d(chs)
        self.gamma = nn.Parameter(torch.zeros(1, chs, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        ks2 = self.ska_k * self.ska_k
        # Generate spatially-varying small-kernel weights normalized over 3x3 neighborhood
        w = self.lkp(x).view(B, self.groups, 1, ks2, H, W)
        w = F.softmax(w, dim=3)
        # Small-Kernel Aggregation ("Focus Small")
        x_unf = F.unfold(x, kernel_size=self.ska_k, padding=self.ska_k // 2)
        x_unf = x_unf.view(B, self.groups, self.c_per_g, ks2, H, W)
        y = (x_unf * w).sum(dim=3).reshape(B, C, H, W)
        return x + self.gamma * self.out_bn(y)


class TwinSliceAttentionGRN(nn.Module):
    """
    Twin Attention (Feature-based Channel Attention + Spatial H/W Slice Attention, inspired by
    CDM 2026) paired with Global Response Normalization (GRN) to prevent inter-channel feature
    collapse across 36 imbalanced waste classes. Zero-init residual preserves pretrained weights.
    """

    def __init__(self, chs: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(16, chs // reduction)
        # 1. Feature-based attention (channel)
        self.feat_attn = nn.Sequential(
            nn.Conv2d(chs, mid, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, chs, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        # 2. Slice-based attention (horizontal + vertical spatial slices)
        self.slice_h = nn.Sequential(
            nn.Conv2d(chs, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, chs, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.slice_w = nn.Sequential(
            nn.Conv2d(chs, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, chs, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        # 3. Global Response Normalization (GRN)
        self.grn_gamma = nn.Parameter(torch.zeros(1, chs, 1, 1))
        self.grn_beta = nn.Parameter(torch.zeros(1, chs, 1, 1))
        self.res_gamma = nn.Parameter(torch.zeros(1, chs, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Feature-based attention
        af = self.feat_attn(x.mean(dim=(2, 3), keepdim=True))
        # Slice-based attention (H-slice and W-slice)
        ah = self.slice_h(x.mean(dim=3, keepdim=True))
        aw = self.slice_w(x.mean(dim=2, keepdim=True))
        y = x * af * (0.5 * (ah + aw))
        # GRN channel competition
        gx = torch.norm(y, p=2, dim=(2, 3), keepdim=True)
        nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
        y = y + self.grn_gamma * (y * nx) + self.grn_beta
        return x + self.res_gamma * y


class CosineHybridGeMHead(nn.Module):
    """
    Cosine Classifier Head with optional Hybrid GAP + GeM Pooling (clamped p in [1, 4]
    to prevent sharp-token overfitting while focusing on small waste foregrounds).
    """

    def __init__(
        self,
        in_chs: int = 320,
        num_classes: int = 36,
        scale: float = 16.0,
        drop_rate: float = 0.1,
        hybrid_gem: bool = True,
    ) -> None:
        super().__init__()
        self.hybrid_gem = bool(hybrid_gem)
        if self.hybrid_gem:
            self.gem_p = nn.Parameter(torch.ones(1, in_chs, 1, 1) * 2.0)
        else:
            self.gem_p = None
        self.drop = nn.Dropout(p=float(drop_rate)) if drop_rate > 0 else nn.Identity()
        self.fc = NormedLinear(in_features=in_chs, out_features=num_classes, scale=scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z_gap = x.mean(dim=(2, 3))
        if self.hybrid_gem and self.gem_p is not None:
            p = self.gem_p.clamp(1.0, 4.0)
            x_pos = F.relu(x).clamp(min=1e-6)
            z_gem = (x_pos.pow(p).mean(dim=(2, 3))).pow(1.0 / p.squeeze(-1).squeeze(-1))
            z = 0.5 * z_gap + 0.5 * z_gem
        else:
            z = z_gap
        z = self.drop(z)
        return self.fc(z)


class UnifiedMobileWrapper(nn.Module):
    """Hook-free, deepcopy-safe wrapper supporting LiteBiFPNNeck, TwinSliceAttentionGRN, and custom heads."""

    def __init__(
        self,
        backbone: nn.Module,
        bifpn: Optional[LiteBiFPNNeck] = None,
        twin_grn: Optional[TwinSliceAttentionGRN] = None,
        custom_head: Optional[nn.Module] = None,
        is_pgsa: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.bifpn = bifpn
        self.twin_grn = twin_grn
        if custom_head is not None:
            self.backbone.head = nn.Identity()
            self.head = custom_head
            self._use_pgsa = bool(is_pgsa)
        else:
            self.head = backbone.head
            self.backbone.head = nn.Identity()
            self._use_pgsa = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.stem(x)
        x = self.backbone.stages[0](x)
        x = self.backbone.stages[1](x)
        s2 = self.backbone.stages[2](x)
        s3 = self.backbone.stages[3](s2)
        s4_pre = self.backbone.stages[4](s3)
        s4 = self.backbone.final_conv(s4_pre)
        if self.bifpn is not None:
            s4 = self.bifpn(s2, s3, s4_pre, s4)
        if self.twin_grn is not None:
            s4 = self.twin_grn(s4)
        if self._use_pgsa:
            return self.head(s4, s3)
        return self.head(s4)


def build_freqproto_mobilevit(cfg: ArchVariantConfig, pretrained: bool = True) -> nn.Module:
    """Build a MobileViT-XXS / MobileSwin-FPN model with the selected architectural switches."""
    model = timm.create_model(
        "mobilevit_xxs",
        pretrained=pretrained,
        num_classes=cfg.num_classes,
    )

    # 1. Resolution-preserving entry (stem stride=1)
    if cfg.stem_stride == 1:
        model.stem.conv.stride = (1, 1)

    if cfg.hf_stem:
        out_chs = int(model.stem.conv.out_channels)
        model.stem = HFResidualStem(model.stem, out_chs=out_chs)

    # 2. Optional Stride-8 high-res Stage 4 (s4 = 16x16 = 256 tokens on 124x124)
    if cfg.stage4_stride == 1:
        for mod in model.stages[4][0].modules():
            if isinstance(mod, nn.Conv2d) and mod.stride == (2, 2):
                mod.stride = (1, 1)

    # 3. Transformer blocks: MobileSwin (W-MSA / SW-MSA) OR FD-MobileViTBlock
    if cfg.use_swin:
        for st_idx in (2, 3, 4):
            model.stages[st_idx][1] = MobileSwinBlock(
                model.stages[st_idx][1],
                window_size=cfg.swin_window_size,
                freq_decoupled=cfg.freq_decoupled,
            )
    elif cfg.pad_aligned or cfg.dense_patch_s3 or cfg.dense_patch_s4 or cfg.freq_decoupled:
        if cfg.pad_aligned or cfg.freq_decoupled:
            model.stages[2][1] = FDMobileVitBlock(
                model.stages[2][1],
                pad_aligned=cfg.pad_aligned,
                dense_patch=False,
                freq_decoupled=cfg.freq_decoupled,
            )
        if cfg.dense_patch_s3 or cfg.freq_decoupled:
            model.stages[3][1] = FDMobileVitBlock(
                model.stages[3][1],
                pad_aligned=cfg.pad_aligned,
                dense_patch=cfg.dense_patch_s3,
                freq_decoupled=cfg.freq_decoupled,
            )
        if cfg.dense_patch_s4 or cfg.freq_decoupled:
            model.stages[4][1] = FDMobileVitBlock(
                model.stages[4][1],
                pad_aligned=cfg.pad_aligned,
                dense_patch=cfg.dense_patch_s4,
                freq_decoupled=cfg.freq_decoupled,
            )

    # 3b. Optional "See Large, Focus Small" (LSConv) residual blocks at stages[2, 3, 4]
    if cfg.use_lsconv_s2:
        model.stages[2] = nn.Sequential(model.stages[2], LSConvResidual(chs=48, lkp_k=7, ska_k=3, group_chs=8))
    if cfg.use_lsconv_s3:
        model.stages[3] = nn.Sequential(model.stages[3], LSConvResidual(chs=64, lkp_k=7, ska_k=3, group_chs=8))
    if cfg.use_lsconv_s4:
        model.stages[4] = nn.Sequential(model.stages[4], LSConvResidual(chs=80, lkp_k=7, ska_k=3, group_chs=8))

    # 3c. Optional expanded final_conv (320 -> 512) preserving pretrained 320 channels
    head_dim = int(cfg.head_dim)
    if head_dim != 320:
        old_conv = model.final_conv.conv
        old_bn = model.final_conv.bn
        new_fc = nn.Sequential(
            nn.Conv2d(old_conv.in_channels, head_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(head_dim),
            nn.SiLU(inplace=True),
        )
        with torch.no_grad():
            n_copy = min(320, head_dim)
            new_fc[0].weight[:n_copy].copy_(old_conv.weight[:n_copy])
            new_fc[1].weight[:n_copy].copy_(old_bn.weight[:n_copy])
            new_fc[1].bias[:n_copy].copy_(old_bn.bias[:n_copy])
            new_fc[1].running_mean[:n_copy].copy_(old_bn.running_mean[:n_copy])
            new_fc[1].running_var[:n_copy].copy_(old_bn.running_var[:n_copy])
        model.final_conv = new_fc

    # 4. Neck (LiteBiFPN + TwinSliceAttentionGRN) + Head (PGSA, Hybrid GeM, or Cosine GAP)
    bifpn = LiteBiFPNNeck(fpn_chs=cfg.bifpn_channels, out_chs=head_dim) if cfg.use_bifpn else None
    twin_grn = TwinSliceAttentionGRN(chs=head_dim, reduction=8) if cfg.use_twin_grn else None

    if cfg.pgsa_head:
        pgsa = PGSAHead(
            in_chs=head_dim,
            num_classes=cfg.num_classes,
            scale=cfg.cosine_scale,
            drop_rate=cfg.drop_rate,
            s3_chs=64,
            use_s3=(cfg.pgsa_use_s3 and not cfg.use_bifpn),
            init_alpha=cfg.pgsa_init_alpha,
        )
        return UnifiedMobileWrapper(model, bifpn=bifpn, twin_grn=twin_grn, custom_head=pgsa, is_pgsa=True)

    if cfg.hybrid_gem or head_dim != 320:
        custom_head = CosineHybridGeMHead(
            in_chs=head_dim,
            num_classes=cfg.num_classes,
            scale=cfg.cosine_scale,
            drop_rate=cfg.drop_rate,
            hybrid_gem=cfg.hybrid_gem,
        )
        return UnifiedMobileWrapper(model, bifpn=bifpn, twin_grn=twin_grn, custom_head=custom_head, is_pgsa=False)

    from models.cosine_head import replace_classifier_with_cosine_head

    replaced, desc = replace_classifier_with_cosine_head(
        model, num_classes=cfg.num_classes, scale=cfg.cosine_scale
    )
    if not replaced:
        raise RuntimeError(f"Failed to install Cosine head: {desc}")

    if bifpn is not None or twin_grn is not None:
        return UnifiedMobileWrapper(model, bifpn=bifpn, twin_grn=twin_grn, custom_head=None, is_pgsa=False)
    return model


PRESET_VARIANTS: Dict[str, ArchVariantConfig] = {
    # === Wave 1: FreqProto-MobileViT ===
    "A0_baseline_s16": ArchVariantConfig(name="A0_baseline_s16", stem_stride=1, stage4_stride=2),
    "A1_dense_attn_pad": ArchVariantConfig(
        name="A1_dense_attn_pad", stem_stride=1, stage4_stride=2,
        hf_stem=True, pad_aligned=True, dense_patch_s3=True, dense_patch_s4=True,
    ),
    "A2_fd_mobilevit": ArchVariantConfig(
        name="A2_fd_mobilevit", stem_stride=1, stage4_stride=2,
        hf_stem=True, pad_aligned=True, dense_patch_s3=True, dense_patch_s4=True, freq_decoupled=True,
    ),
    "A3_pgsa_head": ArchVariantConfig(
        name="A3_pgsa_head", stem_stride=1, stage4_stride=2, pgsa_head=True, pgsa_use_s3=True,
    ),
    "A4_freqproto_s16": ArchVariantConfig(
        name="A4_freqproto_s16", stem_stride=1, stage4_stride=2,
        hf_stem=True, pad_aligned=True, dense_patch_s3=True, dense_patch_s4=True,
        freq_decoupled=True, pgsa_head=True, pgsa_use_s3=True,
    ),
    "A5_stride8_s4_16x16": ArchVariantConfig(
        name="A5_stride8_s4_16x16", stem_stride=1, stage4_stride=1,
        hf_stem=True, pad_aligned=True, dense_patch_s3=False, dense_patch_s4=False,
    ),
    "A6_freqproto_s8": ArchVariantConfig(
        name="A6_freqproto_s8", stem_stride=1, stage4_stride=1,
        hf_stem=True, pad_aligned=True, dense_patch_s3=False, dense_patch_s4=False,
        freq_decoupled=True, pgsa_head=True, pgsa_use_s3=True,
    ),
    "A7_freqproto_s8_drw": ArchVariantConfig(
        name="A7_freqproto_s8_drw", stem_stride=1, stage4_stride=1,
        hf_stem=True, pad_aligned=True, dense_patch_s3=False, dense_patch_s4=False,
        freq_decoupled=True, pgsa_head=True, pgsa_use_s3=True,
    ),
    # === Wave 2: MobileSwin (W-MSA / SW-MSA) + Lite-BiFPN ===
    "B0_mobileswin_w4_s16": ArchVariantConfig(
        name="B0_mobileswin_w4_s16", stem_stride=1, stage4_stride=2,
        use_swin=True, swin_window_size=4,
    ),
    "B1_mobileswin_w8_s16": ArchVariantConfig(
        name="B1_mobileswin_w8_s16", stem_stride=1, stage4_stride=2,
        use_swin=True, swin_window_size=8,
    ),
    "B2_mobilevit_bifpn_s16": ArchVariantConfig(
        name="B2_mobilevit_bifpn_s16", stem_stride=1, stage4_stride=2,
        use_bifpn=True, bifpn_channels=96,
    ),
    "B3_mobileswin_w8_bifpn_s16": ArchVariantConfig(
        name="B3_mobileswin_w8_bifpn_s16", stem_stride=1, stage4_stride=2,
        hf_stem=True, use_swin=True, swin_window_size=8, use_bifpn=True, bifpn_channels=96,
    ),
    "B4_mobileswin_w8_s8": ArchVariantConfig(
        name="B4_mobileswin_w8_s8", stem_stride=1, stage4_stride=1,
        hf_stem=True, use_swin=True, swin_window_size=8,
    ),
    "B5_dense_attn_bifpn_s16": ArchVariantConfig(
        name="B5_dense_attn_bifpn_s16", stem_stride=1, stage4_stride=2,
        hf_stem=True, pad_aligned=True, dense_patch_s3=True, dense_patch_s4=True,
        use_bifpn=True, bifpn_channels=96,
    ),
    "B6_mobileswin_w8_bifpn_s8": ArchVariantConfig(
        name="B6_mobileswin_w8_bifpn_s8", stem_stride=1, stage4_stride=1,
        hf_stem=True, use_swin=True, swin_window_size=8, use_bifpn=True, bifpn_channels=96,
    ),
    "B7_stride8_bifpn64_s8": ArchVariantConfig(
        name="B7_stride8_bifpn64_s8", stem_stride=1, stage4_stride=1,
        hf_stem=True, pad_aligned=True, dense_patch_s3=False, dense_patch_s4=False,
        use_bifpn=True, bifpn_channels=64,
    ),
    # === Wave 3: "See Large, Focus Small" (LSConv) + Twin-Slice-GRN + Cosine-512 + Hybrid GeM ===
    "C0_s8_dense_s4": ArchVariantConfig(
        name="C0_s8_dense_s4", stem_stride=1, stage4_stride=1,
        hf_stem=True, pad_aligned=True, dense_patch_s3=False, dense_patch_s4=True,
    ),
    "C1_s8_lsconv_s34": ArchVariantConfig(
        name="C1_s8_lsconv_s34", stem_stride=1, stage4_stride=1,
        hf_stem=True, pad_aligned=True, use_lsconv_s3=True, use_lsconv_s4=True,
    ),
    "C2_s8_lsconv_all": ArchVariantConfig(
        name="C2_s8_lsconv_all", stem_stride=1, stage4_stride=1,
        hf_stem=True, pad_aligned=True, use_lsconv_s2=True, use_lsconv_s3=True, use_lsconv_s4=True,
    ),
    "C3_s16_lsconv_all": ArchVariantConfig(
        name="C3_s16_lsconv_all", stem_stride=1, stage4_stride=2,
        hf_stem=True, pad_aligned=True, dense_patch_s3=True, dense_patch_s4=True,
        use_lsconv_s2=True, use_lsconv_s3=True, use_lsconv_s4=True,
    ),
    "C4_s8_lsconv_twin_grn": ArchVariantConfig(
        name="C4_s8_lsconv_twin_grn", stem_stride=1, stage4_stride=1,
        hf_stem=True, pad_aligned=True, use_lsconv_s3=True, use_lsconv_s4=True,
        use_twin_grn=True,
    ),
    "C5_s8_lsconv_cos512_gem": ArchVariantConfig(
        name="C5_s8_lsconv_cos512_gem", stem_stride=1, stage4_stride=1,
        hf_stem=True, pad_aligned=True, use_lsconv_s3=True, use_lsconv_s4=True,
        head_dim=512, hybrid_gem=True,
    ),
    "C6_s8_lsconv_160ep": ArchVariantConfig(
        name="C6_s8_lsconv_160ep", stem_stride=1, stage4_stride=1,
        hf_stem=True, pad_aligned=True, use_lsconv_s3=True, use_lsconv_s4=True,
    ),
    "C7_flagship_lsconv_twin_cos512_160ep": ArchVariantConfig(
        name="C7_flagship_lsconv_twin_cos512_160ep", stem_stride=1, stage4_stride=1,
        hf_stem=True, pad_aligned=True, dense_patch_s4=False,
        use_lsconv_s3=True, use_lsconv_s4=True, use_twin_grn=True,
        head_dim=512, hybrid_gem=True,
    ),
}
