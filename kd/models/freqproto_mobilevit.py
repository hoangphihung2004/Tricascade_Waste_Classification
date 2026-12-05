import math
from dataclasses import dataclass
from typing import Optional

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.cosine_head import NormedLinear


@dataclass
class ArchVariantConfig:
    """Principled architectural switches for LR / FreqProto-MobileViT-XXS."""

    name: str = "A0_baseline_s16"
    stem_stride: int = 1
    stage4_stride: int = 2          # 2 -> Stride-16 (s4=8x8); 1 -> Stride-8 (s4=16x16)
    hf_stem: bool = False           # High-frequency detail residual branch at 124x124 stem
    pad_aligned: bool = False       # Replace bilinear resize on odd 31x31 (s2) with reflect pad
    dense_patch_s3: bool = False    # patch_size=(1,1) in stage[3] (16x16 full global attention)
    dense_patch_s4: bool = False    # patch_size=(1,1) in stage[4] (8x8 or 16x16 full global attention)
    freq_decoupled: bool = False    # FD-MobileViTBlock in stages[2,3,4]
    pgsa_head: bool = False         # Prototype-Guided Spatial Aggregation head
    pgsa_use_s3: bool = True        # Fuse s3 mid-level features into PGSA head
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

    Addresses two structural failure modes of MobileViT on low-resolution (124x124) images:
      1. Eliminates double bilinear blurring on odd feature maps (31x31 at Stage 2) via
         reflect padding + exact crop, and optionally switches to dense full-token attention
         (patch_size=1) to eliminate Intra-Patch Sub-Lattice Isolation.
      2. Counteracts Transformer low-pass spectral collapse by explicitly decoupling high-frequency
         local details X_HF = X_L - AvgPool3x3(X_L) from Transformer global context X_G, mixed via
         a lightweight Cross-Sublattice DW mixer and a dynamic Spatial-Channel Spectral Gate.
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
            # Cross-sublattice local token mixer on folded global features
            self.cross_mix = nn.Sequential(
                nn.Conv2d(chs, chs, kernel_size=3, stride=1, padding=1, groups=chs, bias=False),
                nn.BatchNorm2d(chs),
            )
            # Dynamic spectral gate balancing high-frequency local cues vs low-pass global context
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

        # Local representation (pretrained)
        x_local = self.blk.conv_kxk(x)
        x_t = self.blk.conv_1x1(x_local)

        # Unfold with optional blur-free reflect padding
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

        # [B, C, new_h, new_w] -> [B * P, N, C]
        x_t = x_t.reshape(B * C * num_patch_h, patch_h, num_patch_w, patch_w).transpose(1, 2)
        x_t = x_t.reshape(B, C, num_patches, self.patch_area).transpose(1, 3).reshape(
            B * self.patch_area, num_patches, -1
        )

        # Global Transformer representation (pretrained)
        x_t = self.blk.transformer(x_t)
        x_t = self.blk.norm(x_t)

        # Fold back to [B, C, new_h, new_w]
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

        # Frequency-Decoupled Cross-Patch Residual Fusion
        x_hf = x_local - F.avg_pool2d(x_local, kernel_size=3, stride=1, padding=1)
        x_g_mix = self.cross_mix(x_global)
        gate = self.spectral_gate(torch.cat((x_hf, x_g_mix), dim=1))
        fd_res = gate * x_hf + (1.0 - gate) * x_g_mix
        return base_out + self.gamma * fd_res


class PGSAHead(nn.Module):
    """
    Prototype-Guided Spatial Aggregation (PGSA) Head with Cosine Classifier.

    Replaces uniform GlobalAvgPool with prototype-affinity-weighted spatial aggregation:
      1. Optionally aligns mid-level s3 features into the s4 spatial grid via a zero-init
         residual projection.
      2. Uses the NormedLinear classifier's own unit-norm class prototypes W to score each
         spatial token's semantic peakedness (LogSumExp of cosine similarities), automatically
         suppressing background tokens that otherwise hijack tail-class feature directions.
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

        # Learnable sharpness (beta), temperature (tau), and GAP->PGSA blend (alpha)
        self.beta = nn.Parameter(torch.tensor(6.0))
        self.tau = nn.Parameter(torch.tensor(1.0))
        self.pgsa_alpha = nn.Parameter(torch.tensor(float(init_alpha)))

        self.drop = nn.Dropout(p=float(drop_rate)) if drop_rate > 0 else nn.Identity()
        self.fc = NormedLinear(in_features=in_chs, out_features=num_classes, scale=scale)

        self._s3_cache: Optional[torch.Tensor] = None
        self.last_attn_map: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, s3: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.use_s3 and s3 is not None:
            if s3.shape[-2:] != x.shape[-2:]:
                s3 = F.adaptive_avg_pool2d(s3, output_size=x.shape[-2:])
            x = x + self.s3_gamma * self.s3_proj(s3)

        B, C, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, HW, C)

        # Prototype affinity using the classifier's own class prototypes
        t_norm = F.normalize(tokens, p=2, dim=-1)
        w_norm = F.normalize(self.fc.weight, p=2, dim=-1)  # (K, C)
        sim = torch.matmul(t_norm, w_norm.t())  # (B, HW, K)

        beta = self.beta.clamp(1.0, 20.0)
        tau = self.tau.clamp(0.1, 10.0)
        energy = tau * torch.logsumexp(beta * sim, dim=-1)  # (B, HW)
        attn = F.softmax(energy, dim=-1)  # (B, HW)
        self.last_attn_map = attn.detach().view(B, H, W)

        z_pgsa = torch.sum(attn.unsqueeze(-1) * tokens, dim=1)  # (B, C)
        z_gap = tokens.mean(dim=1)  # (B, C)
        blend = self.pgsa_alpha.clamp(0.0, 1.0)
        z = z_gap + blend * (z_pgsa - z_gap)

        z = self.drop(z)
        return self.fc(z)


class FreqProtoMobileViT(nn.Module):
    """Hook-free, deepcopy-safe wrapper routing s3 and s4 cleanly into PGSAHead."""

    def __init__(self, backbone: nn.Module, head: PGSAHead) -> None:
        super().__init__()
        self.backbone = backbone
        self.backbone.head = nn.Identity()
        self.head = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.stem(x)
        x = self.backbone.stages[0](x)
        x = self.backbone.stages[1](x)
        x = self.backbone.stages[2](x)
        s3 = self.backbone.stages[3](x)
        x = self.backbone.stages[4](s3)
        s4 = self.backbone.final_conv(x)
        return self.head(s4, s3)


def build_freqproto_mobilevit(cfg: ArchVariantConfig, pretrained: bool = True) -> nn.Module:
    """Build a MobileViT-XXS model enhanced with the selected principled architectural switches."""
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

    # 3. Blur-free / Full-token / Frequency-Decoupled MobileViTBlocks
    if cfg.pad_aligned or cfg.dense_patch_s3 or cfg.dense_patch_s4 or cfg.freq_decoupled:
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

    # 4. Head: PGSA-Head (with Cosine NormedLinear) vs standard GAP + Cosine NormedLinear
    if cfg.pgsa_head:
        pgsa = PGSAHead(
            in_chs=320,
            num_classes=cfg.num_classes,
            scale=cfg.cosine_scale,
            drop_rate=cfg.drop_rate,
            s3_chs=64,
            use_s3=cfg.pgsa_use_s3,
            init_alpha=cfg.pgsa_init_alpha,
        )
        return FreqProtoMobileViT(model, pgsa)
    else:
        from models.cosine_head import replace_classifier_with_cosine_head

        replaced, desc = replace_classifier_with_cosine_head(
            model, num_classes=cfg.num_classes, scale=cfg.cosine_scale
        )
        if not replaced:
            raise RuntimeError(f"Failed to install Cosine head: {desc}")
        return model


PRESET_VARIANTS = {
    "A0_baseline_s16": ArchVariantConfig(
        name="A0_baseline_s16",
        stem_stride=1,
        stage4_stride=2,
    ),
    "A1_dense_attn_pad": ArchVariantConfig(
        name="A1_dense_attn_pad",
        stem_stride=1,
        stage4_stride=2,
        hf_stem=True,
        pad_aligned=True,
        dense_patch_s3=True,
        dense_patch_s4=True,
    ),
    "A2_fd_mobilevit": ArchVariantConfig(
        name="A2_fd_mobilevit",
        stem_stride=1,
        stage4_stride=2,
        hf_stem=True,
        pad_aligned=True,
        dense_patch_s3=True,
        dense_patch_s4=True,
        freq_decoupled=True,
    ),
    "A3_pgsa_head": ArchVariantConfig(
        name="A3_pgsa_head",
        stem_stride=1,
        stage4_stride=2,
        pgsa_head=True,
        pgsa_use_s3=True,
    ),
    "A4_freqproto_s16": ArchVariantConfig(
        name="A4_freqproto_s16",
        stem_stride=1,
        stage4_stride=2,
        hf_stem=True,
        pad_aligned=True,
        dense_patch_s3=True,
        dense_patch_s4=True,
        freq_decoupled=True,
        pgsa_head=True,
        pgsa_use_s3=True,
    ),
    "A5_stride8_s4_16x16": ArchVariantConfig(
        name="A5_stride8_s4_16x16",
        stem_stride=1,
        stage4_stride=1,
        hf_stem=True,
        pad_aligned=True,
        dense_patch_s3=False,
        dense_patch_s4=False,
    ),
    "A6_freqproto_s8": ArchVariantConfig(
        name="A6_freqproto_s8",
        stem_stride=1,
        stage4_stride=1,
        hf_stem=True,
        pad_aligned=True,
        dense_patch_s3=False,
        dense_patch_s4=False,
        freq_decoupled=True,
        pgsa_head=True,
        pgsa_use_s3=True,
    ),
    "A7_freqproto_s8_drw": ArchVariantConfig(
        name="A7_freqproto_s8_drw",
        stem_stride=1,
        stage4_stride=1,
        hf_stem=True,
        pad_aligned=True,
        dense_patch_s3=False,
        dense_patch_s4=False,
        freq_decoupled=True,
        pgsa_head=True,
        pgsa_use_s3=True,
    ),
}
