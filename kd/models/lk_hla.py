from dataclasses import dataclass
from typing import Dict

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.cosine_head import replace_classifier_with_cosine_head
from models.freqproto_mobilevit import HFResidualStem, LSConvResidual


class LargeKernelKV2D(nn.Module):
    """
    Factorized Large-Kernel Context Injection (1xK + Kx1) for 2D Key/Value feature maps.
    Optionally Multi-Scale Strip (K={5, large_k}) to capture both tiny and elongated waste items.
    Zero-initialized residual gate preserves 100% of pretrained QKV representations at epoch 0.
    """

    def __init__(self, dim: int, large_k: int = 11, multi_scale: bool = False) -> None:
        super().__init__()
        self.multi_scale = bool(multi_scale)
        pad = large_k // 2
        self.dw = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=(1, large_k), padding=(0, pad), groups=dim, bias=False),
            nn.Conv2d(dim, dim, kernel_size=(large_k, 1), padding=(pad, 0), groups=dim, bias=False),
            nn.BatchNorm2d(dim),
        )
        if self.multi_scale:
            self.dw_small = nn.Sequential(
                nn.Conv2d(dim, dim, kernel_size=(1, 5), padding=(0, 2), groups=dim, bias=False),
                nn.Conv2d(dim, dim, kernel_size=(5, 1), padding=(2, 0), groups=dim, bias=False),
                nn.BatchNorm2d(dim),
            )
            self.gamma_s = nn.Parameter(torch.zeros(1, dim, 1, 1))
        else:
            self.dw_small = None
            self.gamma_s = None
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x_2d: torch.Tensor) -> torch.Tensor:
        out = x_2d + self.gamma * self.dw(x_2d)
        if self.multi_scale and self.dw_small is not None and self.gamma_s is not None:
            out = out + self.gamma_s * self.dw_small(x_2d)
        return out


class LosslessSpaceToDepthStem(nn.Module):
    """
    Lossless Space-to-Depth Entry Stem (PixelUnshuffle 2x2: 124x124x3 -> 62x62x12)
    fused as a zero-init residual alongside pretrained stride-2 stem.conv.
    Preserves 100% of raw 124x124 pixels while keeping GFLOPs (2xMACs) strictly <= 0.51!
    """

    def __init__(self, orig_stem: nn.Module, out_chs: int = 16) -> None:
        super().__init__()
        self.orig_stem = orig_stem
        self.s2d = nn.PixelUnshuffle(downscale_factor=2)
        self.proj = nn.Sequential(
            nn.Conv2d(12, out_chs, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_chs),
            nn.SiLU(inplace=True),
        )
        self.gamma = nn.Parameter(torch.zeros(1, out_chs, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.orig_stem(x)
        s2d_feat = self.proj(self.s2d(x))
        if s2d_feat.shape[-2:] != base.shape[-2:]:
            s2d_feat = F.adaptive_avg_pool2d(s2d_feat, output_size=base.shape[-2:])
        return base + self.gamma * s2d_feat


class DepthwiseAttnResWrapper(nn.Module):
    """
    Depth-wise Attention Residuals (AttnRes, inspired by SANA-Video 2.5):
    Instead of relying solely on s4 or static FPN weights, computes sample-adaptive
    softmax attention weights across multi-depth stage summaries (s2, s3, s4), allowing
    tiny waste objects to dynamically draw more fine detail from s2/s3 while large objects
    rely on s4. Zero-init residual preserves pretrained final_conv + head at epoch 0.
    """

    def __init__(self, backbone: nn.Module, s2_chs: int = 48, s3_chs: int = 64, out_chs: int = 320) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = backbone.head
        self.backbone.head = nn.Identity()

        self.proj2 = nn.Sequential(nn.Conv2d(s2_chs, out_chs, 1, bias=False), nn.BatchNorm2d(out_chs))
        self.proj3 = nn.Sequential(nn.Conv2d(s3_chs, out_chs, 1, bias=False), nn.BatchNorm2d(out_chs))
        self.query = nn.Parameter(torch.randn(1, 1, out_chs) * 0.02)
        self.scale = out_chs ** -0.5
        self.gamma = nn.Parameter(torch.zeros(1, out_chs, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.stem(x)
        x = self.backbone.stages[0](x)
        x = self.backbone.stages[1](x)
        s2 = self.backbone.stages[2](x)
        s3 = self.backbone.stages[3](s2)
        s4_pre = self.backbone.stages[4](s3)
        s4 = self.backbone.final_conv(s4_pre)  # (B, 320, H4, W4)

        b2 = self.proj2(F.adaptive_avg_pool2d(s2, s4.shape[-2:]))
        b3 = self.proj3(F.adaptive_avg_pool2d(s3, s4.shape[-2:]))
        b4 = s4

        # Sample-adaptive depth attention over pooled block summaries [b2, b3, b4]
        summaries = torch.stack([b2.mean(dim=(2, 3)), b3.mean(dim=(2, 3)), b4.mean(dim=(2, 3))], dim=1)  # (B, 3, C)
        s_norm = F.normalize(summaries, p=2, dim=-1)
        scores = (s_norm * self.query).sum(dim=-1) * (self.scale * 16.0)  # (B, 3)
        w = F.softmax(scores, dim=-1)  # (B, 3)

        agg = (
            w[:, 0].view(-1, 1, 1, 1) * b2
            + w[:, 1].view(-1, 1, 1, 1) * b3
            + w[:, 2].view(-1, 1, 1, 1) * b4
        )
        s4_out = s4 + self.gamma * agg
        return self.head(s4_out)


class WeightInheritingLKHLALayer(nn.Module):
    """
    Weight-Inheriting Large-Kernel Hybrid Linear-Softmax Attention Layer.

    Directly inherits 100% of pretrained weights from a timm Transformer Block:
      - norm1, attn.qkv, attn.proj, norm2, mlp
    while eliminating MobileViT's 2x2 sub-lattice unfold and upgrading the attention mechanism:
      1. Injects Factorized Large-Kernel Context (1xK + Kx1) directly into 2D K and V maps.
      2. Stage-adaptive attention mode (inspired by SANA Hybrid Linear-Softmax Attention):
           - attn_mode="linear": O(N * dh^2) Gated Linear Attention + Local Focus DWConv3x3
             on V (for high-token shallow stage s2: 31x31 = 961 tokens, zero unfold, zero blur).
           - attn_mode="softmax": Full-token Softmax Attention on all H*W tokens (for compact
             semantic stages s3/s4: 64-256 tokens, preserving maximum attention sharpness).
    """

    def __init__(
        self,
        orig_block: nn.Module,
        attn_mode: str = "softmax",
        large_k: int = 11,
        use_lk_kv: bool = True,
        multi_scale_kv: bool = False,
        use_local_focus: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = orig_block.norm1
        self.qkv = orig_block.attn.qkv
        self.proj = orig_block.attn.proj
        self.attn_drop_p = float(orig_block.attn.attn_drop.p)
        self.proj_drop = orig_block.attn.proj_drop
        self.norm2 = orig_block.norm2
        self.mlp = orig_block.mlp
        self.ls1 = orig_block.ls1
        self.ls2 = orig_block.ls2
        self.drop_path1 = orig_block.drop_path1
        self.drop_path2 = orig_block.drop_path2

        self.num_heads = int(orig_block.attn.num_heads)
        self.head_dim = int(orig_block.attn.head_dim)
        self.attn_dim = int(orig_block.attn.attn_dim)
        self.attn_mode = str(attn_mode)
        self.use_lk_kv = bool(use_lk_kv)
        self.use_local_focus = bool(use_local_focus)

        if self.use_lk_kv:
            self.lk_k = LargeKernelKV2D(self.attn_dim, large_k=large_k, multi_scale=multi_scale_kv)
            self.lk_v = LargeKernelKV2D(self.attn_dim, large_k=large_k, multi_scale=multi_scale_kv)
        else:
            self.lk_k = self.lk_v = None

        if self.attn_mode == "linear":
            # SANA-style Output Gate initialized near open (+2.0 -> sigmoid ~ 0.88)
            self.out_gate = nn.Linear(self.attn_dim, self.attn_dim, bias=True)
            nn.init.zeros_(self.out_gate.weight)
            nn.init.constant_(self.out_gate.bias, 2.0)
        else:
            self.out_gate = None

        if self.use_local_focus:
            # Local Focus 3x3 depthwise residual on V (restores high-frequency local sharpness)
            self.local_v = nn.Sequential(
                nn.Conv2d(self.attn_dim, self.attn_dim, kernel_size=3, padding=1, groups=self.attn_dim, bias=False),
                nn.BatchNorm2d(self.attn_dim),
            )
            self.local_gamma = nn.Parameter(torch.zeros(1, self.attn_dim, 1, 1))
        else:
            self.local_v = self.local_gamma = None

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """x: (B, N, C) where N = H * W."""
        B, N, C = x.shape
        x_n = self.norm1(x)

        qkv = self.qkv(x_n).reshape(B, N, 3, self.attn_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]  # each (B, N, C)

        # Inject Large-Kernel 2D context into K and V
        if self.use_lk_kv and self.lk_k is not None and self.lk_v is not None:
            k_2d = k.transpose(1, 2).reshape(B, C, H, W)
            v_2d = v.transpose(1, 2).reshape(B, C, H, W)
            k = self.lk_k(k_2d).flatten(2).transpose(1, 2)
            v_2d_lk = self.lk_v(v_2d)
            v = v_2d_lk.flatten(2).transpose(1, 2)
        else:
            v_2d_lk = v.transpose(1, 2).reshape(B, C, H, W)

        # Reshape to multi-head (B, h, N, dh)
        qh = q.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        kh = k.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        vh = v.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        if self.attn_mode == "linear":
            # SANA-inspired Gated Linear Attention: O(N * dh^2), full-grid unfold-free!
            q_pos = F.relu(qh) + 1e-4
            k_pos = F.relu(kh) + 1e-4
            kv_ctx = torch.matmul(k_pos.transpose(-2, -1), vh)  # (B, h, dh, dh)
            k_sum = k_pos.sum(dim=-2, keepdim=True).transpose(-2, -1)  # (B, h, dh, 1)
            num = torch.matmul(q_pos, kv_ctx)  # (B, h, N, dh)
            den = torch.matmul(q_pos, k_sum).clamp_min(1e-4)  # (B, h, N, 1)
            attn_out = (num / den).transpose(1, 2).reshape(B, N, C)
            if self.out_gate is not None:
                attn_out = attn_out * torch.sigmoid(self.out_gate(x_n))
        else:
            # Full-Token Softmax Attention across all H*W tokens (unfold-free!)
            attn_out = F.scaled_dot_product_attention(
                qh, kh, vh,
                dropout_p=self.attn_drop_p if self.training else 0.0,
            )
            attn_out = attn_out.transpose(1, 2).reshape(B, N, C)

        # Local Focus residual on V (high-frequency sharpness preservation)
        if self.use_local_focus and self.local_v is not None:
            loc = (self.local_gamma * self.local_v(v_2d_lk)).flatten(2).transpose(1, 2)
            attn_out = attn_out + loc

        attn_out = self.proj_drop(self.proj(attn_out))
        x = x + self.drop_path1(self.ls1(attn_out))
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x


class LKHLAMobileVitBlock(nn.Module):
    """
    Replaces MobileViTBlock's unfold(2x2) -> Transformer -> fold with an unfold-free,
    weight-inheriting LK-HLA stack operating directly on the full (H, W) spatial grid.
    Zero bilinear interpolation blur, zero sub-lattice isolation, 100% pretrained weights!
    """

    def __init__(
        self,
        orig_block: nn.Module,
        attn_mode: str = "softmax",
        large_k: int = 11,
        use_lk_kv: bool = True,
        multi_scale_kv: bool = False,
        use_local_focus: bool = True,
    ) -> None:
        super().__init__()
        self.conv_kxk = orig_block.conv_kxk
        self.conv_1x1 = orig_block.conv_1x1
        self.norm = orig_block.norm
        self.conv_proj = orig_block.conv_proj
        self.conv_fusion = orig_block.conv_fusion

        n_layers = len(orig_block.transformer)
        layers = []
        for idx, tb in enumerate(orig_block.transformer):
            if attn_mode == "interleaved":
                # SANA-style interleaved: Linear layers ending with a Softmax anchor (e.g. 3:1 or 2:1)
                layer_mode = "softmax" if (idx == n_layers - 1) else "linear"
            else:
                layer_mode = attn_mode
            layers.append(
                WeightInheritingLKHLALayer(
                    tb,
                    attn_mode=layer_mode,
                    large_k=large_k,
                    use_lk_kv=use_lk_kv,
                    multi_scale_kv=multi_scale_kv,
                    use_local_focus=use_local_focus,
                )
            )
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        y = self.conv_kxk(x)
        y = self.conv_1x1(y)  # (B, d, H, W)
        B, C, H, W = y.shape

        tokens = y.flatten(2).transpose(1, 2).contiguous()  # (B, H*W, d) — ZERO unfold!
        for layer in self.layers:
            tokens = layer(tokens, H, W)
        tokens = self.norm(tokens)

        y_out = tokens.transpose(1, 2).reshape(B, C, H, W).contiguous()
        y_out = self.conv_proj(y_out)
        if self.conv_fusion is not None:
            return self.conv_fusion(torch.cat((shortcut, y_out), dim=1))
        return y_out


@dataclass
class LKHLAConfig:
    name: str
    stem_stride: int = 1
    stage3_stride: int = 2        # 2 (default) or 1 (keeps s3=16x16 when stem_stride=2)
    stage4_stride: int = 2        # 2 -> s16 (s4=8x8); 1 -> s8 (s4=16x16)
    hf_stem: bool = True
    lossless_stem: bool = False   # Lossless Space-to-Depth (PixelUnshuffle 2x2) with stem_stride=2
    s2_mode: str = "linear"       # "linear" | "softmax" | "interleaved" | "orig"
    s3_mode: str = "softmax"      # "softmax" | "linear" | "interleaved"
    s4_mode: str = "softmax"      # "softmax" | "linear" | "interleaved"
    large_k: int = 11
    use_lk_kv: bool = True
    multi_scale_kv: bool = False  # Multi-scale strip K={5, large_k}
    use_local_focus: bool = True
    use_lsconv_s34: bool = False  # Optional Focus-Small LSConv residual at s3, s4
    use_attnres: bool = False     # SANA-Video 2.5 Depth-wise AttnRes across s2, s3, s4
    num_classes: int = 36
    cosine_scale: float = 16.0


def build_lkhla_mobilevit(cfg: LKHLAConfig, pretrained: bool = True) -> nn.Module:
    model = timm.create_model("mobilevit_xxs", pretrained=pretrained, num_classes=cfg.num_classes)

    if cfg.stem_stride == 1:
        model.stem.conv.stride = (1, 1)

    if cfg.lossless_stem:
        model.stem = LosslessSpaceToDepthStem(model.stem, out_chs=int(model.stem.conv.out_channels))
    elif cfg.hf_stem:
        model.stem = HFResidualStem(model.stem, out_chs=int(model.stem.conv.out_channels))

    if cfg.stage3_stride == 1:
        for mod in model.stages[3][0].modules():
            if isinstance(mod, nn.Conv2d) and mod.stride == (2, 2):
                mod.stride = (1, 1)

    if cfg.stage4_stride == 1:
        for mod in model.stages[4][0].modules():
            if isinstance(mod, nn.Conv2d) and mod.stride == (2, 2):
                mod.stride = (1, 1)

    stage_modes = {2: cfg.s2_mode, 3: cfg.s3_mode, 4: cfg.s4_mode}
    for st_idx, mode in stage_modes.items():
        if mode in ("linear", "softmax", "interleaved"):
            model.stages[st_idx][1] = LKHLAMobileVitBlock(
                model.stages[st_idx][1],
                attn_mode=mode,
                large_k=cfg.large_k,
                use_lk_kv=cfg.use_lk_kv,
                multi_scale_kv=cfg.multi_scale_kv,
                use_local_focus=cfg.use_local_focus,
            )

    if cfg.use_lsconv_s34:
        model.stages[3] = nn.Sequential(model.stages[3], LSConvResidual(chs=64, lkp_k=7, ska_k=3, group_chs=8))
        model.stages[4] = nn.Sequential(model.stages[4], LSConvResidual(chs=80, lkp_k=7, ska_k=3, group_chs=8))

    replaced, desc = replace_classifier_with_cosine_head(
        model, num_classes=cfg.num_classes, scale=cfg.cosine_scale
    )
    if not replaced:
        raise RuntimeError(f"Failed to install Cosine head: {desc}")

    if cfg.use_attnres:
        return DepthwiseAttnResWrapper(model, s2_chs=48, s3_chs=64, out_chs=320)
    return model


LKHLA_PRESETS: Dict[str, LKHLAConfig] = {
    # Pure Weight-Inheriting LK-HLA (100% unfold-free, 100% pretrained weights!)
    "E0_lkhla_s16_k11": LKHLAConfig(
        name="E0_lkhla_s16_k11", stem_stride=1, stage4_stride=2,
        s2_mode="linear", s3_mode="softmax", s4_mode="softmax", large_k=11,
    ),
    "E1_lkhla_s16_k7": LKHLAConfig(
        name="E1_lkhla_s16_k7", stem_stride=1, stage4_stride=2,
        s2_mode="linear", s3_mode="softmax", s4_mode="softmax", large_k=7,
    ),
    "E2_lkhla_s16_all_linear": LKHLAConfig(
        name="E2_lkhla_s16_all_linear", stem_stride=1, stage4_stride=2,
        s2_mode="linear", s3_mode="linear", s4_mode="linear", large_k=11,
    ),
    "E3_lkhla_s16_lsconv": LKHLAConfig(
        name="E3_lkhla_s16_lsconv", stem_stride=1, stage4_stride=2,
        s2_mode="linear", s3_mode="softmax", s4_mode="softmax", large_k=11, use_lsconv_s34=True,
    ),
    "E4_lkhla_s8_k11": LKHLAConfig(
        name="E4_lkhla_s8_k11", stem_stride=1, stage4_stride=1,
        s2_mode="linear", s3_mode="softmax", s4_mode="softmax", large_k=11,
    ),
    "E5_lkhla_s8_lsconv": LKHLAConfig(
        name="E5_lkhla_s8_lsconv", stem_stride=1, stage4_stride=1,
        s2_mode="linear", s3_mode="softmax", s4_mode="softmax", large_k=11, use_lsconv_s34=True,
    ),
    "E6_lkhla_s32_light": LKHLAConfig(
        name="E6_lkhla_s32_light", stem_stride=2, stage4_stride=2, hf_stem=False,
        s2_mode="linear", s3_mode="softmax", s4_mode="softmax", large_k=11,
    ),
    "E7_lkhla_s8_k11_bs64": LKHLAConfig(
        name="E7_lkhla_s8_k11_bs64", stem_stride=1, stage4_stride=1,
        s2_mode="linear", s3_mode="softmax", s4_mode="softmax", large_k=11,
    ),
    # === Novel Mechanisms for Wave 5 ===
    "E8_lkhla_s8_attnres": LKHLAConfig(
        name="E8_lkhla_s8_attnres", stem_stride=1, stage4_stride=1,
        s2_mode="linear", s3_mode="softmax", s4_mode="softmax", large_k=11, use_attnres=True,
    ),
    "E9_lkhla_s8_ms_strip_kv": LKHLAConfig(
        name="E9_lkhla_s8_ms_strip_kv", stem_stride=1, stage4_stride=1,
        s2_mode="linear", s3_mode="softmax", s4_mode="softmax", large_k=11, multi_scale_kv=True,
    ),
    "E10_lkhla_s8_interleaved_3to1": LKHLAConfig(
        name="E10_lkhla_s8_interleaved_3to1", stem_stride=1, stage4_stride=1,
        s2_mode="linear", s3_mode="interleaved", s4_mode="interleaved", large_k=11,
    ),
    "E11_lkhla_lossless_stem_s3": LKHLAConfig(
        name="E11_lkhla_lossless_stem_s3", stem_stride=2, stage3_stride=1, stage4_stride=2,
        hf_stem=False, lossless_stem=True,
        s2_mode="linear", s3_mode="softmax", s4_mode="softmax", large_k=11,
    ),
}
