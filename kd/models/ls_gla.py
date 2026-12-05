import math
from dataclasses import dataclass
from typing import Dict, Optional

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.cosine_head import replace_classifier_with_cosine_head


class LSGLA(nn.Module):
    """
    Large-See, Focus-Small Gated Hybrid Linear Attention (LS-GLA).

    Model-agnostic 2D attention / token-mixing module: (B, C, H, W) -> (B, C, H, W).
    Designed specifically to replace/upgrade MobileViT's fragmented unfold->MHSA->fold
    on low-resolution (124x124) fine-grained images while remaining plug-and-play for any
    CNN or Vision Transformer backbone:

      1. See Large (Factorized Large-Kernel Context):
           U_L = DWConv_{K x 1}(DWConv_{1 x K}(X)),  K in {7, 9, 11}
         Captures broad contiguous spatial context (nearly global on small maps) at O(2K*C)
         cost without sub-lattice unfold or bilinear resizing.

      2. Global Branch — Unfold-Free Gated Linear Attention (inspired by SANA):
           Q = W_Q(X),  K = W_K(U_L),  V = W_V(U_L),  g = sigmoid(W_g(X))
           Z_global = g * [ phi(Q) (phi(K)^T V) / (phi(Q) (phi(K)^T 1) + eps) ]
         Full-grid O(N * d_h^2) global interaction across all H*W tokens with large-kernel
         context-enriched Keys & Values.

      3. Local Focus Branch — Context-Guided Dynamic 3x3 Attention (SKA) + Adaptive Detail:
           W(i,j) = Softmax_9(MLP_1x1(U_L))
           Z_focus(i,j) = sum_{3x3} W_{i,j} * X_{3x3}
           X_detail = X - Z_focus   (+0 FLOPs adaptive high-pass residual!)
         Restores fine-grained boundary & material sharpness lost by linear attention.

      4. Unified Output Projection:
           out = BN(PWConv(Z_global + Z_focus + alpha * X_detail))
         In residual mode: Y = X + gamma * out (zero-init gamma preserves pretrained weights).
         In replace mode:  Y = out (directly replaces unfold->Transformer->fold).
    """

    def __init__(
        self,
        chs: int,
        num_heads: int = 4,
        large_k: int = 11,
        focus_k: int = 3,
        group_chs: int = 8,
        use_gla: bool = True,
        use_focus: bool = True,
        use_detail: bool = True,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.chs = int(chs)
        self.num_heads = int(num_heads)
        assert chs % num_heads == 0, f"chs={chs} must be divisible by num_heads={num_heads}"
        self.head_dim = chs // num_heads
        self.large_k = int(large_k)
        self.focus_k = int(focus_k)
        self.use_gla = bool(use_gla)
        self.use_focus = bool(use_focus)
        self.use_detail = bool(use_detail)
        self.residual = bool(residual)

        pad = large_k // 2
        # 1. See Large: factorized 1xK + Kx1 large-kernel depthwise perception
        self.lkp_dw = nn.Sequential(
            nn.Conv2d(chs, chs, kernel_size=(1, large_k), padding=(0, pad), groups=chs, bias=False),
            nn.Conv2d(chs, chs, kernel_size=(large_k, 1), padding=(pad, 0), groups=chs, bias=False),
            nn.BatchNorm2d(chs),
            nn.SiLU(inplace=True),
        )

        # 2. Global Branch: Large-Kernel Gated Linear Attention (SANA-inspired, unfold-free)
        if self.use_gla:
            self.q_proj = nn.Conv2d(chs, chs, kernel_size=1, bias=False)
            self.kv_proj = nn.Conv2d(chs, chs * 2, kernel_size=1, bias=False)
            self.gate_proj = nn.Conv2d(chs, chs, kernel_size=1, bias=True)
            self.gla_norm = nn.BatchNorm2d(chs)
        else:
            self.q_proj = self.kv_proj = self.gate_proj = self.gla_norm = None

        # 3. Local Focus Branch: Context-Guided Dynamic 3x3 Aggregation (SKA) + Adaptive Detail
        if self.use_focus:
            self.groups = max(1, chs // group_chs)
            while chs % self.groups != 0 and self.groups > 1:
                self.groups -= 1
            self.c_per_g = chs // self.groups
            mid = max(16, chs // 2)
            self.ska_gen = nn.Sequential(
                nn.Conv2d(chs, mid, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid),
                nn.SiLU(inplace=True),
                nn.Conv2d(mid, self.groups * (focus_k * focus_k), kernel_size=1, bias=True),
            )
            self.context_gate = nn.Sequential(
                nn.Conv2d(chs, chs, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )
            if self.use_detail:
                self.detail_alpha = nn.Parameter(torch.full((1, chs, 1, 1), 0.25))
            else:
                self.detail_alpha = None
        else:
            self.ska_gen = self.context_gate = self.detail_alpha = None

        # 4. Output mixing
        self.out_proj = nn.Sequential(
            nn.Conv2d(chs, chs, kernel_size=1, bias=False),
            nn.BatchNorm2d(chs),
        )
        if self.residual:
            self.gamma = nn.Parameter(torch.zeros(1, chs, 1, 1))
        else:
            self.gamma = None

    def _gla_forward(self, x: torch.Tensor, u_l: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        N = H * W
        h = self.num_heads
        dh = self.head_dim

        q = self.q_proj(x).view(B, h, dh, N)
        kv = self.kv_proj(u_l).view(B, 2, h, dh, N)
        k, v = kv[:, 0], kv[:, 1]  # (B, h, dh, N)

        # Positive kernel feature map phi(.) = ReLU(.) + eps (stable in fp32/bf16)
        q_pos = F.relu(q) + 1e-4
        k_pos = F.relu(k) + 1e-4

        # Associative O(N * dh^2) linear attention:
        # S = phi(K)^T V  -> (B, h, dh, dh)
        # num = phi(Q) S  -> (B, h, dh, N)
        # Normalize per-head scale cleanly
        k_pos_t = k_pos.transpose(-1, -2)  # (B, h, N, dh)
        v_t = v.transpose(-1, -2)          # (B, h, N, dh)
        q_pos_t = q_pos.transpose(-1, -2)  # (B, h, N, dh)

        kv_ctx = torch.matmul(k_pos, v_t)  # (B, h, dh, dh)
        k_sum = k_pos.sum(dim=-1, keepdim=True)  # (B, h, dh, 1)

        num = torch.matmul(q_pos_t, kv_ctx)  # (B, h, N, dh)
        den = torch.matmul(q_pos_t, k_sum).clamp_min(1e-4)  # (B, h, N, 1)
        out = (num / den).transpose(-1, -2).reshape(B, C, H, W)

        gate = torch.sigmoid(self.gate_proj(x))
        return self.gla_norm(gate * out)

    def _focus_forward(self, x: torch.Tensor, u_l: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        ks = self.focus_k
        ks2 = ks * ks
        w = self.ska_gen(u_l).view(B, self.groups, 1, ks2, H, W)
        w = F.softmax(w, dim=3)
        x_unf = F.unfold(x, kernel_size=ks, padding=ks // 2).view(B, self.groups, self.c_per_g, ks2, H, W)
        z_focus = (x_unf * w).sum(dim=3).reshape(B, C, H, W)

        a_l = self.context_gate(u_l)
        out = a_l * z_focus
        if self.use_detail and self.detail_alpha is not None:
            x_detail = x - z_focus
            out = out + self.detail_alpha * x_detail
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u_l = self.lkp_dw(x)

        fused = None
        if self.use_gla:
            z_g = self._gla_forward(x, u_l)
            fused = z_g
        if self.use_focus:
            z_f = self._focus_forward(x, u_l)
            fused = z_f if fused is None else (fused + z_f)
        if fused is None:
            fused = u_l

        out = self.out_proj(fused)
        if self.residual and self.gamma is not None:
            return x + self.gamma * out
        return out


class MobileViTLSGLAReplaceBlock(nn.Module):
    """
    Replaces MobileViTBlock's fragmented unfold -> Transformer(MHSA) -> fold directly with
    stacked LS-GLA blocks (+ FFN) operating natively on the full 2D grid (B, d, H, W).
    Preserves pretrained conv_kxk, conv_1x1, conv_proj, and conv_fusion!
    """

    def __init__(
        self,
        orig_block: nn.Module,
        large_k: int = 11,
        depth: int = 2,
        use_gla: bool = True,
        use_focus: bool = True,
        use_detail: bool = True,
    ) -> None:
        super().__init__()
        self.conv_kxk = orig_block.conv_kxk
        self.conv_1x1 = orig_block.conv_1x1
        self.conv_proj = orig_block.conv_proj
        self.conv_fusion = orig_block.conv_fusion

        d = int(orig_block.conv_1x1.out_channels)
        layers = []
        for _ in range(depth):
            layers.append(
                LSGLA(
                    chs=d,
                    num_heads=4,
                    large_k=large_k,
                    focus_k=3,
                    group_chs=8,
                    use_gla=use_gla,
                    use_focus=use_focus,
                    use_detail=use_detail,
                    residual=True,
                )
            )
            # Lightweight channel FFN (2x expansion, matching MobileViT Transformer MLP ratio)
            layers.append(_ConvFFN(d, mlp_ratio=2.0))
        self.mixer = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        y = self.conv_kxk(x)
        y = self.conv_1x1(y)
        y = self.mixer(y)
        y = self.conv_proj(y)
        if self.conv_fusion is not None:
            y = self.conv_fusion(torch.cat((shortcut, y), dim=1))
        return y


class _ConvFFN(nn.Module):
    def __init__(self, chs: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        mid = int(chs * mlp_ratio)
        self.net = nn.Sequential(
            nn.Conv2d(chs, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, chs, kernel_size=1, bias=False),
            nn.BatchNorm2d(chs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class _MobileViTBlockWithLSGLA(nn.Module):
    """
    Pretrained-preserving upgrade of MobileViTBlock:
      - Fixes odd-size bilinear blur via reflect-padding (e.g. 15x15 or 31x31)
      - Keeps 100% pretrained Transformer weights intact
      - Augments the token-mixing pathway with LS-GLA (zero-init residual) right in
        transformer space (d-dim) OR after fusion (out_chs).
    """

    def __init__(
        self,
        orig_block: nn.Module,
        large_k: int = 11,
        use_gla: bool = True,
        use_focus: bool = True,
        use_detail: bool = True,
        dense_patch: bool = False,
    ) -> None:
        super().__init__()
        self.blk = orig_block
        self.dense_patch = bool(dense_patch)
        if self.dense_patch:
            self.patch_size = (1, 1)
            self.patch_area = 1
        else:
            self.patch_size = tuple(orig_block.patch_size)
            self.patch_area = int(orig_block.patch_area)

        d = int(orig_block.conv_1x1.out_channels)
        self.lsgla = LSGLA(
            chs=d,
            num_heads=4,
            large_k=large_k,
            focus_k=3,
            group_chs=8,
            use_gla=use_gla,
            use_focus=use_focus,
            use_detail=use_detail,
            residual=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x_local = self.blk.conv_kxk(x)
        x_d = self.blk.conv_1x1(x_local)  # (B, d, H, W)

        # Path A: Pretrained MobileViT Transformer (with blur-free reflect pad)
        patch_h, patch_w = self.patch_size
        B, C, H, W = x_d.shape
        new_h = math.ceil(H / patch_h) * patch_h
        new_w = math.ceil(W / patch_w) * patch_w
        pad_h, pad_w = new_h - H, new_w - W
        x_t = F.pad(x_d, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h > 0 or pad_w > 0) else x_d

        num_patch_h, num_patch_w = new_h // patch_h, new_w // patch_w
        num_patches = num_patch_h * num_patch_w
        x_t = x_t.reshape(B * C * num_patch_h, patch_h, num_patch_w, patch_w).transpose(1, 2)
        x_t = x_t.reshape(B, C, num_patches, self.patch_area).transpose(1, 3).reshape(
            B * self.patch_area, num_patches, -1
        )
        x_t = self.blk.transformer(x_t)
        x_t = self.blk.norm(x_t)
        x_t = x_t.contiguous().view(B, self.patch_area, num_patches, -1)
        x_t = x_t.transpose(1, 3).reshape(B * C * num_patch_h, num_patch_w, patch_h, patch_w)
        x_t = x_t.transpose(1, 2).reshape(B, C, new_h, new_w)
        if pad_h > 0 or pad_w > 0:
            x_t = x_t[:, :, :H, :W].contiguous()

        # Path B: LS-GLA (Large-Kernel Gated Hybrid Linear Attention + Focus Small + Detail)
        x_t = self.lsgla(x_t)

        x_global = self.blk.conv_proj(x_t)
        if self.blk.conv_fusion is not None:
            return self.blk.conv_fusion(torch.cat((shortcut, x_global), dim=1))
        return x_global


@dataclass
class LSGLAConfig:
    name: str
    mode: str = "hybrid"          # "replace" | "hybrid" | "plugin_stage"
    stem_stride: int = 2          # 2 keeps TRUE GFLOPs (2xMACs) strictly <= 0.51!
    stage3_stride: int = 2        # 1 -> keeps s3=16x16
    stage4_stride: int = 2        # 1 -> keeps s4=8x8 (or 16x16 if stage3_stride=1)
    large_k: int = 11             # Large kernel size (7, 9, 11)
    use_gla: bool = True          # Gated Linear Global Attention
    use_focus: bool = True        # Dynamic 3x3 Focus Small
    use_detail: bool = True       # Adaptive High-Pass Detail (X - Z_focus)
    dense_patch_s34: bool = False # patch=1 in stages[3,4]
    hf_stem: bool = False         # Optional HF detail residual stem
    num_classes: int = 36
    cosine_scale: float = 16.0


def build_lsgla_mobilevit(cfg: LSGLAConfig, pretrained: bool = True) -> nn.Module:
    model = timm.create_model("mobilevit_xxs", pretrained=pretrained, num_classes=cfg.num_classes)

    if cfg.stem_stride == 1:
        model.stem.conv.stride = (1, 1)

    if cfg.hf_stem:
        from models.freqproto_mobilevit import HFResidualStem

        model.stem = HFResidualStem(model.stem, out_chs=int(model.stem.conv.out_channels))

    if cfg.stage3_stride == 1:
        for mod in model.stages[3][0].modules():
            if isinstance(mod, nn.Conv2d) and mod.stride == (2, 2):
                mod.stride = (1, 1)

    if cfg.stage4_stride == 1:
        for mod in model.stages[4][0].modules():
            if isinstance(mod, nn.Conv2d) and mod.stride == (2, 2):
                mod.stride = (1, 1)

    if cfg.mode == "none":
        pass
    elif cfg.mode == "replace":
        # Directly replace unfold -> Transformer -> fold in stages[2, 3, 4] with LS-GLA
        depths = {2: 1, 3: 2, 4: 2}
        for st_idx in (2, 3, 4):
            model.stages[st_idx][1] = MobileViTLSGLAReplaceBlock(
                model.stages[st_idx][1],
                large_k=cfg.large_k,
                depth=depths[st_idx],
                use_gla=cfg.use_gla,
                use_focus=cfg.use_focus,
                use_detail=cfg.use_detail,
            )
    elif cfg.mode == "hybrid":
        # Upgrade MobileViTBlock attention with blur-free reflect-pad + LS-GLA (keeps 100% pretrained)
        for st_idx in (2, 3, 4):
            dp = cfg.dense_patch_s34 and (st_idx in (3, 4))
            model.stages[st_idx][1] = _MobileViTBlockWithLSGLA(
                model.stages[st_idx][1],
                large_k=cfg.large_k,
                use_gla=cfg.use_gla,
                use_focus=cfg.use_focus,
                use_detail=cfg.use_detail,
                dense_patch=dp,
            )
    elif cfg.mode == "plugin_stage":
        # Pure model-agnostic drop-in LS-GLA appended after stages[2, 3, 4]
        stage_chs = {2: 48, 3: 64, 4: 80}
        for st_idx, c in stage_chs.items():
            model.stages[st_idx] = nn.Sequential(
                model.stages[st_idx],
                LSGLA(
                    chs=c,
                    num_heads=4,
                    large_k=cfg.large_k,
                    focus_k=3,
                    group_chs=8,
                    use_gla=cfg.use_gla,
                    use_focus=cfg.use_focus,
                    use_detail=cfg.use_detail,
                    residual=True,
                ),
            )
    else:
        raise ValueError(f"Unknown mode: {cfg.mode}")

    replaced, desc = replace_classifier_with_cosine_head(
        model, num_classes=cfg.num_classes, scale=cfg.cosine_scale
    )
    if not replaced:
        raise RuntimeError(f"Failed to install Cosine head: {desc}")
    return model


LSGLA_PRESETS: Dict[str, LSGLAConfig] = {
    # All strictly <= 0.51 GFLOPs (TRUE 2xMACs convention, matching MobileViT-XXS 224 = 0.51 GFLOPs!)
    "D0_base_s32_124": LSGLAConfig(
        name="D0_base_s32_124", mode="none", stem_stride=2, stage3_stride=2, stage4_stride=2,
    ),
    "D1_lsgla_replace_s32": LSGLAConfig(
        name="D1_lsgla_replace_s32", mode="replace", stem_stride=2, stage3_stride=2, stage4_stride=2,
        large_k=11, use_gla=True, use_focus=True, use_detail=True,
    ),
    "D2_lsgla_hybrid_s32": LSGLAConfig(
        name="D2_lsgla_hybrid_s32", mode="hybrid", stem_stride=2, stage3_stride=2, stage4_stride=2,
        large_k=11, use_gla=True, use_focus=True, use_detail=True, dense_patch_s34=True,
    ),
    "D3_lsgla_replace_s34_16x16": LSGLAConfig(
        name="D3_lsgla_replace_s34_16x16", mode="replace", stem_stride=2, stage3_stride=1, stage4_stride=1,
        large_k=11, use_gla=True, use_focus=True, use_detail=True, hf_stem=True,
    ),
    "D4_lsgla_hybrid_s34_16x16": LSGLAConfig(
        name="D4_lsgla_hybrid_s34_16x16", mode="hybrid", stem_stride=2, stage3_stride=1, stage4_stride=1,
        large_k=11, use_gla=True, use_focus=True, use_detail=True, dense_patch_s34=False, hf_stem=True,
    ),
    "D5_lsgla_hybrid_s34_k7": LSGLAConfig(
        name="D5_lsgla_hybrid_s34_k7", mode="hybrid", stem_stride=2, stage3_stride=1, stage4_stride=1,
        large_k=7, use_gla=True, use_focus=True, use_detail=True, dense_patch_s34=False, hf_stem=True,
    ),
    "D6_lsgla_plugin_s34_16x16": LSGLAConfig(
        name="D6_lsgla_plugin_s34_16x16", mode="plugin_stage", stem_stride=2, stage3_stride=1, stage4_stride=1,
        large_k=11, use_gla=True, use_focus=True, use_detail=True, hf_stem=True,
    ),
    "D7_base_s34_16x16_no_lsgla": LSGLAConfig(
        name="D7_base_s34_16x16_no_lsgla", mode="none", stem_stride=2, stage3_stride=1, stage4_stride=1,
        hf_stem=True,
    ),
}
