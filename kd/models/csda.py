from dataclasses import dataclass
from typing import Dict, Optional

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.cosine_head import replace_classifier_with_cosine_head
from models.freqproto_mobilevit import HFResidualStem


class _RMSNorm(nn.Module):
    """Lightweight RMSNorm (no mean shift) used exclusively to stabilize the new Surround branch."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class _LargeKernelSurround2D(nn.Module):
    """
    Factorized Large-Kernel Surround Estimator (1xK + Kx1) for 2D Key/Value feature maps.
    When large_k == 1, acts as identity (same-scale ablation vs DiffTransformer).
    """

    def __init__(self, dim: int, large_k: int = 11) -> None:
        super().__init__()
        self.large_k = int(large_k)
        if self.large_k > 1:
            pad = self.large_k // 2
            self.dw = nn.Sequential(
                nn.Conv2d(dim, dim, kernel_size=(1, self.large_k), padding=(0, pad), groups=dim, bias=False),
                nn.Conv2d(dim, dim, kernel_size=(self.large_k, 1), padding=(pad, 0), groups=dim, bias=False),
                nn.BatchNorm2d(dim),
            )
        else:
            self.dw = nn.Identity()

    def forward(self, x_2d: torch.Tensor) -> torch.Tensor:
        return self.dw(x_2d)


class WeightInheritingCSDALayer(nn.Module):
    """
    Center-Surround Cross-Scale Differential Attention (CSDA) Layer.

    Inherits 100% of pretrained Transformer Block weights (norm1, attn.qkv, attn.proj, norm2, mlp)
    and eliminates MobileViT's 2x2 sub-lattice unfold:
      1. Center Branch (fine pixel scale):
           - Stage 3/4 (compact 64-256 tokens): Full-Token Softmax Attention on all H*W tokens.
           - Stage 2 (961 tokens): Focused Power Linear Attention (phi_p(x) = ReLU(x)^p) + Local 3x3 on V.
      2. Surround Branch (broad KxK context, O(N) Linear Attention):
           - K_sur = L_K(K), V_sur = L_K(V) via factorized 1xK + Kx1 depthwise conv.
           - O_sur = LinearAttn(Q, K_sur, V_sur) estimates smooth background / surrounding mode.
      3. Cross-Scale Differential Cancellation (ZERO GroupNorm distortion on pretrained O_center!):
           O_diff^(m) = O_center^(m) - lambda_m * RMSNorm(O_sur^(m)),
           where lambda_m = 0.5 * tanh(theta_m), initialized at theta_m = 0 => lambda_m = 0.
         At epoch 0: O_diff == O_center identically (100% pretrained distribution into attn.proj!).
    """

    def __init__(
        self,
        orig_block: nn.Module,
        center_mode: str = "softmax",   # "softmax" (s3, s4) | "focused_linear" (s2)
        large_k: int = 11,
        use_surround_sub: bool = True,
    ) -> None:
        super().__init__()
        # 100% inherited pretrained layers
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
        self.center_mode = str(center_mode)
        self.use_surround_sub = bool(use_surround_sub)

        # Focused power exponent + local 3x3 detail support when center_mode == "focused_linear" (Stage 2)
        if self.center_mode == "focused_linear":
            self.focus_p = nn.Parameter(torch.full((1, self.num_heads, 1, 1), 2.0))
            self.local_v = nn.Sequential(
                nn.Conv2d(self.attn_dim, self.attn_dim, kernel_size=3, padding=1, groups=self.attn_dim, bias=False),
                nn.BatchNorm2d(self.attn_dim),
            )
            self.local_gamma = nn.Parameter(torch.zeros(1, self.attn_dim, 1, 1))
        else:
            self.focus_p = None
            self.local_v = None
            self.local_gamma = None

        # Surround Large-Kernel Linear Context Branch (O(N))
        if self.use_surround_sub:
            self.lk_k = _LargeKernelSurround2D(self.attn_dim, large_k=large_k)
            self.lk_v = _LargeKernelSurround2D(self.attn_dim, large_k=large_k)
            self.sur_norm = _RMSNorm(self.head_dim)
            # Per-head differential subtraction weight: lambda_m = 0.5 * tanh(theta_m), init = 0.0
            self.diff_theta = nn.Parameter(torch.zeros(1, self.num_heads, 1, 1))
        else:
            self.lk_k = self.lk_v = self.sur_norm = self.diff_theta = None

    @staticmethod
    def _linear_attn(qh: torch.Tensor, kh: torch.Tensor, vh: torch.Tensor, power: Optional[torch.Tensor] = None) -> torch.Tensor:
        """O(N * dh^2) linear attention on (B, h, N, dh)."""
        q_pos = F.relu(qh) + 1e-4
        k_pos = F.relu(kh) + 1e-4
        if power is not None:
            p = power.clamp(1.0, 3.0)
            q_norm = q_pos.norm(dim=-1, keepdim=True).clamp_min(1e-4)
            k_norm = k_pos.norm(dim=-1, keepdim=True).clamp_min(1e-4)
            q_pos = (q_pos / q_norm).pow(p) * q_norm
            k_pos = (k_pos / k_norm).pow(p) * k_norm
        kv_ctx = torch.matmul(k_pos.transpose(-2, -1), vh)              # (B, h, dh, dh)
        k_sum = k_pos.sum(dim=-2, keepdim=True).transpose(-2, -1)       # (B, h, dh, 1)
        num = torch.matmul(q_pos, kv_ctx)                               # (B, h, N, dh)
        den = torch.matmul(q_pos, k_sum).clamp_min(1e-4)                # (B, h, N, 1)
        return num / den

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """x: (B, N, C) where N = H * W."""
        B, N, C = x.shape
        x_n = self.norm1(x)

        qkv = self.qkv(x_n).reshape(B, N, 3, self.attn_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]  # (B, N, C)

        qh = q.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # (B, h, N, dh)
        kh = k.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        vh = v.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        # 1. Center Branch (fine scale — 100% pretrained Softmax distribution!)
        if self.center_mode == "reflect_softmax":
            # Reflect-padded 2x2 sub-lattice Softmax for high-res Stage 2 (31x31=961 tokens):
            # preserves 100% pretrained Stage-2 Softmax distribution (zero ReLU-Linear shock!)
            # and zero bilinear blur, while Surround branch mixes the FULL 31x31 grid unfold-free!
            q2 = q.transpose(1, 2).reshape(B, C, H, W)
            k2 = k.transpose(1, 2).reshape(B, C, H, W)
            v2 = v.transpose(1, 2).reshape(B, C, H, W)
            pad_h, pad_w = H % 2, W % 2
            if pad_h or pad_w:
                q2 = F.pad(q2, (0, pad_w, 0, pad_h), mode="reflect")
                k2 = F.pad(k2, (0, pad_w, 0, pad_h), mode="reflect")
                v2 = F.pad(v2, (0, pad_w, 0, pad_h), mode="reflect")
            Hp, Wp = q2.shape[-2], q2.shape[-1]
            nh, nw = Hp // 2, Wp // 2
            Np = nh * nw

            def _to_sub(t2):
                # (B, C, Hp, Wp) -> (B*4, h, Np, dh)
                t = t2.reshape(B * C * nh, 2, nw, 2).transpose(1, 2)
                t = t.reshape(B, C, Np, 4).transpose(1, 3).reshape(B * 4, Np, C)
                return t.reshape(B * 4, Np, self.num_heads, self.head_dim).transpose(1, 2)

            oc = F.scaled_dot_product_attention(
                _to_sub(q2), _to_sub(k2), _to_sub(v2),
                dropout_p=self.attn_drop_p if self.training else 0.0,
            )
            oc = oc.transpose(1, 2).reshape(B, 4, Np, C).transpose(1, 3)
            oc = oc.reshape(B * C * nh, nw, 2, 2).transpose(1, 2).reshape(B, C, Hp, Wp)
            if pad_h or pad_w:
                oc = oc[:, :, :H, :W].contiguous()
            o_center = oc.flatten(2).transpose(1, 2).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        elif self.center_mode == "focused_linear":
            o_center = self._linear_attn(qh, kh, vh, power=self.focus_p)
            if self.local_v is not None and self.local_gamma is not None:
                v_2d = v.transpose(1, 2).reshape(B, C, H, W)
                loc = (self.local_gamma * self.local_v(v_2d)).flatten(2).transpose(1, 2)
                loc = loc.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
                o_center = o_center + loc
        else:
            o_center = F.scaled_dot_product_attention(
                qh, kh, vh,
                dropout_p=self.attn_drop_p if self.training else 0.0,
            )

        # 2. Surround Branch (Large-Kernel KxK Linear Context) & Cross-Scale Subtraction
        if self.use_surround_sub and self.lk_k is not None and self.lk_v is not None and self.sur_norm is not None:
            k_2d = k.transpose(1, 2).reshape(B, C, H, W)
            v_2d = v.transpose(1, 2).reshape(B, C, H, W)
            k_sur = self.lk_k(k_2d).flatten(2).transpose(1, 2).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
            v_sur = self.lk_v(v_2d).flatten(2).transpose(1, 2).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

            o_sur = self._linear_attn(qh, k_sur, v_sur, power=None)
            o_sur_normed = self.sur_norm(o_sur)
            lam = 0.5 * torch.tanh(self.diff_theta)  # bounded in [-0.5, 0.5], 0.0 at init
            o_diff = o_center - lam * o_sur_normed
        else:
            o_diff = o_center

        attn_out = o_diff.transpose(1, 2).reshape(B, N, C)
        attn_out = self.proj_drop(self.proj(attn_out))
        x = x + self.drop_path1(self.ls1(attn_out))
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x


class CSDAMobileVitBlock(nn.Module):
    """Unfold-free, weight-inheriting stack of L CSDA layers replacing MobileViTBlock's unfold->MHSA->fold."""

    def __init__(
        self,
        orig_block: nn.Module,
        center_mode: str = "softmax",
        large_k: int = 11,
        use_surround_sub: bool = True,
    ) -> None:
        super().__init__()
        self.conv_kxk = orig_block.conv_kxk
        self.conv_1x1 = orig_block.conv_1x1
        self.norm = orig_block.norm
        self.conv_proj = orig_block.conv_proj
        self.conv_fusion = orig_block.conv_fusion

        self.layers = nn.ModuleList([
            WeightInheritingCSDALayer(
                tb,
                center_mode=center_mode,
                large_k=large_k,
                use_surround_sub=use_surround_sub,
            )
            for tb in orig_block.transformer
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        y = self.conv_kxk(x)
        y = self.conv_1x1(y)
        B, C, H, W = y.shape

        tokens = y.flatten(2).transpose(1, 2).contiguous()  # (B, H*W, C), zero unfold!
        for layer in self.layers:
            tokens = layer(tokens, H, W)
        tokens = self.norm(tokens)

        y_out = tokens.transpose(1, 2).reshape(B, C, H, W).contiguous()
        y_out = self.conv_proj(y_out)
        if self.conv_fusion is not None:
            return self.conv_fusion(torch.cat((shortcut, y_out), dim=1))
        return y_out


@dataclass
class CSDAConfig:
    name: str
    stem_stride: int = 1
    stage4_stride: int = 2        # 2 -> s16 (s4=8x8); 1 -> s8 (s4=16x16)
    hf_stem: bool = True
    large_k: int = 11             # 11 (Cross-Scale), 7 (Ablation), 1 (Same-Scale Ablation)
    use_surround_sub: bool = True # False -> lambda=0 fixed ablation
    num_classes: int = 36
    cosine_scale: float = 16.0


def build_csda_mobilevit(cfg: CSDAConfig, pretrained: bool = True) -> nn.Module:
    model = timm.create_model("mobilevit_xxs", pretrained=pretrained, num_classes=cfg.num_classes)

    if cfg.stem_stride == 1:
        model.stem.conv.stride = (1, 1)

    if cfg.hf_stem:
        model.stem = HFResidualStem(model.stem, out_chs=int(model.stem.conv.out_channels))

    if cfg.stage4_stride == 1:
        for mod in model.stages[4][0].modules():
            if isinstance(mod, nn.Conv2d) and mod.stride == (2, 2):
                mod.stride = (1, 1)

    # Stage 2 (31x31 = 961 tokens): reflect_softmax center (100% pretrained Softmax!) - full-grid LK11 linear surround
    # Stage 3 (16x16 = 256 tokens) & Stage 4 (8x8 / 16x16): full-token softmax center - full-grid LK11 linear surround
    stage_center_modes = {2: "reflect_softmax", 3: "softmax", 4: "softmax"}
    for st_idx, cmode in stage_center_modes.items():
        model.stages[st_idx][1] = CSDAMobileVitBlock(
            model.stages[st_idx][1],
            center_mode=cmode,
            large_k=cfg.large_k,
            use_surround_sub=cfg.use_surround_sub,
        )

    replaced, desc = replace_classifier_with_cosine_head(
        model, num_classes=cfg.num_classes, scale=cfg.cosine_scale
    )
    if not replaced:
        raise RuntimeError(f"Failed to install Cosine head: {desc}")
    return model


CSDA_PRESETS: Dict[str, CSDAConfig] = {
    "F0_csda_s16_k11": CSDAConfig(name="F0_csda_s16_k11", stem_stride=1, stage4_stride=2, large_k=11),
    "F1_csda_s8_k11": CSDAConfig(name="F1_csda_s8_k11", stem_stride=1, stage4_stride=1, large_k=11),
    "F2_csda_s8_k7": CSDAConfig(name="F2_csda_s8_k7", stem_stride=1, stage4_stride=1, large_k=7),
    "F3_csda_s8_same_scale_k1": CSDAConfig(name="F3_csda_s8_same_scale_k1", stem_stride=1, stage4_stride=1, large_k=1),
    "F4_csda_s8_no_sub": CSDAConfig(name="F4_csda_s8_no_sub", stem_stride=1, stage4_stride=1, large_k=11, use_surround_sub=False),
    "F5_csda_s8_k11_bs64": CSDAConfig(name="F5_csda_s8_k11_bs64", stem_stride=1, stage4_stride=1, large_k=11),
}
