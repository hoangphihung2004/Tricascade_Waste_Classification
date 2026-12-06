"""
LS-SANA Block: Cohesive synthesis of
  1. THU-MIG/lsnet (CVPR 2025) 'See Large, Focus Small' (upgraded to Multi-Scale 3x3 LKP, 0 MaxPool)
  2. NVlabs/Sana (ICLR 2025) LiteMLA ReLU Linear Attention + GLUMBConv (0 MaxPool)
  3. SANA-Video 2.5 (arXiv:2611.37711v1, NVIDIA) Gated Linear-Softmax Hybrid + Depth AttnRes

All newly initialized Conv2d weights use nn.init.xavier_uniform_.
"""

from typing import Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lsconv import _conv2d_bn


class RMSNorm2d(nn.Module):
    """Channel-wise RMSNorm for 2D feature maps (B, C, H, W), used in AttnRes keys."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., C, H, W)
        var = x.pow(2).mean(dim=-3, keepdim=True)
        return x * torch.rsqrt(var + self.eps)


class DepthAttnRes2d(nn.Module):
    """
    Exact Block/Depth Attention Residuals (AttnRes) from SANA-Video 2.5 (arXiv:2611.37711v1) / Kimi:
      alpha_{i -> l} = softmax_i( w_l^T RMSNorm(v_i) )
      h_l = sum_i alpha_{i -> l} * v_i

    Uses a single learned routing query w_l in R^C (+C params, ~0 GFLOPs).
    Initialized at w_l = 0 so at epoch 0 (when all zero-init residual states equal X),
    h_l == X identically, preserving 100% pretrained MobileViT representations.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.zeros(int(channels)))
        self.norm = RMSNorm2d()

    def forward(self, states: List[torch.Tensor]) -> torch.Tensor:
        if len(states) == 1:
            return states[0]
        # V: (N_states, B, C, H, W)
        v = torch.stack(states, dim=0)
        k = self.norm(v)
        logits = torch.einsum("c,nbchw->nbhw", self.query, k)
        attn = F.softmax(logits, dim=0).unsqueeze(2)  # (N_states, B, 1, H, W)
        return (attn * v).sum(dim=0)


class MSLSConvUpdate(nn.Module):
    """
    Multi-Scale 'See Large, Focus Small' update branch (zero MaxPool, exact THU-MIG/lsnet GroupNorm SKA):
      - LKP (See Large, 100% 3x3 kernels):
          u  = SiLU(BN(Conv1x1(C -> C/2)(x)))
          u1 = BN(DW3x3, d=1)(u)
          u2 = BN(DW3x3, d=2)(SiLU(u1))
          u_see = SiLU(BN(Conv1x1(u1 + u2)))
          W  = GroupNorm(Conv1x1(u_see))          # signed 3x3 weights (positive & negative!)
      - SKA (Focus Small):
          delta = BN_gamma(SKA_3x3(x, W))
    """

    def __init__(
        self,
        channels: int,
        group_chs: int = 8,
        init_gamma: float = 0.0,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.group_chs = int(group_chs)
        assert self.channels % self.group_chs == 0, f"channels={channels} must be divisible by {group_chs}"
        self.num_groups = self.channels // self.group_chs
        mid = max(16, self.channels // 2)

        self.cv1 = _conv2d_bn(self.channels, mid, kernel_size=1)
        self.act = nn.SiLU(inplace=True)
        self.dw_d1 = _conv2d_bn(mid, mid, kernel_size=3, padding=1, dilation=1, groups=mid)
        self.dw_d2 = _conv2d_bn(mid, mid, kernel_size=3, padding=2, dilation=2, groups=mid)
        self.cv3 = _conv2d_bn(mid, mid, kernel_size=1)

        out_w_chs = 9 * self.num_groups
        self.cv4 = nn.Conv2d(mid, out_w_chs, kernel_size=1, bias=True)
        nn.init.xavier_uniform_(self.cv4.weight)
        nn.init.zeros_(self.cv4.bias)
        self.norm = nn.GroupNorm(num_groups=self.num_groups, num_channels=out_w_chs)

        self.bn = nn.BatchNorm2d(self.channels)
        with torch.no_grad():
            self.bn.weight.fill_(float(init_gamma))
            self.bn.bias.zero_()

    @torch.no_grad()
    def gamma_mean(self) -> float:
        return round(float(self.bn.weight.abs().mean().item()), 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        u = self.act(self.cv1(x))
        u1 = self.dw_d1(u)
        u2 = self.dw_d2(self.act(u1))
        u_see = self.act(self.cv3(u1 + u2))

        weights = self.norm(self.cv4(u_see)).view(b, self.num_groups, 1, 9, h * w)
        x_unf = F.unfold(x, kernel_size=3, padding=1).view(b, self.num_groups, self.group_chs, 9, h * w)
        z = (x_unf * weights).sum(dim=3).reshape(b, c, h, w)
        return self.bn(z)


class SANAGatedLinearAttentionUpdate(nn.Module):
    """
    SANA-style Unfold-Free Gated Linear Attention (combining NVlabs/Sana LiteMLA + SANA-Video 2.5 Output Gate):
      1. Q, K, V = Split(Conv1x1(x)) + lightweight DW3x3 local aggregation on QKV (LiteMLA style, 0 MaxPool)
      2. ReLU kernel mapping: phi(q) = ReLU(q) + eps, phi(k) = ReLU(k) + eps
      3. Full-grid O(N * d_h^2) associative linear attention (UNFOLD-FREE across all H*W tokens):
           Z_lin = phi(Q) (phi(K)^T V) / (phi(Q) (phi(K)^T 1) + eps)
      4. SANA-Video 2.5 Output Gate:
           delta = BN_gamma(Conv1x1(sigmoid(Conv_g(x)) * Z_lin))
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        init_gamma: float = 0.0,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.num_heads = int(num_heads)
        assert self.channels % self.num_heads == 0, f"channels={channels} must be divisible by heads={num_heads}"
        self.head_dim = self.channels // self.num_heads
        self.eps = float(eps)

        self.qkv = nn.Conv2d(self.channels, self.channels * 3, kernel_size=1, bias=False)
        nn.init.xavier_uniform_(self.qkv.weight)

        # Lightweight local 3x3 depthwise aggregation on QKV (LiteMLA local inductive bias, 0 MaxPool)
        self.qkv_dw = nn.Conv2d(
            self.channels * 3,
            self.channels * 3,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=self.channels * 3,
            bias=False,
        )
        nn.init.xavier_uniform_(self.qkv_dw.weight)

        self.gate_proj = nn.Conv2d(self.channels, self.channels, kernel_size=1, bias=True)
        nn.init.xavier_uniform_(self.gate_proj.weight)
        nn.init.zeros_(self.gate_proj.bias)

        self.out_proj = nn.Conv2d(self.channels, self.channels, kernel_size=1, bias=False)
        nn.init.xavier_uniform_(self.out_proj.weight)

        self.bn = nn.BatchNorm2d(self.channels)
        with torch.no_grad():
            self.bn.weight.fill_(float(init_gamma))
            self.bn.bias.zero_()

    @torch.no_grad()
    def gamma_mean(self) -> float:
        return round(float(self.bn.weight.abs().mean().item()), 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w

        qkv = self.qkv(x)
        qkv = qkv + self.qkv_dw(qkv)
        q, k, v = torch.chunk(qkv, 3, dim=1)

        # Reshape to (B, heads, head_dim, N)
        q = F.relu(q.reshape(b, self.num_heads, self.head_dim, n)) + self.eps
        k = F.relu(k.reshape(b, self.num_heads, self.head_dim, n)) + self.eps
        v = v.reshape(b, self.num_heads, self.head_dim, n)

        # O(N * d_h^2) linear attention computed in FP32 for exact numerical stability
        orig_dtype = q.dtype
        q_f, k_f, v_f = q.float(), k.float(), v.float()
        kv = torch.einsum("bhdn,bhen->bhde", k_f, v_f)
        num = torch.einsum("bhdn,bhde->bhen", q_f, kv)
        k_sum = k_f.sum(dim=-1, keepdim=True)  # (B, H, d_h, 1)
        den = (q_f * k_sum).sum(dim=2, keepdim=True).clamp_min(self.eps)  # (B, H, 1, N)
        z_lin = (num / den).to(orig_dtype).reshape(b, c, h, w)

        gate = torch.sigmoid(self.gate_proj(x))
        return self.bn(self.out_proj(gate * z_lin))


class GLUMBConvUpdate(nn.Module):
    """
    Exact GLUMBConv from NVlabs/Sana (zero MaxPool, Xavier uniform init):
      x = SiLU(conv_inverted(x))        # C -> 2 * hidden
      x = conv_depth(x)                 # DW 3x3 (2 * hidden)
      x, gate = chunk(x, 2, dim=1)
      x = x * SiLU(gate)                # Depthwise Gated Linear Unit
      delta = BN_gamma(conv_point(x))   # hidden -> C
    """

    def __init__(
        self,
        channels: int,
        expand_ratio: float = 1.5,
        init_gamma: float = 0.0,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        hidden = max(16, int(round(self.channels * float(expand_ratio))))

        self.conv_inverted = nn.Conv2d(self.channels, hidden * 2, kernel_size=1, bias=False)
        nn.init.xavier_uniform_(self.conv_inverted.weight)

        self.conv_depth = nn.Conv2d(
            hidden * 2,
            hidden * 2,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=hidden * 2,
            bias=False,
        )
        nn.init.xavier_uniform_(self.conv_depth.weight)

        self.conv_point = nn.Conv2d(hidden, self.channels, kernel_size=1, bias=False)
        nn.init.xavier_uniform_(self.conv_point.weight)

        self.act = nn.SiLU(inplace=False)
        self.bn = nn.BatchNorm2d(self.channels)
        with torch.no_grad():
            self.bn.weight.fill_(float(init_gamma))
            self.bn.bias.zero_()

    @torch.no_grad()
    def gamma_mean(self) -> float:
        return round(float(self.bn.weight.abs().mean().item()), 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.conv_inverted(x))
        h = self.conv_depth(h)
        feat, gate = torch.chunk(h, 2, dim=1)
        h = feat * self.act(gate)
        return self.bn(self.conv_point(h))


class LSSANABlock(nn.Module):
    """
    Unified sequential LS-SANA Block attached after MobileViTBlock (Softmax Anchor) in stages[2, 3, 4]:
      1. [Optional M2] See Large, Focus Small (MS-LSConv, 0 MaxPool) -> AttnRes / Residual
      2. [Optional M3] SANA Gated Linear Attention (Unfold-Free, 0 MaxPool) -> AttnRes / Residual
      3. [Optional]    NVlabs/Sana GLUMBConv (Gated Local-Channel Mix, 0 MaxPool) -> AttnRes / Residual
    """

    def __init__(
        self,
        channels: int,
        use_ls: bool = True,
        use_gla: bool = True,
        use_glumb: bool = True,
        use_attnres: bool = True,
        expand_ratio: float = 1.5,
        init_gamma: float = 0.0,
    ) -> None:
        super().__init__()
        self.use_ls = bool(use_ls)
        self.use_gla = bool(use_gla)
        self.use_glumb = bool(use_glumb)
        self.use_attnres = bool(use_attnres)

        self.ls_branch = MSLSConvUpdate(channels, group_chs=8, init_gamma=init_gamma) if self.use_ls else None
        self.gla_branch = (
            SANAGatedLinearAttentionUpdate(channels, num_heads=4, init_gamma=init_gamma) if self.use_gla else None
        )
        self.glumb_branch = (
            GLUMBConvUpdate(channels, expand_ratio=expand_ratio, init_gamma=init_gamma) if self.use_glumb else None
        )

        self.ar_ls = DepthAttnRes2d(channels) if (self.use_attnres and self.use_ls) else None
        self.ar_gla = DepthAttnRes2d(channels) if (self.use_attnres and self.use_gla) else None
        self.ar_glumb = DepthAttnRes2d(channels) if (self.use_attnres and self.use_glumb) else None

    @torch.no_grad()
    def get_stats(self) -> Dict[str, float]:
        stats: Dict[str, float] = {}
        if self.ls_branch is not None:
            stats["ls_g"] = self.ls_branch.gamma_mean()
        if self.gla_branch is not None:
            stats["gla_g"] = self.gla_branch.gamma_mean()
        if self.glumb_branch is not None:
            stats["glu_g"] = self.glumb_branch.gamma_mean()
        return stats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        states: List[torch.Tensor] = [x]
        h = x

        if self.ls_branch is not None:
            h_next = h + self.ls_branch(h)
            states.append(h_next)
            h = self.ar_ls(states) if self.ar_ls is not None else h_next

        if self.gla_branch is not None:
            h_next = h + self.gla_branch(h)
            states.append(h_next)
            h = self.ar_gla(states) if self.ar_gla is not None else h_next

        if self.glumb_branch is not None:
            h_next = h + self.glumb_branch(h)
            states.append(h_next)
            h = self.ar_glumb(states) if self.ar_glumb is not None else h_next

        return h


class UnifiedSLHLABlock(nn.Module):
    """
    User's Unified 'See Large -> Hybrid Linear Attention (Global + Local Focus)' Block (0 MaxPool, no GLUMBConv):
      1. Shared See Large (MS-LKP, 100% 3x3 kernels):
           u  = SiLU(BN(Conv1x1(C -> C/2)(x)))
           u1 = BN(DW3x3, d=1)(u)
           u2 = BN(DW3x3, d=2)(SiLU(u1))
           u_see = SiLU(BN(Conv1x1(u1 + u2)))
           U_large = Conv1x1(C/2 -> C)(u_see)
      2. Hybrid Linear Attention (Global + Local Focus in ONE unified step):
           - Local Focus (SKA 3x3):  W = GroupNorm(Conv1x1(u_see)) -> Z_local = SKA_3x3(x, W)
           - Global Linear Attn:     Q = ReLU(W_Q(x))+eps, K = ReLU(W_K(U_large))+eps, V = W_V(U_large)
                                     Z_global = LinAttn(Q, K, V)   [O(N*d_h^2), unfold-free]
           - Gated Hybrid Fuse:      delta = BN_gamma(W_O(sigmoid(W_g(x)) * (Z_local + Z_global)))
      3. Depth AttnRes over [x, x + delta] (0.0000 GFLOPs)
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        group_chs: int = 8,
        use_attnres: bool = True,
        init_gamma: float = 0.0,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.num_heads = int(num_heads)
        self.head_dim = self.channels // self.num_heads
        self.group_chs = int(group_chs)
        self.num_groups = self.channels // self.group_chs
        self.eps = float(eps)
        mid = max(16, self.channels // 2)

        # Shared See Large (MS-LKP, 0 MaxPool)
        self.cv1 = _conv2d_bn(self.channels, mid, kernel_size=1)
        self.act = nn.SiLU(inplace=True)
        self.dw_d1 = _conv2d_bn(mid, mid, kernel_size=3, padding=1, dilation=1, groups=mid)
        self.dw_d2 = _conv2d_bn(mid, mid, kernel_size=3, padding=2, dilation=2, groups=mid)
        self.cv3 = _conv2d_bn(mid, mid, kernel_size=1)

        # Local Focus head (signed GroupNorm 3x3 SKA)
        out_w_chs = 9 * self.num_groups
        self.cv4 = nn.Conv2d(mid, out_w_chs, kernel_size=1, bias=True)
        nn.init.xavier_uniform_(self.cv4.weight)
        nn.init.zeros_(self.cv4.bias)
        self.w_norm = nn.GroupNorm(num_groups=self.num_groups, num_channels=out_w_chs)

        # Global Linear Attention projections (Q from sharp X; K, V from See-Large u_see!)
        self.q_proj = nn.Conv2d(self.channels, self.channels, kernel_size=1, bias=False)
        self.kv_proj = nn.Conv2d(mid, self.channels * 2, kernel_size=1, bias=False)
        self.gate_proj = nn.Conv2d(self.channels, self.channels, kernel_size=1, bias=True)
        self.out_proj = nn.Conv2d(self.channels, self.channels, kernel_size=1, bias=False)
        for conv in (self.q_proj, self.kv_proj, self.gate_proj, self.out_proj):
            nn.init.xavier_uniform_(conv.weight)
        nn.init.zeros_(self.gate_proj.bias)

        self.bn = nn.BatchNorm2d(self.channels)
        with torch.no_grad():
            self.bn.weight.fill_(float(init_gamma))
            self.bn.bias.zero_()

        self.attnres = DepthAttnRes2d(self.channels) if use_attnres else None

    @torch.no_grad()
    def get_stats(self) -> Dict[str, float]:
        return {"slhla_g": round(float(self.bn.weight.abs().mean().item()), 4)}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w

        # 1. Shared See Large
        u = self.act(self.cv1(x))
        u1 = self.dw_d1(u)
        u2 = self.dw_d2(self.act(u1))
        u_see = self.act(self.cv3(u1 + u2))

        # 2a. Local Focus (signed 3x3 SKA)
        weights = self.w_norm(self.cv4(u_see)).view(b, self.num_groups, 1, 9, n)
        x_unf = F.unfold(x, kernel_size=3, padding=1).view(b, self.num_groups, self.group_chs, 9, n)
        z_local = (x_unf * weights).sum(dim=3).reshape(b, c, h, w)

        # 2b. Global Linear Attention (Q from X; K, V from See-Large u_see)
        q = F.relu(self.q_proj(x).reshape(b, self.num_heads, self.head_dim, n)) + self.eps
        k_raw, v_raw = torch.chunk(self.kv_proj(u_see), 2, dim=1)
        k = F.relu(k_raw.reshape(b, self.num_heads, self.head_dim, n)) + self.eps
        v = v_raw.reshape(b, self.num_heads, self.head_dim, n)

        orig_dtype = q.dtype
        q_f, k_f, v_f = q.float(), k.float(), v.float()
        kv = torch.einsum("bhdn,bhen->bhde", k_f, v_f)
        num = torch.einsum("bhdn,bhde->bhen", q_f, kv)
        den = (q_f * k_f.sum(dim=-1, keepdim=True)).sum(dim=2, keepdim=True).clamp_min(self.eps)
        z_global = (num / den).to(orig_dtype).reshape(b, c, h, w)

        gate = torch.sigmoid(self.gate_proj(x))
        delta = self.bn(self.out_proj(gate * (z_local + z_global)))
        h_next = x + delta
        if self.attnres is not None:
            return self.attnres([x, h_next])
        return h_next


def attach_lssana_to_mobilevit(
    model: nn.Module,
    use_ls: bool = True,
    use_gla: bool = True,
    use_glumb: bool = True,
    use_attnres: bool = True,
    expand_ratio: float = 1.5,
    init_gamma: float = 0.0,
    stages: Sequence[int] = (2, 3, 4),
    gla_stages: Sequence[int] = (2, 3, 4),
    unified_slhla: bool = False,
    stage4_stride1: bool = False,
) -> Dict[str, nn.Module]:
    if stage4_stride1:
        for mod in model.stages[4][0].modules():
            if isinstance(mod, nn.Conv2d) and mod.stride == (2, 2):
                mod.stride = (1, 1)

    installed: Dict[str, nn.Module] = {}
    gla_set = set(gla_stages)
    for st_idx in stages:
        mvit_block = model.stages[st_idx][1]
        in_chs = int(mvit_block.conv_kxk.conv.out_channels)
        if unified_slhla:
            blk: nn.Module = UnifiedSLHLABlock(
                channels=in_chs,
                num_heads=4,
                group_chs=8,
                use_attnres=use_attnres,
                init_gamma=init_gamma,
            )
        else:
            blk = LSSANABlock(
                channels=in_chs,
                use_ls=use_ls,
                use_gla=(use_gla and (st_idx in gla_set)),
                use_glumb=use_glumb,
                use_attnres=use_attnres,
                expand_ratio=expand_ratio,
                init_gamma=init_gamma,
            )
        model.stages[st_idx] = nn.Sequential(model.stages[st_idx], blk)
        installed[f"s{st_idx}"] = blk
    return installed
