"""
Journal Proposal: End-of-Stage Multi-Scale Guided Top-K Token Selection & Post-GAP Fusion
for MobileViT-XXS (124x124, 36-class TriCascade Waste Classification).

Core architectural constraint:
  - Strictly extracts tokens ONLY from the END of the last 3 stages (Stage 2: 48ch,
    Stage 3: 64ch, Stage 4: 80ch) — zero modification inside MobileViTBlock or unfold.
  - Preserves 100% of ImageNet-pretrained backbone weights.
  - Fuses selected multi-stage tokens after Global Average Pooling (z_gap: 320-dim)
    right before the Classifier / Cosine Head (NormedLinear).
  - All new projection/scoring layers use Xavier uniform initialization; residual gates
    are zero-initialized (gamma = 0.0) for monotonic stability on LDAM + Cosine Head.

Six registered experimental configurations (all on MobileViT-XXS stem stride=1):
  J0_Stride1_Base               : Baseline anchor (stem stride=1, standard GAP 320 -> 36).
  J1_HybridTopK_Sum             : Hybrid Top-Down + Bottom-Up Top-K -> Soft-Gated Pool -> Zero-Init Residual SUM into 320.
  J2_HybridTopK_Concat          : Hybrid Top-Down + Bottom-Up Top-K -> Soft-Gated Pool -> Per-Branch LN CONCAT (512 -> 36).
  J3_TopK_CrossAttn_Readout     : Keeps selected Top-K token sequences from Stages 2-4 -> 4-Head Cross-Attn (Q=z_gap) -> SUM into 320.
  J4_BgDebiased_TopK_Sum        : Foreground Top-K minus gated Background Non-TopK subtraction + Depth-AttnRes -> SUM into 320.
  J5_TopK_DynamicStageRouter_Sum: Top-K [Mean, Weighted-Std] -> 3 Stage-Specialized Experts + Sample-Adaptive Router -> SUM into 320.
"""

from typing import Dict, List, Optional, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .tricue_stem import Align96TriCueStem

STAGE_DIMS = (48, 64, 80)  # End of stages[2], stages[3], stages[4] in MobileViT-XXS
GAP_DIM = 320


def _xavier_linear(in_features: int, out_features: int, bias: bool = True) -> nn.Linear:
    layer = nn.Linear(in_features, out_features, bias=bias)
    nn.init.xavier_uniform_(layer.weight)
    if bias and layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def _xavier_conv2d(
    in_ch: int,
    out_ch: int,
    kernel_size: int = 1,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
    groups: int = 1,
    bias: bool = False,
) -> nn.Conv2d:
    conv = nn.Conv2d(
        in_ch, out_ch, kernel_size=kernel_size, stride=stride,
        padding=padding, dilation=dilation, groups=groups, bias=bias,
    )
    nn.init.xavier_uniform_(conv.weight)
    if bias and conv.bias is not None:
        nn.init.zeros_(conv.bias)
    return conv


class StageContextRefiner2D(nn.Module):
    """
    2D Multi-Scale DWConv (d=1 + d=2) + Squeeze-Excitation side-path refiner applied
    ONLY to the branched end-of-stage feature map before Top-K token selection.
    Zero modification to the pretrained backbone path.
    """

    def __init__(self, channels: int, se_ratio: int = 4) -> None:
        super().__init__()
        self.dw1 = _xavier_conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.dw2 = _xavier_conv2d(channels, channels, kernel_size=3, padding=2, dilation=2, groups=channels, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=False)
        self.pw = _xavier_conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        mid = max(16, channels // se_ratio)
        self.se = nn.Sequential(
            _xavier_linear(channels, mid),
            nn.SiLU(inplace=False),
            _xavier_linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.dw1(x) + self.dw2(x)))
        h = self.bn2(self.pw(h))
        w = self.se(h.mean(dim=(-2, -1))).unsqueeze(-1).unsqueeze(-1)
        return x + h * w


class TransformerEncoderBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention + GELU FFN for cross-scale Top-K token interaction."""

    def __init__(self, dim: int, num_heads: int = 6, mlp_ratio: float = 2.5, drop: float = 0.1) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = _xavier_linear(dim, dim * 3, bias=False)
        self.proj = _xavier_linear(dim, dim)
        self.drop = nn.Dropout(drop)

        hidden = int(dim * mlp_ratio)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            _xavier_linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            _xavier_linear(hidden, dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, n, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5), dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, n, d)
        x = x + self.drop(self.proj(out))
        x = x + self.mlp(self.norm2(x))
        return x


class MultiScaleTokenTransformerHead(nn.Module):
    """
    J6 (High-Capacity #1):
      1. Runs 2D Multi-Scale DW+SE Refiner on branched end-of-stage maps (Stages 2, 3, 4).
      2. Selects Top-K tokens per stage with Hybrid Guided Selector + 2D normalized (x,y) coord embeddings.
      3. Runs a 2-layer Cross-Scale Self-Attention Transformer (d=192, 6 heads) across all selected tokens.
      4. Query-guided 6-head Cross-Attention Readout (Q = z_gap 320) -> zero-init residual SUM into 320.
    """

    def __init__(
        self,
        stage_dims: Tuple[int, int, int] = STAGE_DIMS,
        gap_dim: int = GAP_DIM,
        keep_ratio: float = 0.15,
        local_peak_beta: float = 0.25,
        embed_dim: int = 192,
        num_heads: int = 6,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.out_dim = gap_dim
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = embed_dim // num_heads

        self.refiners = nn.ModuleList([StageContextRefiner2D(c_s) for c_s in stage_dims])
        self.selectors = nn.ModuleList(
            [
                HybridStageTopKSelector(
                    stage_dim=c_s, gap_dim=gap_dim,
                    keep_ratio=keep_ratio, local_peak_beta=local_peak_beta,
                )
                for c_s in stage_dims
            ]
        )
        self.tok_projs = nn.ModuleList(
            [nn.Sequential(_xavier_linear(c_s, embed_dim), nn.LayerNorm(embed_dim)) for c_s in stage_dims]
        )
        self.coord_mlp = nn.Sequential(
            _xavier_linear(2, embed_dim // 2),
            nn.SiLU(inplace=False),
            _xavier_linear(embed_dim // 2, embed_dim),
        )
        self.stage_embs = nn.Parameter(torch.zeros(len(stage_dims), 1, 1, embed_dim))
        nn.init.normal_(self.stage_embs, std=0.02)

        self.blocks = nn.ModuleList(
            [TransformerEncoderBlock(embed_dim, num_heads=num_heads, mlp_ratio=2.5, drop=0.1) for _ in range(num_layers)]
        )
        self.mem_norm = nn.LayerNorm(embed_dim)
        self.q_proj = nn.Sequential(nn.LayerNorm(gap_dim), _xavier_linear(gap_dim, embed_dim, bias=False))
        self.k_proj = _xavier_linear(embed_dim, embed_dim, bias=False)
        self.v_proj = _xavier_linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Sequential(_xavier_linear(embed_dim, gap_dim), nn.LayerNorm(gap_dim))
        self.gamma = nn.Parameter(torch.zeros(1))

    @staticmethod
    def _gather_coords(top_idx: torch.Tensor, h: int, w: int) -> torch.Tensor:
        ys = (top_idx // w).float() / max(1, h - 1) * 2.0 - 1.0
        xs = (top_idx % w).float() / max(1, w - 1) * 2.0 - 1.0
        return torch.stack([xs, ys], dim=-1)  # (B, K, 2)

    def forward(self, stage_feats: List[torch.Tensor], z_gap: torch.Tensor) -> torch.Tensor:
        tok_seqs = []
        for idx, (refiner, sel, proj, feat) in enumerate(zip(self.refiners, self.selectors, self.tok_projs, stage_feats)):
            refined = refiner(feat)
            _, _, h, w = refined.shape
            s = sel(refined, z_gap)
            coords = self._gather_coords(s["top_idx"], h, w)  # (B, K, 2)
            gate = torch.sigmoid(s["top_scores"]).unsqueeze(-1)  # (B, K, 1)
            t_s = proj(s["top_tokens"]) * gate + self.coord_mlp(coords) + self.stage_embs[idx]
            tok_seqs.append(t_s)

        mem = torch.cat(tok_seqs, dim=1)  # (B, K_all, embed_dim)
        for blk in self.blocks:
            mem = blk(mem)
        mem = self.mem_norm(mem)

        bsz, k_all, d = mem.shape
        q = self.q_proj(z_gap).view(bsz, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(mem).view(bsz, k_all, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(mem).view(bsz, k_all, self.num_heads, self.head_dim).transpose(1, 2)
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5), dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, d)
        return z_gap + self.gamma * self.out_proj(out)

    def get_stats(self) -> Dict[str, float]:
        return {"gamma": float(self.gamma.detach().item())}


class BiLevelFPNPartTopKHead(nn.Module):
    """
    J7 (High-Capacity #2):
      1. Side-path Top-Down FPN Cross-Stage Enrichment (Stage 4 -> Stage 3 -> Stage 2 at d_fpn=128),
         injecting high-level waste semantics into Stage 2/3 spatial maps WITHOUT modifying backbone.
      2. Multi-Query Part-Aware Top-K Selection (M=4 specialized Part Queries per stage from z_gap):
         selects Top-K tokens independently for each of 4 part queries across 3 stages -> 12 part descriptors.
      3. 1-Layer Part Self-Attention Transformer (d=128, 4 heads) + Attention Readout -> 256-dim part vector.
      4. Per-Branch LN + learned scale lambda -> CONCAT [LN(z_gap)(320), lambda*LN(z_parts)(256)] = 576-dim.
    """

    def __init__(
        self,
        stage_dims: Tuple[int, int, int] = STAGE_DIMS,
        gap_dim: int = GAP_DIM,
        fpn_dim: int = 128,
        num_parts: int = 4,
        keep_ratio: float = 0.15,
        local_peak_beta: float = 0.25,
        part_out_dim: int = 256,
    ) -> None:
        super().__init__()
        self.fpn_dim = int(fpn_dim)
        self.num_parts = int(num_parts)
        self.keep_ratio = float(keep_ratio)
        self.local_peak_beta = float(local_peak_beta)
        self.out_dim = gap_dim + int(part_out_dim)  # 320 + 256 = 576
        self.scale = float(fpn_dim) ** -0.5

        # Side-path Top-Down FPN (lateral 1x1 + smooth DW3x3+PW1x1)
        self.laterals = nn.ModuleList(
            [nn.Sequential(_xavier_conv2d(c_s, fpn_dim, kernel_size=1), nn.BatchNorm2d(fpn_dim), nn.SiLU(inplace=False)) for c_s in stage_dims]
        )
        self.fpn_smooth = nn.ModuleList(
            [
                nn.Sequential(
                    _xavier_conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, groups=fpn_dim),
                    nn.BatchNorm2d(fpn_dim),
                    nn.SiLU(inplace=False),
                    _xavier_conv2d(fpn_dim, fpn_dim, kernel_size=1),
                    nn.BatchNorm2d(fpn_dim),
                    nn.SiLU(inplace=False),
                )
                for _ in stage_dims
            ]
        )

        # Multi-Query Part-Aware Top-K Selectors (M=4 queries per stage)
        self.tok_norms = nn.ModuleList([nn.LayerNorm(fpn_dim) for _ in stage_dims])
        self.contrast_norms = nn.ModuleList([nn.LayerNorm(fpn_dim) for _ in stage_dims])
        self.gap_ln = nn.LayerNorm(gap_dim)
        self.part_q_projs = nn.ModuleList(
            [_xavier_linear(gap_dim, num_parts * fpn_dim, bias=False) for _ in stage_dims]
        )
        self.contrast_scorers = nn.ModuleList(
            [_xavier_linear(fpn_dim, num_parts, bias=False) for _ in stage_dims]
        )
        self.part_stage_embs = nn.Parameter(torch.zeros(len(stage_dims) * num_parts, fpn_dim))
        nn.init.normal_(self.part_stage_embs, std=0.02)

        # Part Interaction Transformer (12 part tokens -> rich 256-dim vector)
        self.part_block = TransformerEncoderBlock(fpn_dim, num_heads=4, mlp_ratio=2.0, drop=0.1)
        self.part_norm = nn.LayerNorm(fpn_dim)
        self.part_pool_gate = _xavier_linear(fpn_dim, 1)
        self.part_out_proj = nn.Sequential(
            _xavier_linear(fpn_dim * 2, part_out_dim),
            nn.LayerNorm(part_out_dim),
        )
        self.part_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, stage_feats: List[torch.Tensor], z_gap: torch.Tensor) -> torch.Tensor:
        # 1. Top-Down FPN enrichment on side-path (Stage 4 -> Stage 3 -> Stage 2)
        lat = [l(f) for l, f in zip(self.laterals, stage_feats)]
        p4 = lat[2]
        p3 = lat[1] + F.interpolate(p4, size=lat[1].shape[-2:], mode="bilinear", align_corners=False)
        p2 = lat[0] + F.interpolate(p3, size=lat[0].shape[-2:], mode="bilinear", align_corners=False)
        fpn_feats = [self.fpn_smooth[0](p2), self.fpn_smooth[1](p3), self.fpn_smooth[2](p4)]

        z_gap_n = self.gap_ln(z_gap)
        part_tokens_all = []

        # 2. Multi-Query (M=4) Part-Aware Top-K per stage
        for idx, feat in enumerate(fpn_feats):
            bsz, c, h, w = feat.shape
            n = h * w
            k = min(n, max(4, int(round(self.keep_ratio * n))))

            tok = feat.flatten(2).transpose(1, 2)  # (B, N, C)
            tok_n = self.tok_norms[idx](tok)
            diff_n = self.contrast_norms[idx](torch.abs(tok - tok.mean(dim=1, keepdim=True)))

            q = self.part_q_projs[idx](z_gap_n).view(bsz, self.num_parts, c)  # (B, M, C)
            r_sem = torch.einsum("bnc,bmc->bmn", tok_n, q) * self.scale  # (B, M, N)
            r_con = self.contrast_scorers[idx](diff_n).transpose(1, 2)  # (B, M, N)
            r = r_sem + r_con  # (B, M, N)

            if self.local_peak_beta > 0.0 and h >= 3 and w >= 3:
                r_2d = r.reshape(bsz * self.num_parts, 1, h, w)
                local_avg = F.avg_pool2d(r_2d, kernel_size=3, stride=1, padding=1).view(bsz, self.num_parts, n)
                r_sel = r - self.local_peak_beta * local_avg
            else:
                r_sel = r

            _, top_idx = torch.topk(r_sel, k=k, dim=-1, largest=True, sorted=False)  # (B, M, K)
            top_r = torch.gather(r, dim=-1, index=top_idx)  # (B, M, K)
            alpha = torch.softmax(top_r, dim=-1)  # (B, M, K)

            # Gather (B, M, K, C) and weighted-pool -> (B, M, C)
            flat_idx = top_idx.reshape(bsz, self.num_parts * k).unsqueeze(-1).expand(-1, -1, c)
            gathered = torch.gather(tok, dim=1, index=flat_idx).view(bsz, self.num_parts, k, c)
            v_parts = torch.einsum("bmk,bmkc->bmc", alpha, gathered)  # (B, M, C)
            part_tokens_all.append(v_parts)

        # 3. 12 Multi-Scale Part Descriptors -> Self-Attention -> Dual [AttnPool, MaxPool] -> 256-dim
        parts = torch.cat(part_tokens_all, dim=1) + self.part_stage_embs.unsqueeze(0)  # (B, 12, C)
        parts = self.part_norm(self.part_block(parts))
        pool_w = torch.softmax(self.part_pool_gate(parts).squeeze(-1), dim=-1).unsqueeze(-1)  # (B, 12, 1)
        p_attn = (parts * pool_w).sum(dim=1)
        p_max = parts.max(dim=1).values
        z_parts = self.part_out_proj(torch.cat([p_attn, p_max], dim=-1))  # (B, 256)

        return torch.cat([z_gap_n, self.part_scale * z_parts], dim=-1)  # (B, 576)

    def get_stats(self) -> Dict[str, float]:
        return {"part_scale": float(self.part_scale.detach().item())}


class HybridStageTopKSelector(nn.Module):
    """
    End-of-Stage Hybrid Guided Top-K Token Selector for a single stage s:
      r_sem_i = <LN(x_i), W_q LN(z_gap)> / sqrt(C_s)         (Top-Down Semantic)
      r_con_i = w_c^T LN(|x_i - GAP(X_s)|)                   (Bottom-Up Contrast)
      r_i     = r_sem_i + r_con_i
      r_tilde = r - beta * AvgPool3x3(r)                     (Local-Peak Soft-NMS)
      I_s     = TopK(r_tilde, K_s),  K_s = max(min_k, round(rho * H * W))
      alpha_i = softmax(r_i / tau) over i in I_s             (Differentiable Gating)
    """

    def __init__(
        self,
        stage_dim: int,
        gap_dim: int = GAP_DIM,
        keep_ratio: float = 0.15,
        min_k: int = 4,
        local_peak_beta: float = 0.25,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.stage_dim = int(stage_dim)
        self.keep_ratio = float(keep_ratio)
        self.min_k = int(min_k)
        self.local_peak_beta = float(local_peak_beta)
        self.temperature = float(temperature)
        self.scale = float(stage_dim) ** -0.5

        self.token_norm = nn.LayerNorm(stage_dim)
        self.contrast_norm = nn.LayerNorm(stage_dim)
        self.gap_norm = nn.LayerNorm(gap_dim)
        self.query_proj = _xavier_linear(gap_dim, stage_dim, bias=False)
        self.contrast_scorer = _xavier_linear(stage_dim, 1, bias=False)

    def forward(
        self,
        feat: torch.Tensor,
        z_gap: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        bsz, c, h, w = feat.shape
        n = h * w
        k = max(self.min_k, int(round(self.keep_ratio * n)))
        k = min(k, n)

        # Reshape spatial map -> (B, N, C)
        tokens = feat.flatten(2).transpose(1, 2)  # (B, N, C)
        mean_tok = tokens.mean(dim=1, keepdim=True)  # (B, 1, C)

        # 1. Top-Down Semantic score guided by z_gap (320)
        q = self.query_proj(self.gap_norm(z_gap)).unsqueeze(1)  # (B, 1, C)
        r_sem = (self.token_norm(tokens) * q).sum(dim=-1) * self.scale  # (B, N)

        # 2. Bottom-Up Intra-Image Contrast score
        diff = torch.abs(tokens - mean_tok)
        r_con = self.contrast_scorer(self.contrast_norm(diff)).squeeze(-1)  # (B, N)

        r = r_sem + r_con  # (B, N)

        # 3. Local-Peak Soft-NMS (0 extra params) to avoid clustering all K tokens on one highlight
        if self.local_peak_beta > 0.0 and h >= 3 and w >= 3:
            r_2d = r.view(bsz, 1, h, w)
            local_avg = F.avg_pool2d(r_2d, kernel_size=3, stride=1, padding=1).view(bsz, n)
            r_sel = r - self.local_peak_beta * local_avg
        else:
            r_sel = r

        _, top_idx = torch.topk(r_sel, k=k, dim=1, largest=True, sorted=False)  # (B, K)
        top_r = torch.gather(r, dim=1, index=top_idx)  # (B, K)
        alpha = torch.softmax(top_r / self.temperature, dim=1)  # (B, K)

        idx_exp = top_idx.unsqueeze(-1).expand(-1, -1, c)
        top_tokens = torch.gather(tokens, dim=1, index=idx_exp)  # (B, K, C)
        v_fg = torch.bmm(alpha.unsqueeze(1), top_tokens).squeeze(1)  # (B, C)

        return {
            "v_fg": v_fg,
            "top_tokens": top_tokens,
            "top_scores": top_r,
            "alpha": alpha,
            "top_idx": top_idx,
            "all_tokens": tokens,
            "k": k,
            "n": n,
        }


class EndStageTopKFusionHead(nn.Module):
    """
    Modular Post-GAP Fusion head supporting 5 Journal variants:
      - 'sum'            (J1): Soft-Gated Top-K Pool -> Linear(C_s->320)+LN -> learned pi_s -> gamma=0 SUM into z_gap.
      - 'concat'         (J2): Soft-Gated Top-K Pool -> Per-Branch LN + learned lambda_s -> CONCAT (512-dim).
      - 'cross_attn'     (J3): Keep K_2+K_3+K_4 selected tokens -> Linear(C_s->128)+LN+stage_emb -> 4-head Cross-Attn (Q=z_gap) -> gamma=0 SUM into 320.
      - 'bg_debiased'    (J4): Foreground Top-K minus gated Non-TopK Background + Depth-AttnRes (RMSNorm) -> gamma=0 SUM into 320.
      - 'dynamic_router' (J5): Top-K [Mean, Weighted-Std] -> 3 Stage Experts -> Sample-Adaptive Router g(z_gap) -> gamma=0 SUM into 320.
    """

    def __init__(
        self,
        fusion_mode: str,
        stage_dims: Tuple[int, int, int] = STAGE_DIMS,
        gap_dim: int = GAP_DIM,
        keep_ratio: float = 0.15,
        local_peak_beta: float = 0.25,
        attn_dim: int = 128,
        attn_heads: int = 4,
        expert_hidden: int = 128,
    ) -> None:
        super().__init__()
        self.fusion_mode = fusion_mode
        self.stage_dims = tuple(stage_dims)
        self.gap_dim = int(gap_dim)

        self.selectors = nn.ModuleList(
            [
                HybridStageTopKSelector(
                    stage_dim=c_s,
                    gap_dim=gap_dim,
                    keep_ratio=keep_ratio,
                    local_peak_beta=local_peak_beta,
                )
                for c_s in self.stage_dims
            ]
        )

        if fusion_mode == "sum":
            self.out_dim = gap_dim
            self.stage_projs = nn.ModuleList(
                [
                    nn.Sequential(_xavier_linear(c_s, gap_dim), nn.LayerNorm(gap_dim))
                    for c_s in self.stage_dims
                ]
            )
            self.stage_logits = nn.Parameter(torch.zeros(len(self.stage_dims)))
            self.gamma = nn.Parameter(torch.zeros(1))

        elif fusion_mode == "concat":
            self.out_dim = gap_dim + sum(self.stage_dims)  # 320 + 48 + 64 + 80 = 512
            self.gap_ln = nn.LayerNorm(gap_dim)
            self.stage_lns = nn.ModuleList([nn.LayerNorm(c_s) for c_s in self.stage_dims])
            self.stage_scales = nn.Parameter(torch.full((len(self.stage_dims),), 0.5))

        elif fusion_mode == "cross_attn":
            self.out_dim = gap_dim
            self.attn_dim = int(attn_dim)
            self.attn_heads = int(attn_heads)
            assert attn_dim % attn_heads == 0
            self.head_dim = attn_dim // attn_heads

            self.tok_projs = nn.ModuleList(
                [
                    nn.Sequential(_xavier_linear(c_s, attn_dim), nn.LayerNorm(attn_dim))
                    for c_s in self.stage_dims
                ]
            )
            self.stage_embs = nn.Parameter(torch.zeros(len(self.stage_dims), 1, 1, attn_dim))
            nn.init.normal_(self.stage_embs, std=0.02)

            self.q_proj = nn.Sequential(nn.LayerNorm(gap_dim), _xavier_linear(gap_dim, attn_dim, bias=False))
            self.k_proj = _xavier_linear(attn_dim, attn_dim, bias=False)
            self.v_proj = _xavier_linear(attn_dim, attn_dim, bias=False)
            self.out_proj = nn.Sequential(_xavier_linear(attn_dim, gap_dim), nn.LayerNorm(gap_dim))
            self.gamma = nn.Parameter(torch.zeros(1))

        elif fusion_mode == "bg_debiased":
            self.out_dim = gap_dim
            self.bg_gates = nn.ModuleList([_xavier_linear(2 * c_s, c_s) for c_s in self.stage_dims])
            self.bg_eta = nn.Parameter(torch.full((len(self.stage_dims),), 0.1))
            self.stage_projs = nn.ModuleList(
                [
                    nn.Sequential(_xavier_linear(c_s, gap_dim), nn.LayerNorm(gap_dim))
                    for c_s in self.stage_dims
                ]
            )
            # Content-adaptive Depth-AttnRes query (RMSNorm + linear query)
            self.depth_query = nn.Parameter(torch.zeros(gap_dim))
            nn.init.normal_(self.depth_query, std=0.02)
            self.gamma = nn.Parameter(torch.zeros(1))

        elif fusion_mode == "dynamic_router":
            self.out_dim = gap_dim
            self.stage_experts = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.LayerNorm(2 * c_s),
                        _xavier_linear(2 * c_s, expert_hidden),
                        nn.SiLU(inplace=False),
                        _xavier_linear(expert_hidden, gap_dim),
                        nn.LayerNorm(gap_dim),
                    )
                    for c_s in self.stage_dims
                ]
            )
            self.router = nn.Sequential(
                nn.LayerNorm(gap_dim),
                _xavier_linear(gap_dim, len(self.stage_dims)),
            )
            self.gamma = nn.Parameter(torch.zeros(1))

        else:
            raise ValueError(f"Unsupported fusion_mode='{fusion_mode}'")

    @staticmethod
    def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)

    def forward(self, stage_feats: List[torch.Tensor], z_gap: torch.Tensor) -> torch.Tensor:
        selected = [sel(feat, z_gap) for sel, feat in zip(self.selectors, stage_feats)]

        if self.fusion_mode == "sum":
            projs = [proj(s["v_fg"]) for proj, s in zip(self.stage_projs, selected)]
            stacked = torch.stack(projs, dim=1)  # (B, 3, 320)
            weights = torch.softmax(self.stage_logits, dim=0).view(1, -1, 1)
            fused = (stacked * weights).sum(dim=1)
            return z_gap + self.gamma * fused

        if self.fusion_mode == "concat":
            parts = [self.gap_ln(z_gap)]
            for idx, (ln, s) in enumerate(zip(self.stage_lns, selected)):
                parts.append(self.stage_scales[idx] * ln(s["v_fg"]))
            return torch.cat(parts, dim=-1)  # (B, 512)

        if self.fusion_mode == "cross_attn":
            tok_seqs = []
            for idx, (proj, s) in enumerate(zip(self.tok_projs, selected)):
                # Gate selected tokens by sigmoid(top_scores) so gradients flow cleanly into the selector
                gate = torch.sigmoid(s["top_scores"]).unsqueeze(-1)  # (B, K_s, 1)
                t_s = proj(s["top_tokens"]) * gate + self.stage_embs[idx]  # (B, K_s, attn_dim)
                tok_seqs.append(t_s)
            mem = torch.cat(tok_seqs, dim=1)  # (B, K_all, attn_dim)
            bsz, k_all, d = mem.shape
            h = self.attn_heads
            hd = self.head_dim

            q = self.q_proj(z_gap).view(bsz, 1, h, hd).transpose(1, 2)  # (B, h, 1, hd)
            k = self.k_proj(mem).view(bsz, k_all, h, hd).transpose(1, 2)  # (B, h, K_all, hd)
            v = self.v_proj(mem).view(bsz, k_all, h, hd).transpose(1, 2)  # (B, h, K_all, hd)

            attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * (hd ** -0.5), dim=-1)
            out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, d)
            return z_gap + self.gamma * self.out_proj(out)

        if self.fusion_mode == "bg_debiased":
            projs = []
            for idx, (gate_fn, proj, s) in enumerate(zip(self.bg_gates, self.stage_projs, selected)):
                v_fg = s["v_fg"]
                all_tok = s["all_tokens"]  # (B, N, C)
                bsz, n, c = all_tok.shape
                k = s["k"]
                if k < n:
                    # Exact mean of Non-TopK background tokens without boolean indexing overhead
                    total_sum = all_tok.sum(dim=1)  # (B, C)
                    top_sum = s["top_tokens"].sum(dim=1)  # (B, C)
                    v_bg = (total_sum - top_sum) / float(n - k)
                else:
                    v_bg = all_tok.mean(dim=1)

                g_bg = torch.sigmoid(gate_fn(torch.cat([v_fg, v_bg], dim=-1)))
                v_clean = v_fg - self.bg_eta[idx] * g_bg * v_bg
                projs.append(proj(v_clean))

            stacked = torch.stack(projs, dim=1)  # (B, 3, 320)
            normed = self._rms_norm(stacked)
            logits = torch.einsum("bsd,d->bs", normed, self.depth_query)  # (B, 3)
            weights = torch.softmax(logits, dim=1).unsqueeze(-1)  # (B, 3, 1)
            fused = (stacked * weights).sum(dim=1)
            return z_gap + self.gamma * fused

        if self.fusion_mode == "dynamic_router":
            expert_outs = []
            for expert, s in zip(self.stage_experts, selected):
                v_mean = s["v_fg"]  # (B, C)
                alpha = s["alpha"].unsqueeze(-1)  # (B, K, 1)
                diff = s["top_tokens"] - v_mean.unsqueeze(1)  # (B, K, C)
                v_std = torch.sqrt((alpha * diff.pow(2)).sum(dim=1) + 1e-6)  # (B, C)
                expert_outs.append(expert(torch.cat([v_mean, v_std], dim=-1)))  # (B, 320)

            stacked = torch.stack(expert_outs, dim=1)  # (B, 3, 320)
            route_w = torch.softmax(self.router(z_gap), dim=-1).unsqueeze(-1)  # (B, 3, 1)
            fused = (stacked * route_w).sum(dim=1)
            return z_gap + self.gamma * fused

        raise RuntimeError(f"Unexpected fusion_mode='{self.fusion_mode}'")

    def get_stats(self) -> Dict[str, float]:
        stats: Dict[str, float] = {}
        if hasattr(self, "gamma"):
            stats["gamma"] = float(self.gamma.detach().item())
        if hasattr(self, "stage_logits"):
            w = torch.softmax(self.stage_logits.detach(), dim=0).cpu().tolist()
            for i, val in enumerate(w, start=2):
                stats[f"pi_stage{i}"] = float(val)
        if hasattr(self, "stage_scales"):
            for i, val in enumerate(self.stage_scales.detach().cpu().tolist(), start=2):
                stats[f"lambda_stage{i}"] = float(val)
        if hasattr(self, "bg_eta"):
            for i, val in enumerate(self.bg_eta.detach().cpu().tolist(), start=2):
                stats[f"bg_eta_stage{i}"] = float(val)
        return stats


class MobileViTEndStageTopK(nn.Module):
    """
    MobileViT-XXS wrapper supporting:
      - stem_mode='stride1' (exact stride=1 stem reproducing 92.06% / 88.66% anchor) or 'align96'
      - fusion_mode=None (pure baseline) or one of:
          'sum' | 'concat' | 'cross_attn' | 'bg_debiased' | 'dynamic_router'
    Only ONE final nn.Linear(out_dim, classes_num) exists (`self.classifier`),
    ensuring replace_classifier_with_cosine_head works identically for 320-dim and 512-dim heads.
    """

    def __init__(
        self,
        classes_num: int = 36,
        pretrained: bool = True,
        stem_mode: str = "stride1",
        fusion_mode: Optional[str] = None,
        keep_ratio: float = 0.15,
        local_peak_beta: float = 0.25,
        model_name: str = "mobilevit_endstage_topk",
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.stem_mode = stem_mode
        self.fusion_mode = fusion_mode

        self.backbone = timm.create_model("mobilevit_xxs", pretrained=pretrained, num_classes=classes_num)
        if stem_mode == "stride1":
            self.backbone.stem.conv.stride = (1, 1)
        elif stem_mode == "align96":
            self.backbone.stem = Align96TriCueStem(self.backbone.stem, use_max=True, use_smooth=True)
        elif stem_mode != "default":
            raise ValueError(f"Unsupported stem_mode='{stem_mode}'")

        # Detach backbone's Linear so self.classifier is the sole final Linear(out_dim, classes_num)
        orig_fc = self.backbone.head.fc
        self.backbone.head.fc = nn.Identity()

        if fusion_mode is None:
            self.fusion_head = None
            self.classifier = orig_fc
        elif fusion_mode == "ms_token_transformer":
            self.fusion_head = MultiScaleTokenTransformerHead(
                stage_dims=STAGE_DIMS,
                gap_dim=GAP_DIM,
                keep_ratio=keep_ratio,
                local_peak_beta=local_peak_beta,
            )
            self.classifier = orig_fc
        elif fusion_mode == "bilevel_fpn_part_concat":
            self.fusion_head = BiLevelFPNPartTopKHead(
                stage_dims=STAGE_DIMS,
                gap_dim=GAP_DIM,
                keep_ratio=keep_ratio,
                local_peak_beta=local_peak_beta,
            )
            self.classifier = _xavier_linear(self.fusion_head.out_dim, classes_num, bias=True)
        else:
            self.fusion_head = EndStageTopKFusionHead(
                fusion_mode=fusion_mode,
                stage_dims=STAGE_DIMS,
                gap_dim=GAP_DIM,
                keep_ratio=keep_ratio,
                local_peak_beta=local_peak_beta,
            )
            if self.fusion_head.out_dim == orig_fc.in_features:
                self.classifier = orig_fc
            else:
                self.classifier = _xavier_linear(self.fusion_head.out_dim, classes_num, bias=True)

    def get_name(self) -> str:
        return self.model_name

    def get_stem_stats(self) -> Dict[str, float]:
        stats: Dict[str, float] = {}
        if hasattr(self.backbone.stem, "get_stem_stats"):
            stats.update(self.backbone.stem.get_stem_stats())
        if self.fusion_head is not None:
            stats.update(self.fusion_head.get_stats())
        return stats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.stem(x)
        x = self.backbone.stages[0](x)
        x = self.backbone.stages[1](x)
        f2 = self.backbone.stages[2](x)   # End of Stage 2 (B, 48, H2, W2)
        f3 = self.backbone.stages[3](f2)  # End of Stage 3 (B, 64, H3, W3)
        f4 = self.backbone.stages[4](f3)  # End of Stage 4 (B, 80, H4, W4)
        x_final = self.backbone.final_conv(f4)  # (B, 320, H4, W4)

        # Call timm head with head.fc = Identity() so pooling/dropout/flatten stay 100% version-proof
        z_gap = self.backbone.head(x_final)
        if z_gap.ndim > 2:
            z_gap = z_gap.flatten(1)

        if self.fusion_head is not None:
            z_final = self.fusion_head([f2, f3, f4], z_gap)
        else:
            z_final = z_gap

        return self.classifier(z_final)


# ---- Registered 6 Journal Configurations (stem stride=1, LDAM + Cosine + Mixup + OneCycle) ----

class J0_Stride1_Base(MobileViTEndStageTopK):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            classes_num=classes_num,
            pretrained=pretrained,
            stem_mode="stride1",
            fusion_mode=None,
            model_name="j0_stride1_base",
        )


class J1_HybridTopK_Sum(MobileViTEndStageTopK):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            classes_num=classes_num,
            pretrained=pretrained,
            stem_mode="stride1",
            fusion_mode="sum",
            keep_ratio=0.15,
            local_peak_beta=0.25,
            model_name="j1_hybrid_topk_sum",
        )


class J2_HybridTopK_Concat(MobileViTEndStageTopK):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            classes_num=classes_num,
            pretrained=pretrained,
            stem_mode="stride1",
            fusion_mode="concat",
            keep_ratio=0.15,
            local_peak_beta=0.25,
            model_name="j2_hybrid_topk_concat",
        )


class J3_TopK_CrossAttn_Readout(MobileViTEndStageTopK):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            classes_num=classes_num,
            pretrained=pretrained,
            stem_mode="stride1",
            fusion_mode="cross_attn",
            keep_ratio=0.15,
            local_peak_beta=0.25,
            model_name="j3_topk_crossattn_readout",
        )


class J4_BgDebiased_TopK_Sum(MobileViTEndStageTopK):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            classes_num=classes_num,
            pretrained=pretrained,
            stem_mode="stride1",
            fusion_mode="bg_debiased",
            keep_ratio=0.15,
            local_peak_beta=0.25,
            model_name="j4_bg_debiased_topk_sum",
        )


class J5_TopK_DynamicStageRouter_Sum(MobileViTEndStageTopK):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            classes_num=classes_num,
            pretrained=pretrained,
            stem_mode="stride1",
            fusion_mode="dynamic_router",
            keep_ratio=0.15,
            local_peak_beta=0.25,
            model_name="j5_topk_dynamic_stage_router_sum",
        )


class J6_MultiScale_TokenTransformer_Head(MobileViTEndStageTopK):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            classes_num=classes_num,
            pretrained=pretrained,
            stem_mode="stride1",
            fusion_mode="ms_token_transformer",
            keep_ratio=0.15,
            local_peak_beta=0.25,
            model_name="j6_ms_token_transformer_head",
        )


class J7_BiLevel_FPN_PartTopK_Concat(MobileViTEndStageTopK):
    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__(
            classes_num=classes_num,
            pretrained=pretrained,
            stem_mode="stride1",
            fusion_mode="bilevel_fpn_part_concat",
            keep_ratio=0.15,
            local_peak_beta=0.25,
            model_name="j7_bilevel_fpn_part_topk_concat",
        )


JOURNAL_TOPK_REGISTRY = {
    "J0_Stride1_Base": J0_Stride1_Base,
    "J1_HybridTopK_Sum": J1_HybridTopK_Sum,
    "J2_HybridTopK_Concat": J2_HybridTopK_Concat,
    "J3_TopK_CrossAttn_Readout": J3_TopK_CrossAttn_Readout,
    "J4_BgDebiased_TopK_Sum": J4_BgDebiased_TopK_Sum,
    "J5_TopK_DynamicStageRouter_Sum": J5_TopK_DynamicStageRouter_Sum,
    "J6_MultiScale_TokenTransformer_Head": J6_MultiScale_TokenTransformer_Head,
    "J7_BiLevel_FPN_PartTopK_Concat": J7_BiLevel_FPN_PartTopK_Concat,
}
