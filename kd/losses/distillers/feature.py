from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from losses.distillers.base import BaseDistiller


class FitNetPooled(BaseDistiller):
    """
    1D Feature Matching on final pooled embeddings P:
      Projects Student (B, 320) UP -> Teacher (B, 2304) via train-only Linear(320, 2304, bias=False).
      Discarded completely at inference time (Student stays 0.96M params / 0.16 GFLOPs).
    """

    def __init__(
        self,
        student_dim: int = 320,
        teacher_dim: int = 2304,
        loss_mode: str = "cosine",
        kd_weight: float = 1.0,
        kd_warmup_epochs: int = 3,
    ) -> None:
        super().__init__(kd_weight=kd_weight, kd_warmup_epochs=kd_warmup_epochs)
        self.loss_mode = loss_mode.lower().strip()
        self.projector = nn.Linear(int(student_dim), int(teacher_dim), bias=False)
        nn.init.xavier_uniform_(self.projector.weight)

    def forward(
        self,
        s_out: Dict[str, Any],
        t_out: Dict[str, Any],
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
        epoch: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        p_s = self.projector(s_out["pre_logits"])
        p_t = t_out["pre_logits"].detach()

        p_s_norm = F.normalize(p_s, p=2, dim=-1)
        p_t_norm = F.normalize(p_t, p=2, dim=-1)

        if self.loss_mode == "cosine":
            raw_loss = (1.0 - (p_s_norm * p_t_norm).sum(dim=-1)).mean()
        elif self.loss_mode == "mse":
            raw_loss = F.mse_loss(p_s_norm, p_t_norm)
        else:
            raise ValueError(f"Unsupported fitnet_pooled_loss='{self.loss_mode}'")

        weight = self.kd_weight * self.warmup_factor(epoch)
        weighted = weight * raw_loss
        return weighted, {
            "kd_raw": float(raw_loss.detach().item()),
            "kd_weighted": float(weighted.detach().item()),
        }


class FitNet2D(BaseDistiller):
    """
    FitNet (Romero et al., ICLR 2015 — mdistiller 2D spatial formulation) with flexible stage selection.
    Projects Student stage (C_s -> C_t) via Conv1x1 + BN and aligns Teacher spatial size via
    adaptive_avg_pool2d (exact 3x3 pooling for s2/s3/s4: 48->16, 24->8, 12->4).
    """

    def __init__(
        self,
        feature_stages: List[str],
        student_stage_channels: Dict[str, int],
        teacher_stage_channels: Dict[str, int],
        kd_weight: float = 1.0,
        kd_warmup_epochs: int = 3,
    ) -> None:
        super().__init__(kd_weight=kd_weight, kd_warmup_epochs=kd_warmup_epochs)
        self.feature_stages = list(feature_stages)
        self.projectors = nn.ModuleDict()
        for stage in self.feature_stages:
            c_s = int(student_stage_channels[stage])
            c_t = int(teacher_stage_channels[stage])
            self.projectors[stage] = nn.Sequential(
                nn.Conv2d(c_s, c_t, kernel_size=1, bias=False),
                nn.BatchNorm2d(c_t),
            )

    def forward(
        self,
        s_out: Dict[str, Any],
        t_out: Dict[str, Any],
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
        epoch: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total = s_out["logits"].new_zeros(())
        for stage in self.feature_stages:
            f_s = self.projectors[stage](s_out["stages"][stage])
            f_t = t_out["stages"][stage].detach()
            if f_t.shape[-2:] != f_s.shape[-2:]:
                f_t = F.adaptive_avg_pool2d(f_t, output_size=f_s.shape[-2:])
            total = total + F.mse_loss(f_s, f_t)

        raw_loss = total / float(len(self.feature_stages))
        weight = self.kd_weight * self.warmup_factor(epoch)
        weighted = weight * raw_loss
        return weighted, {
            "kd_raw": float(raw_loss.detach().item()),
            "kd_weighted": float(weighted.detach().item()),
        }


class AttentionTransfer(BaseDistiller):
    """
    Attention Transfer (Zagoruyko & Komodakis, ICLR 2017 — mdistiller formulation)
    with flexible stage selection (default ['s2', 's3', 's4'], supports any subset of s1..s4).
    Zero projector parameters; aligns Teacher 2D attention map via adaptive_avg_pool2d.
    """

    def __init__(
        self,
        feature_stages: List[str],
        kd_weight: float = 1000.0,
        kd_warmup_epochs: int = 3,
        p: int = 2,
    ) -> None:
        super().__init__(kd_weight=kd_weight, kd_warmup_epochs=kd_warmup_epochs)
        self.feature_stages = list(feature_stages)
        self.p = int(p)

    def _attention_map(self, feat: torch.Tensor) -> torch.Tensor:
        return feat.pow(self.p).mean(dim=1, keepdim=True)

    def forward(
        self,
        s_out: Dict[str, Any],
        t_out: Dict[str, Any],
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
        epoch: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total = s_out["logits"].new_zeros(())
        for stage in self.feature_stages:
            a_s = self._attention_map(s_out["stages"][stage])
            a_t = self._attention_map(t_out["stages"][stage].detach())
            if a_t.shape[-2:] != a_s.shape[-2:]:
                a_t = F.adaptive_avg_pool2d(a_t, output_size=a_s.shape[-2:])
            a_s_flat = F.normalize(a_s.flatten(1), p=2, dim=1)
            a_t_flat = F.normalize(a_t.flatten(1), p=2, dim=1)
            total = total + (a_s_flat - a_t_flat).pow(2).mean()

        weight = self.kd_weight * self.warmup_factor(epoch)
        weighted = weight * total
        return weighted, {
            "kd_raw": float(total.detach().item()),
            "kd_weighted": float(weighted.detach().item()),
        }


class ABF(nn.Module):
    """Attention-Based Fusion block from ReviewKD (Chen et al., CVPR 2021)."""

    def __init__(self, in_channel: int, mid_channel: int, out_channel: int, fuse: bool) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channel, mid_channel, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channel),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(mid_channel, out_channel, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channel),
        )
        if fuse:
            self.att_conv = nn.Sequential(
                nn.Conv2d(mid_channel * 2, 2, kernel_size=1),
                nn.Sigmoid(),
            )
        else:
            self.att_conv = None

    def forward(
        self,
        x: torch.Tensor,
        y: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.conv1(x)
        if self.att_conv is not None and y is not None:
            if y.shape[-2:] != x.shape[-2:]:
                y = F.interpolate(y, size=x.shape[-2:], mode="nearest")
            z = torch.cat([x, y], dim=1)
            att = self.att_conv(z)
            x = x * att[:, 0:1, :, :] + y * att[:, 1:2, :, :]
        out = self.conv2(x)
        return out, x


def _hcl_loss(fstudent: List[torch.Tensor], fteacher: List[torch.Tensor]) -> torch.Tensor:
    """Hierarchical Context Loss (ReviewKD, CVPR 2021)."""
    loss_all = fstudent[0].new_zeros(())
    for fs, ft in zip(fstudent, fteacher):
        _, _, h, w = fs.shape
        loss = F.mse_loss(fs, ft, reduction="mean")
        cnt = 1.0
        tot = 1.0
        for level in (4, 2, 1):
            if level >= h or level >= w:
                continue
            tmp_fs = F.adaptive_avg_pool2d(fs, (level, level))
            tmp_ft = F.adaptive_avg_pool2d(ft, (level, level))
            cnt /= 2.0
            loss = loss + F.mse_loss(tmp_fs, tmp_ft, reduction="mean") * cnt
            tot += cnt
        loss_all = loss_all + loss / tot
    return loss_all


class ReviewKD(BaseDistiller):
    """
    Reviewing Knowledge Distillation via Feature Pyramid (Chen et al., CVPR 2021 — mdistiller formulation)
    with flexible stage selection (default ['s2', 's3', 's4'], supports any subset of s1..s4).
    Fuses deep-to-shallow Student features via ABF, projects UP to Teacher channels,
    aligns Teacher spatial maps via adaptive_avg_pool2d, and computes multi-scale HCL.
    """

    def __init__(
        self,
        feature_stages: List[str],
        student_stage_channels: Dict[str, int],
        teacher_stage_channels: Dict[str, int],
        mid_channels: int = 256,
        kd_weight: float = 1.0,
        kd_warmup_epochs: int = 3,
    ) -> None:
        super().__init__(kd_weight=kd_weight, kd_warmup_epochs=kd_warmup_epochs)
        # Canonical shallow -> deep order; ABF runs deep -> shallow
        self.feature_stages = list(feature_stages)
        self.abfs = nn.ModuleList()
        num_stages = len(self.feature_stages)
        for idx, stage in enumerate(self.feature_stages):
            is_deepest = idx == num_stages - 1
            self.abfs.append(
                ABF(
                    in_channel=int(student_stage_channels[stage]),
                    mid_channel=int(mid_channels),
                    out_channel=int(teacher_stage_channels[stage]),
                    fuse=not is_deepest,
                )
            )

    def forward(
        self,
        s_out: Dict[str, Any],
        t_out: Dict[str, Any],
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
        epoch: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        # Deep -> shallow ABF review pass
        s_feats_rev = [s_out["stages"][s] for s in reversed(self.feature_stages)]
        t_feats_rev = [t_out["stages"][s].detach() for s in reversed(self.feature_stages)]
        abfs_rev = list(reversed(self.abfs))

        projected_s: List[torch.Tensor] = []
        aligned_t: List[torch.Tensor] = []

        prev_mid: Optional[torch.Tensor] = None
        for fs, ft, abf in zip(s_feats_rev, t_feats_rev, abfs_rev):
            out_s, prev_mid = abf(fs, prev_mid)
            if ft.shape[-2:] != out_s.shape[-2:]:
                ft = F.adaptive_avg_pool2d(ft, output_size=out_s.shape[-2:])
            projected_s.append(out_s)
            aligned_t.append(ft)

        raw_loss = _hcl_loss(projected_s, aligned_t)
        weight = self.kd_weight * self.warmup_factor(epoch)
        weighted = weight * raw_loss
        return weighted, {
            "kd_raw": float(raw_loss.detach().item()),
            "kd_weighted": float(weighted.detach().item()),
        }
