from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from losses.distillers.base import BaseOnlineDistiller


class OnlineFitNetPooled(BaseOnlineDistiller):
    """Online 1D Feature KD: projects Student (320) UP -> Teacher (2304). Unidirectional T -> S."""

    def __init__(
        self,
        student_dim: int = 320,
        teacher_dim: int = 2304,
        loss_mode: str = "cosine",
        student_kd_weight: float = 1.0,
        kd_warmup_epochs: int = 3,
    ) -> None:
        super().__init__(
            mutual=False,
            student_kd_weight=student_kd_weight,
            teacher_kd_weight=0.0,
            kd_warmup_epochs=kd_warmup_epochs,
        )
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
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        p_s = F.normalize(self.projector(s_out["pre_logits"]), p=2, dim=-1)
        p_t = F.normalize(t_out["pre_logits"].detach(), p=2, dim=-1)

        if self.loss_mode == "cosine":
            raw = (1.0 - (p_s * p_t).sum(dim=-1)).mean()
        elif self.loss_mode == "mse":
            raw = F.mse_loss(p_s, p_t)
        else:
            raise ValueError(f"Unsupported fitnet_pooled_loss='{self.loss_mode}'")

        loss_s = self.warmup_factor(epoch) * self.student_kd_weight * raw
        loss_t = p_s.new_zeros(())
        return loss_s, loss_t, {"kd_s": float(loss_s.detach().item()), "kd_t": 0.0}


class OnlineFitNet2D(BaseOnlineDistiller):
    """Online 2D FitNet on flexible feature_stages (default ['s4']). Unidirectional T -> S."""

    def __init__(
        self,
        feature_stages: List[str],
        student_stage_channels: Dict[str, int],
        teacher_stage_channels: Dict[str, int],
        student_kd_weight: float = 1.0,
        kd_warmup_epochs: int = 3,
    ) -> None:
        super().__init__(
            mutual=False,
            student_kd_weight=student_kd_weight,
            teacher_kd_weight=0.0,
            kd_warmup_epochs=kd_warmup_epochs,
        )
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
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        total = s_out["logits"].new_zeros(())
        for stage in self.feature_stages:
            f_s = self.projectors[stage](s_out["stages"][stage])
            f_t = t_out["stages"][stage].detach()
            if f_t.shape[-2:] != f_s.shape[-2:]:
                f_t = F.adaptive_avg_pool2d(f_t, output_size=f_s.shape[-2:])
            total = total + F.mse_loss(f_s, f_t)

        raw = total / float(len(self.feature_stages))
        loss_s = self.warmup_factor(epoch) * self.student_kd_weight * raw
        loss_t = s_out["logits"].new_zeros(())
        return loss_s, loss_t, {"kd_s": float(loss_s.detach().item()), "kd_t": 0.0}


class OnlineAttentionTransfer(BaseOnlineDistiller):
    """
    Online Attention Transfer (exact mdistiller pooling order) on flexible feature_stages.
    Zero projector parameters -> supports BOTH mutual=True (T <-> S) and mutual=False (T -> S).
    """

    def __init__(
        self,
        feature_stages: List[str],
        mutual: bool = True,
        student_kd_weight: float = 1000.0,
        teacher_kd_weight: float = 500.0,
        kd_warmup_epochs: int = 3,
        p: int = 2,
    ) -> None:
        super().__init__(
            mutual=mutual,
            student_kd_weight=student_kd_weight,
            teacher_kd_weight=teacher_kd_weight,
            kd_warmup_epochs=kd_warmup_epochs,
        )
        self.feature_stages = list(feature_stages)
        self.p = int(p)

    def _at_flat(self, feat: torch.Tensor) -> torch.Tensor:
        return F.normalize(feat.pow(self.p).mean(dim=1).flatten(1), p=2, dim=1)

    def forward(
        self,
        s_out: Dict[str, Any],
        t_out: Dict[str, Any],
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
        epoch: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        w = self.warmup_factor(epoch)
        raw_s = s_out["logits"].new_zeros(())
        raw_t = t_out["logits"].new_zeros(())

        for stage in self.feature_stages:
            f_s = s_out["stages"][stage]
            f_t = t_out["stages"][stage]
            f_t_pooled = F.adaptive_avg_pool2d(f_t, output_size=f_s.shape[-2:]) if f_t.shape[-2:] != f_s.shape[-2:] else f_t

            a_s = self._at_flat(f_s)
            a_t = self._at_flat(f_t_pooled)

            raw_s = raw_s + (a_s - a_t.detach()).pow(2).mean()
            if self.mutual and self.teacher_kd_weight > 0.0:
                raw_t = raw_t + (a_t - a_s.detach()).pow(2).mean()

        loss_s = w * self.student_kd_weight * raw_s
        loss_t = w * self.teacher_kd_weight * raw_t if (self.mutual and self.teacher_kd_weight > 0.0) else t_out["logits"].new_zeros(())
        return loss_s, loss_t, {
            "kd_s": float(loss_s.detach().item()),
            "kd_t": float(loss_t.detach().item()),
        }


class ABF(nn.Module):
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


class OnlineReviewKD(BaseOnlineDistiller):
    """Online ReviewKD (ABF + HCL) on flexible feature_stages. Unidirectional T -> S."""

    def __init__(
        self,
        feature_stages: List[str],
        student_stage_channels: Dict[str, int],
        teacher_stage_channels: Dict[str, int],
        mid_channels: int = 256,
        student_kd_weight: float = 1.0,
        kd_warmup_epochs: int = 3,
    ) -> None:
        super().__init__(
            mutual=False,
            student_kd_weight=student_kd_weight,
            teacher_kd_weight=0.0,
            kd_warmup_epochs=kd_warmup_epochs,
        )
        self.feature_stages = list(feature_stages)
        self.abfs = nn.ModuleList()
        num_stages = len(self.feature_stages)
        for idx, stage in enumerate(self.feature_stages):
            self.abfs.append(
                ABF(
                    in_channel=int(student_stage_channels[stage]),
                    mid_channel=int(mid_channels),
                    out_channel=int(teacher_stage_channels[stage]),
                    fuse=(idx < num_stages - 1),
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
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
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

        raw = _hcl_loss(projected_s, aligned_t)
        loss_s = self.warmup_factor(epoch) * self.student_kd_weight * raw
        loss_t = s_out["logits"].new_zeros(())
        return loss_s, loss_t, {"kd_s": float(loss_s.detach().item()), "kd_t": 0.0}
