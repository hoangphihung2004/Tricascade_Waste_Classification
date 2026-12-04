from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from losses.distillers.base import BaseOnlineDistiller


def _pdist(e: torch.Tensor, squared: bool = False, eps: float = 1e-12) -> torch.Tensor:
    e_square = e.pow(2).sum(dim=1)
    prod = e @ e.t()
    res = (e_square.unsqueeze(1) + e_square.unsqueeze(0) - 2.0 * prod).clamp(min=eps)
    if not squared:
        res = res.sqrt()
    res = res.clone()
    res[range(len(e)), range(len(e))] = 0.0
    return res


def _rkd_pair(
    f_learner: torch.Tensor,
    f_peer_det: torch.Tensor,
    w_dist: float,
    w_angle: float,
) -> torch.Tensor:
    if f_learner.size(0) < 2:
        return f_learner.new_zeros(())

    with torch.no_grad():
        t_d = _pdist(f_peer_det, squared=False)
        t_d = t_d / t_d[t_d > 0].mean().clamp_min(1e-8)

    d = _pdist(f_learner, squared=False)
    d = d / d[d > 0].mean().clamp_min(1e-8)
    loss_d = F.smooth_l1_loss(d, t_d, reduction="mean")

    with torch.no_grad():
        td = f_peer_det.unsqueeze(0) - f_peer_det.unsqueeze(1)
        norm_td = F.normalize(td, p=2, dim=2)
        t_angle = torch.bmm(norm_td, norm_td.transpose(1, 2)).view(-1)

    sd = f_learner.unsqueeze(0) - f_learner.unsqueeze(1)
    norm_sd = F.normalize(sd, p=2, dim=2)
    s_angle = torch.bmm(norm_sd, norm_sd.transpose(1, 2)).view(-1)
    loss_a = F.smooth_l1_loss(s_angle, t_angle, reduction="mean")

    return w_dist * loss_d + w_angle * loss_a


def _sp_pair(f_learner: torch.Tensor, f_peer_det: torch.Tensor) -> torch.Tensor:
    bsz = f_learner.size(0)
    g_l = F.normalize(torch.mm(f_learner, f_learner.t()), p=2, dim=1)
    g_p = F.normalize(torch.mm(f_peer_det, f_peer_det.t()), p=2, dim=1)
    return (g_p - g_l).pow(2).sum() / float(bsz * bsz)


def _pkt_pair(f_learner: torch.Tensor, f_peer_det: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    f_l = F.normalize(f_learner, p=2, dim=1)
    f_p = F.normalize(f_peer_det, p=2, dim=1)

    l_sim = (torch.mm(f_l, f_l.t()) + 1.0) * 0.5
    p_sim = (torch.mm(f_p, f_p.t()) + 1.0) * 0.5

    l_cond = l_sim / (l_sim.sum(dim=1, keepdim=True) + eps)
    p_cond = p_sim / (p_sim.sum(dim=1, keepdim=True) + eps)
    return torch.mean(p_cond * torch.log((p_cond + eps) / (l_cond + eps)))


class OnlineRKD(BaseOnlineDistiller):
    """Online RKD (Park et al., CVPR 2019) on pooled 2304 <-> 320. Symmetric, 0 projector."""

    def __init__(
        self,
        w_dist: float = 25.0,
        w_angle: float = 50.0,
        mutual: bool = True,
        student_kd_weight: float = 1.0,
        teacher_kd_weight: float = 0.5,
        kd_warmup_epochs: int = 3,
    ) -> None:
        super().__init__(
            mutual=mutual,
            student_kd_weight=student_kd_weight,
            teacher_kd_weight=teacher_kd_weight,
            kd_warmup_epochs=kd_warmup_epochs,
        )
        self.w_dist = float(w_dist)
        self.w_angle = float(w_angle)

    def forward(
        self,
        s_out: Dict[str, Any],
        t_out: Dict[str, Any],
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
        epoch: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        p_s = s_out["pre_logits"]
        p_t = t_out["pre_logits"]
        w = self.warmup_factor(epoch)

        loss_s = w * self.student_kd_weight * _rkd_pair(p_s, p_t.detach(), self.w_dist, self.w_angle)
        if self.mutual and self.teacher_kd_weight > 0.0:
            loss_t = w * self.teacher_kd_weight * _rkd_pair(p_t, p_s.detach(), self.w_dist, self.w_angle)
        else:
            loss_t = p_t.new_zeros(())

        return loss_s, loss_t, {
            "kd_s": float(loss_s.detach().item()),
            "kd_t": float(loss_t.detach().item()),
        }


class OnlineSP(BaseOnlineDistiller):
    """Online SP (Tung & Mori, ICCV 2019) on pooled 2304 <-> 320. Symmetric, 0 projector."""

    def __init__(
        self,
        mutual: bool = True,
        student_kd_weight: float = 200.0,
        teacher_kd_weight: float = 100.0,
        kd_warmup_epochs: int = 3,
    ) -> None:
        super().__init__(
            mutual=mutual,
            student_kd_weight=student_kd_weight,
            teacher_kd_weight=teacher_kd_weight,
            kd_warmup_epochs=kd_warmup_epochs,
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
        p_s = s_out["pre_logits"]
        p_t = t_out["pre_logits"]
        w = self.warmup_factor(epoch)

        loss_s = w * self.student_kd_weight * _sp_pair(p_s, p_t.detach())
        if self.mutual and self.teacher_kd_weight > 0.0:
            loss_t = w * self.teacher_kd_weight * _sp_pair(p_t, p_s.detach())
        else:
            loss_t = p_t.new_zeros(())

        return loss_s, loss_t, {
            "kd_s": float(loss_s.detach().item()),
            "kd_t": float(loss_t.detach().item()),
        }


class OnlinePKT(BaseOnlineDistiller):
    """Online PKT (Passalis & Tefas, ECCV 2018 — exact mdistiller mean) on pooled 2304 <-> 320."""

    def __init__(
        self,
        mutual: bool = True,
        student_kd_weight: float = 30.0,
        teacher_kd_weight: float = 15.0,
        kd_warmup_epochs: int = 3,
        eps: float = 1e-7,
    ) -> None:
        super().__init__(
            mutual=mutual,
            student_kd_weight=student_kd_weight,
            teacher_kd_weight=teacher_kd_weight,
            kd_warmup_epochs=kd_warmup_epochs,
        )
        self.eps = float(eps)

    def forward(
        self,
        s_out: Dict[str, Any],
        t_out: Dict[str, Any],
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
        epoch: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        p_s = s_out["pre_logits"]
        p_t = t_out["pre_logits"]
        w = self.warmup_factor(epoch)

        loss_s = w * self.student_kd_weight * _pkt_pair(p_s, p_t.detach(), eps=self.eps)
        if self.mutual and self.teacher_kd_weight > 0.0:
            loss_t = w * self.teacher_kd_weight * _pkt_pair(p_t, p_s.detach(), eps=self.eps)
        else:
            loss_t = p_t.new_zeros(())

        return loss_s, loss_t, {
            "kd_s": float(loss_s.detach().item()),
            "kd_t": float(loss_t.detach().item()),
        }
