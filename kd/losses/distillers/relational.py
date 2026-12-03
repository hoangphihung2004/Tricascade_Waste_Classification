from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from losses.distillers.base import BaseDistiller


def _pdist(e: torch.Tensor, squared: bool = False, eps: float = 1e-12) -> torch.Tensor:
    e_square = e.pow(2).sum(dim=1)
    prod = e @ e.t()
    res = (e_square.unsqueeze(1) + e_square.unsqueeze(0) - 2.0 * prod).clamp(min=eps)
    if not squared:
        res = res.sqrt()
    res = res.clone()
    res[range(len(e)), range(len(e))] = 0.0
    return res


class RKD(BaseDistiller):
    """
    Relational Knowledge Distillation (Park et al., CVPR 2019 — mdistiller formulation)
    on final pooled embeddings P: Teacher (B, 2304) <-> Student (B, 320).
    Zero projector parameters; invariant to channel and resolution mismatch.
    """

    def __init__(
        self,
        w_dist: float = 25.0,
        w_angle: float = 50.0,
        kd_weight: float = 1.0,
        kd_warmup_epochs: int = 3,
    ) -> None:
        super().__init__(kd_weight=kd_weight, kd_warmup_epochs=kd_warmup_epochs)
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
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        f_s = s_out["pre_logits"]
        f_t = t_out["pre_logits"].detach()

        if f_s.size(0) < 2:
            zero = f_s.new_zeros(())
            return zero, {"kd_raw": 0.0, "kd_weighted": 0.0}

        # Distance-wise potential
        with torch.no_grad():
            t_d = _pdist(f_t, squared=False)
            mean_td = t_d[t_d > 0].mean().clamp_min(1e-8)
            t_d = t_d / mean_td

        d = _pdist(f_s, squared=False)
        mean_d = d[d > 0].mean().clamp_min(1e-8)
        d = d / mean_d
        loss_d = F.smooth_l1_loss(d, t_d, reduction="mean")

        # Angle-wise potential
        with torch.no_grad():
            td = f_t.unsqueeze(0) - f_t.unsqueeze(1)
            norm_td = F.normalize(td, p=2, dim=2)
            t_angle = torch.bmm(norm_td, norm_td.transpose(1, 2)).view(-1)

        sd = f_s.unsqueeze(0) - f_s.unsqueeze(1)
        norm_sd = F.normalize(sd, p=2, dim=2)
        s_angle = torch.bmm(norm_sd, norm_sd.transpose(1, 2)).view(-1)
        loss_a = F.smooth_l1_loss(s_angle, t_angle, reduction="mean")

        raw_loss = self.w_dist * loss_d + self.w_angle * loss_a
        weight = self.kd_weight * self.warmup_factor(epoch)
        weighted = weight * raw_loss
        return weighted, {
            "kd_raw": float(raw_loss.detach().item()),
            "kd_weighted": float(weighted.detach().item()),
        }


class SP(BaseDistiller):
    """
    Similarity-Preserving Knowledge Distillation (Tung & Mori, ICCV 2019 — mdistiller formulation)
    on final pooled embeddings P: Teacher (B, 2304) <-> Student (B, 320).
    Compares row-L2-normalized Gram matrices G = P @ P^T in R^(B x B). Zero projector parameters.
    """

    def __init__(
        self,
        kd_weight: float = 3000.0,
        kd_warmup_epochs: int = 3,
    ) -> None:
        super().__init__(kd_weight=kd_weight, kd_warmup_epochs=kd_warmup_epochs)

    def forward(
        self,
        s_out: Dict[str, Any],
        t_out: Dict[str, Any],
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
        epoch: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        f_s = s_out["pre_logits"]
        f_t = t_out["pre_logits"].detach()
        bsz = f_s.size(0)

        g_s = F.normalize(torch.mm(f_s, f_s.t()), p=2, dim=1)
        g_t = F.normalize(torch.mm(f_t, f_t.t()), p=2, dim=1)
        raw_loss = (g_t - g_s).pow(2).sum() / float(bsz * bsz)

        weight = self.kd_weight * self.warmup_factor(epoch)
        weighted = weight * raw_loss
        return weighted, {
            "kd_raw": float(raw_loss.detach().item()),
            "kd_weighted": float(weighted.detach().item()),
        }


class PKT(BaseDistiller):
    """
    Probabilistic Knowledge Transfer (Passalis & Tefas, ECCV 2018 — mdistiller formulation)
    on final pooled embeddings P: Teacher (B, 2304) <-> Student (B, 320).
    Matches pairwise cosine similarity probability distributions — directly aligned with
    the Teacher's L2-normalized Cosine Classifier space. Zero projector parameters.
    """

    def __init__(
        self,
        kd_weight: float = 30.0,
        kd_warmup_epochs: int = 3,
        eps: float = 1e-7,
    ) -> None:
        super().__init__(kd_weight=kd_weight, kd_warmup_epochs=kd_warmup_epochs)
        self.eps = float(eps)

    def forward(
        self,
        s_out: Dict[str, Any],
        t_out: Dict[str, Any],
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
        epoch: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        f_s = F.normalize(s_out["pre_logits"], p=2, dim=1)
        f_t = F.normalize(t_out["pre_logits"].detach(), p=2, dim=1)

        s_sim = (torch.mm(f_s, f_s.t()) + 1.0) * 0.5
        t_sim = (torch.mm(f_t, f_t.t()) + 1.0) * 0.5

        s_cond = s_sim / (s_sim.sum(dim=1, keepdim=True) + self.eps)
        t_cond = t_sim / (t_sim.sum(dim=1, keepdim=True) + self.eps)

        raw_loss = (t_cond * torch.log((t_cond + self.eps) / (s_cond + self.eps))).sum(dim=1).mean()
        weight = self.kd_weight * self.warmup_factor(epoch)
        weighted = weight * raw_loss
        return weighted, {
            "kd_raw": float(raw_loss.detach().item()),
            "kd_weighted": float(weighted.detach().item()),
        }
