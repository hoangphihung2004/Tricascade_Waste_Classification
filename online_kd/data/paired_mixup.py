import math
import random
from typing import Tuple

import numpy as np
import torch


class PairedMixupCutMix:
    """
    Synchronized batch-level Mixup (alpha=0.2) + CutMix (alpha=1.0) across paired
    Teacher (384x384) and Student (124x124) tensors.

    Guarantees that both Teacher and Student see the exact same permutation `perm`,
    mixing ratio `lam`, and proportional CutMix bounding box.
    """

    def __init__(
        self,
        mixup_alpha: float = 0.2,
        cutmix_alpha: float = 1.0,
        mix_prob: float = 0.5,
    ) -> None:
        self.mixup_alpha = float(mixup_alpha)
        self.cutmix_alpha = float(cutmix_alpha)
        self.mix_prob = float(mix_prob)

    @property
    def enabled(self) -> bool:
        return self.mix_prob > 0.0 and (self.mixup_alpha > 0.0 or self.cutmix_alpha > 0.0)

    def __call__(
        self,
        images_t: torch.Tensor,
        images_s: torch.Tensor,
        targets: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, bool]:
        if not self.enabled or random.random() > self.mix_prob:
            return images_t, images_s, targets, targets, 1.0, False

        use_mixup = self.mixup_alpha > 0.0
        use_cutmix = self.cutmix_alpha > 0.0
        if use_mixup and use_cutmix:
            mode = "mixup" if random.random() < 0.5 else "cutmix"
        elif use_mixup:
            mode = "mixup"
        else:
            mode = "cutmix"

        batch_size = images_s.size(0)
        perm = torch.randperm(batch_size, device=images_s.device)
        targets_a = targets
        targets_b = targets[perm]

        if mode == "mixup":
            lam = float(np.random.beta(self.mixup_alpha, self.mixup_alpha))
            mixed_t = lam * images_t + (1.0 - lam) * images_t[perm]
            mixed_s = lam * images_s + (1.0 - lam) * images_s[perm]
            return mixed_t, mixed_s, targets_a, targets_b, lam, True

        # CutMix: sample normalized box coordinates [0, 1] once and scale to both 384 and 124
        lam_raw = float(np.random.beta(self.cutmix_alpha, self.cutmix_alpha))
        cut_rat = math.sqrt(max(0.0, 1.0 - lam_raw))
        cx = random.random()
        cy = random.random()
        half_w = 0.5 * cut_rat
        half_h = 0.5 * cut_rat

        rx1 = max(0.0, cx - half_w)
        ry1 = max(0.0, cy - half_h)
        rx2 = min(1.0, cx + half_w)
        ry2 = min(1.0, cy + half_h)

        _, _, ht, wt = images_t.shape
        _, _, hs, ws = images_s.shape

        tx1, tx2 = int(round(rx1 * wt)), int(round(rx2 * wt))
        ty1, ty2 = int(round(ry1 * ht)), int(round(ry2 * ht))
        sx1, sx2 = int(round(rx1 * ws)), int(round(rx2 * ws))
        sy1, sy2 = int(round(ry1 * hs)), int(round(ry2 * hs))

        mixed_t = images_t.clone()
        mixed_s = images_s.clone()
        mixed_t[:, :, ty1:ty2, tx1:tx2] = images_t[perm, :, ty1:ty2, tx1:tx2]
        mixed_s[:, :, sy1:sy2, sx1:sx2] = images_s[perm, :, sy1:sy2, sx1:sx2]

        # Exact area-adjusted lambda from Student resolution
        lam = 1.0 - ((sx2 - sx1) * (sy2 - sy1) / float(ws * hs))
        return mixed_t, mixed_s, targets_a, targets_b, float(lam), True
