import random
from typing import Tuple

import numpy as np
import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PairedDualResTransform:
    """
    Synchronized dual-resolution transform matching teacher_ldam parameter-for-parameter:
      1. ToTensor() -> float32 [0, 1]
      2. RandomHorizontalFlip(p=0.5)
      3. RandomRotation(degrees=15)
      4. RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1))
         (translation pixels scaled proportionally to teacher_size vs student_size)
      5. ColorJitter(brightness=0.15, contrast=0.15) -- zero hue shift
      6. Normalize(IMAGENET_MEAN, IMAGENET_STD)

    For eval (is_train=False), applies strictly ToTensor() + Normalize() on both streams.
    """

    def __init__(
        self,
        is_train: bool = True,
        hflip_prob: float = 0.5,
        rotation_degrees: float = 15.0,
        translate_frac: float = 0.1,
        scale_range: Tuple[float, float] = (0.9, 1.1),
        brightness: float = 0.15,
        contrast: float = 0.15,
    ) -> None:
        self.is_train = bool(is_train)
        self.hflip_prob = float(hflip_prob)
        self.rotation_degrees = float(rotation_degrees)
        self.translate_frac = float(translate_frac)
        self.scale_range = (float(scale_range[0]), float(scale_range[1]))
        self.brightness = float(brightness)
        self.contrast = float(contrast)

    def __call__(self, img_t_np: np.ndarray, img_s_np: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        t_tensor = TF.to_tensor(img_t_np)
        s_tensor = TF.to_tensor(img_s_np)

        if self.is_train:
            # 1. Synchronized Horizontal Flip
            if random.random() < self.hflip_prob:
                t_tensor = TF.hflip(t_tensor)
                s_tensor = TF.hflip(s_tensor)

            # 2. Synchronized Random Rotation (±15 deg)
            angle = random.uniform(-self.rotation_degrees, self.rotation_degrees)
            t_tensor = TF.rotate(t_tensor, angle=angle, interpolation=InterpolationMode.NEAREST)
            s_tensor = TF.rotate(s_tensor, angle=angle, interpolation=InterpolationMode.NEAREST)

            # 3. Synchronized Random Affine (translate ±10%, scale 0.9..1.1)
            tx_frac = random.uniform(-self.translate_frac, self.translate_frac)
            ty_frac = random.uniform(-self.translate_frac, self.translate_frac)
            scale = random.uniform(self.scale_range[0], self.scale_range[1])

            _, ht, wt = t_tensor.shape
            _, hs, ws = s_tensor.shape
            t_tensor = TF.affine(
                t_tensor,
                angle=0.0,
                translate=[int(round(tx_frac * wt)), int(round(ty_frac * ht))],
                scale=scale,
                shear=[0.0, 0.0],
                interpolation=InterpolationMode.NEAREST,
            )
            s_tensor = TF.affine(
                s_tensor,
                angle=0.0,
                translate=[int(round(tx_frac * ws)), int(round(ty_frac * hs))],
                scale=scale,
                shear=[0.0, 0.0],
                interpolation=InterpolationMode.NEAREST,
            )

            # 4. Synchronized ColorJitter (brightness & contrast only, random order)
            b_factor = random.uniform(max(0.0, 1.0 - self.brightness), 1.0 + self.brightness)
            c_factor = random.uniform(max(0.0, 1.0 - self.contrast), 1.0 + self.contrast)
            if random.random() < 0.5:
                t_tensor = TF.adjust_brightness(t_tensor, b_factor)
                s_tensor = TF.adjust_brightness(s_tensor, b_factor)
                t_tensor = TF.adjust_contrast(t_tensor, c_factor)
                s_tensor = TF.adjust_contrast(s_tensor, c_factor)
            else:
                t_tensor = TF.adjust_contrast(t_tensor, c_factor)
                s_tensor = TF.adjust_contrast(s_tensor, c_factor)
                t_tensor = TF.adjust_brightness(t_tensor, b_factor)
                s_tensor = TF.adjust_brightness(s_tensor, b_factor)

        t_tensor = TF.normalize(t_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        s_tensor = TF.normalize(s_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        return t_tensor, s_tensor
