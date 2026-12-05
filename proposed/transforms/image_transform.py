from typing import Dict

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class EnsureOpenCVRGBSize:
    """
    Ensure input is an HWC uint8 RGB numpy array of size (image_size, image_size).
    If resize is ever needed, uses OpenCV INTER_LINEAR to match Jetson deployment exactly.
    """

    def __init__(self, image_size: int = 224) -> None:
        self.image_size = int(image_size)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        if not isinstance(image, np.ndarray):
            raise TypeError(f"Expected np.ndarray uint8 RGB image, got {type(image)}")
        if image.ndim != 3:
            raise ValueError(f"Expected 3D image array, got shape={image.shape}")

        if image.shape[-1] != 3 and image.shape[0] == 3:
            image = np.ascontiguousarray(image.transpose(1, 2, 0))
        elif image.shape[-1] != 3:
            raise ValueError(f"Expected 3 RGB channels, got shape={image.shape}")

        if image.shape[0] != self.image_size or image.shape[1] != self.image_size:
            image = cv2.resize(
                image,
                (self.image_size, self.image_size),
                interpolation=cv2.INTER_LINEAR,
            )

        if image.dtype != np.uint8:
            image = image.astype(np.uint8)
        return image


class ImageTransform:
    """
    Standardized torchvision.transforms.Compose pipeline for 36-class waste images.

    Input:  np.ndarray [H, W, 3] uint8 RGB (decoded & resized via OpenCV INTER_LINEAR).
    Output: torch.Tensor [3, H, W] float32 normalized with ImageNet statistics.

    Train augmentations avoid hue shifts to preserve color distinction across
    06_Brown_Glass, 08_Green_Glass, and 09_White_Glass.
    Val/Test uses strictly ToTensor() + Normalize() with zero PIL resize mismatch,
    ensuring bit-exact preprocessing parity with NVIDIA Jetson OpenCV/TensorRT deployment.
    """

    def __init__(self, transform: transforms.Compose) -> None:
        self.transform = transform

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        return self.transform(image)

    @staticmethod
    def get_transforms(image_size: int = 224) -> Dict[str, "ImageTransform"]:
        train_compose = transforms.Compose(
            [
                EnsureOpenCVRGBSize(image_size=image_size),
                transforms.ToTensor(),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

        eval_compose = transforms.Compose(
            [
                EnsureOpenCVRGBSize(image_size=image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

        return {
            "train": ImageTransform(train_compose),
            "val": ImageTransform(eval_compose),
            "test": ImageTransform(eval_compose),
        }
