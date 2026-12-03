import logging
import os
import platform
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from configs.schema import KDConfig
from data.dual_transforms import PairedDualResTransform
from data.ram_cache import DualRAMImageCache, decode_image_opencv_pair, load_or_create_disk_cached_pair
from data.splitter import CLASS_NAMES, WasteDataSplitter

logger = logging.getLogger(__name__)


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def resolve_dataloader_workers(requested_workers: int, cache_mode: str) -> int:
    if requested_workers >= 0:
        return int(requested_workers)
    if platform.system().lower() == "windows":
        return 0
    cpu_cnt = os.cpu_count() or 4
    if cache_mode == "ram":
        return min(4, max(2, cpu_cnt // 4))
    return min(8, max(2, cpu_cnt // 2))


class DualResolutionDataset(Dataset):
    """Returns synchronized (image_teacher_384, image_student_124, target) tuples."""

    def __init__(
        self,
        rows: List[Dict[str, Any]],
        dataset_path: Path,
        transform: PairedDualResTransform,
        teacher_size: int = 384,
        student_size: int = 124,
        cache_mode: str = "ram",
        image_cache_dir: str = "/marimo/.cache/tricascade_kd_images",
        shared_ram_cache: Optional[DualRAMImageCache] = None,
    ) -> None:
        self.rows = rows
        self.dataset_path = dataset_path
        self.transform = transform
        self.teacher_size = int(teacher_size)
        self.student_size = int(student_size)
        self.cache_mode = cache_mode
        self.image_cache_dir = image_cache_dir
        self.shared_ram_cache = shared_ram_cache

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.rows[idx]
        rel_path = row["relative_path"]
        label = int(row["label"])

        pair = None
        if self.cache_mode == "ram" and self.shared_ram_cache is not None:
            pair = self.shared_ram_cache.get(rel_path)

        if pair is None:
            abs_path = str(self.dataset_path / rel_path)
            if self.cache_mode == "disk":
                pair = load_or_create_disk_cached_pair(
                    abs_path=abs_path,
                    relative_path=rel_path,
                    teacher_size=self.teacher_size,
                    student_size=self.student_size,
                    cache_root=self.image_cache_dir,
                )
            else:
                pair = decode_image_opencv_pair(
                    abs_path=abs_path,
                    teacher_size=self.teacher_size,
                    student_size=self.student_size,
                )

        img_t, img_s = self.transform(pair[0], pair[1])
        return {
            "image_name": rel_path,
            "image_teacher": img_t,
            "image_student": img_s,
            "target": label,
        }


class DualWasteDataLoader:
    """Manages bit-exact 10-Fold splits and dual-resolution PyTorch DataLoaders for one fold."""

    def __init__(
        self,
        cfg: KDConfig,
        fold_index: int,
        shared_ram_cache: Optional[DualRAMImageCache] = None,
    ) -> None:
        self.cfg = cfg
        self.fold_index = int(fold_index)
        self.dataset_path = Path(cfg.dataset_splitter.dataset_path).resolve()
        self.dataloader_workers = resolve_dataloader_workers(cfg.dataloader_workers, cfg.cache_mode)

        splitter = WasteDataSplitter(cfg.dataset_splitter)
        train_rows, val_rows, test_rows = splitter.get_split(self.fold_index)
        self.splits = {"train": train_rows, "val": val_rows, "test": test_rows}

        self.transforms = {
            "train": PairedDualResTransform(is_train=True),
            "val": PairedDualResTransform(is_train=False),
            "test": PairedDualResTransform(is_train=False),
        }

        if cfg.cache_mode == "ram":
            self.shared_ram_cache = shared_ram_cache or DualRAMImageCache(
                dataset_path=str(self.dataset_path),
                teacher_size=cfg.teacher.image_size,
                student_size=cfg.student.image_size,
            )
            all_paths = [r["relative_path"] for rows in self.splits.values() for r in rows]
            self.shared_ram_cache.preload(all_paths)
        else:
            self.shared_ram_cache = None

        logger.info(
            f"DualWasteDataLoader fold_{self.fold_index:02d} | "
            f"Teacher={cfg.teacher.image_size}x{cfg.teacher.image_size}, "
            f"Student={cfg.student.image_size}x{cfg.student.image_size}, "
            f"Classes={len(CLASS_NAMES)}, "
            f"train={len(train_rows):,}, val={len(val_rows):,}, test={len(test_rows):,}"
        )

    def get_dataloader(self, split: str, shuffle: bool = False, drop_last: bool = False) -> DataLoader:
        if split not in self.splits:
            raise ValueError(f"Unknown split='{split}'")

        dataset = DualResolutionDataset(
            rows=self.splits[split],
            dataset_path=self.dataset_path,
            transform=self.transforms[split],
            teacher_size=self.cfg.teacher.image_size,
            student_size=self.cfg.student.image_size,
            cache_mode=self.cfg.cache_mode,
            image_cache_dir=self.cfg.image_cache_dir,
            shared_ram_cache=self.shared_ram_cache,
        )
        generator = torch.Generator()
        generator.manual_seed(self.cfg.seed + self.fold_index)

        kwargs: Dict[str, Any] = {
            "dataset": dataset,
            "batch_size": self.cfg.batch_size,
            "shuffle": shuffle,
            "drop_last": drop_last,
            "num_workers": self.dataloader_workers,
            "worker_init_fn": _seed_worker,
            "generator": generator,
            "pin_memory": torch.cuda.is_available(),
            "persistent_workers": self.dataloader_workers > 0,
        }
        if self.dataloader_workers > 0 and self.cfg.prefetch_factor is not None:
            kwargs["prefetch_factor"] = self.cfg.prefetch_factor
        return DataLoader(**kwargs)
