import concurrent.futures
import logging
import os
import pickle
import platform
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from config import DEFAULT_IMAGE_CACHE_ROOT, VALID_CACHE_MODES, SplitterConfig
from dataset.data_split import CLASS_NAMES, WasteDataSplitter
from transforms import ImageTransform

logger = logging.getLogger(__name__)


def decode_image_opencv(abs_path: str, image_size: int = 224) -> np.ndarray:
    """
    Decode and resize an image using OpenCV (cv2.imdecode + BGR2RGB + cv2.INTER_LINEAR).

    Returns:
        np.ndarray of shape (image_size, image_size, 3) with dtype uint8 in RGB order.
    """
    raw = np.fromfile(abs_path, dtype=np.uint8)
    if raw.size == 0:
        raise ValueError(f"Empty image file: '{abs_path}'")

    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None or bgr.ndim != 3:
        raise ValueError(f"OpenCV failed to decode image: '{abs_path}'")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[0] != image_size or rgb.shape[1] != image_size:
        rgb = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)

    return np.ascontiguousarray(rgb, dtype=np.uint8)


def _disk_cache_path(cache_root: str, image_size: int, relative_path: str) -> Path:
    stem_rel = Path(relative_path).with_suffix(".pkl")
    return Path(cache_root) / f"opencv_rgb_{image_size}" / stem_rel


def _load_or_create_disk_cached_image(
    abs_path: str,
    relative_path: str,
    image_size: int,
    cache_root: str,
) -> np.ndarray:
    cpath = _disk_cache_path(cache_root, image_size, relative_path)
    if cpath.is_file():
        try:
            with cpath.open("rb") as f:
                payload = pickle.load(f)
            arr = payload.get("image")
            if isinstance(arr, np.ndarray) and arr.shape == (image_size, image_size, 3) and arr.dtype == np.uint8:
                return arr
        except Exception as exc:
            logger.warning(f"Corrupt disk cache '{cpath}', regenerating: {exc}")

    arr = decode_image_opencv(abs_path, image_size=image_size)
    cpath.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cpath.with_name(f"{cpath.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("wb") as f:
            pickle.dump({"image": arr, "relative_path": relative_path, "image_size": image_size}, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, cpath)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return arr


class SharedRAMImageCache:
    """
    Preload all dataset images once into system RAM as uint8 [H, W, 3] RGB arrays
    and share the read-only cache across all CV folds (zero redundant disk I/O).
    """

    def __init__(self, dataset_path: str, image_size: int = 224) -> None:
        self.dataset_path = Path(dataset_path).resolve()
        self.image_size = int(image_size)
        self._cache: Dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self._cache)

    def __contains__(self, relative_path: str) -> bool:
        return relative_path in self._cache

    def get(self, relative_path: str) -> Optional[np.ndarray]:
        return self._cache.get(relative_path)

    def preload(self, relative_paths: List[str], max_workers: Optional[int] = None) -> None:
        missing = sorted({p for p in relative_paths if p not in self._cache})
        if not missing:
            return

        workers = max_workers or min(16, max(4, (os.cpu_count() or 4) * 2))
        logger.info(
            f"Preloading {len(missing):,} images ({self.image_size}x{self.image_size} uint8 RGB) "
            f"into shared RAM cache using {workers} threads..."
        )

        def _load_one(rel_path: str) -> Tuple[str, np.ndarray]:
            abs_path = str(self.dataset_path / rel_path)
            return rel_path, decode_image_opencv(abs_path, image_size=self.image_size)

        total_bytes = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_load_one, rp) for rp in missing]
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Preloading RAM cache"):
                rel_path, arr = future.result()
                self._cache[rel_path] = arr
                total_bytes += arr.nbytes

        total_gb = sum(a.nbytes for a in self._cache.values()) / (1024 ** 3)
        logger.info(
            f"Shared RAM cache ready: {len(self._cache):,} images | {total_gb:.2f} GB "
            f"(+{total_bytes / (1024 ** 2):.1f} MB newly loaded)."
        )


def _seed_worker(worker_id: int) -> None:
    """Ensure deterministic NumPy and Python RNG state inside each PyTorch DataLoader worker."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def resolve_dataloader_workers(requested_workers: int, cache_mode: str) -> int:
    """
    Resolve DataLoader num_workers matching U_FFIA27K_video exactly:
      -1 -> 0 if cpu <= 0; max_cpu // 2 if max_cpu == 2; else (max_cpu // 2) + 1.
    On Windows with cache_mode='ram', falls back to 0 to avoid pickling RAM cache under spawn.
    """
    is_windows = platform.system().lower() == "windows"
    if is_windows and cache_mode == "ram":
        if requested_workers > 0:
            logger.info("Windows spawn + RAM cache detected: setting DataLoader num_workers=0 to avoid pickling RAM cache.")
        return 0

    if requested_workers >= 0:
        return requested_workers

    max_cpu = os.cpu_count()
    if max_cpu is None or max_cpu <= 0:
        return 0
    if max_cpu == 2:
        return max_cpu // 2
    return (max_cpu // 2) + 1


class WasteImageDataset(Dataset):
    """PyTorch Dataset for 36-class TriCascade Waste images with OpenCV decoding and RAM/disk caching."""

    def __init__(
        self,
        rows: List[Dict[str, Any]],
        dataset_path: Path,
        transform: ImageTransform,
        image_size: int = 224,
        cache_mode: str = "ram",
        image_cache_dir: str = DEFAULT_IMAGE_CACHE_ROOT,
        shared_ram_cache: Optional[SharedRAMImageCache] = None,
    ) -> None:
        self.rows = rows
        self.dataset_path = dataset_path
        self.transform = transform
        self.image_size = int(image_size)
        self.cache_mode = cache_mode
        self.image_cache_dir = image_cache_dir
        self.shared_ram_cache = shared_ram_cache

        if self.cache_mode == "ram" and self.shared_ram_cache is not None:
            self.shared_ram_cache.preload([r["relative_path"] for r in self.rows])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        row = self.rows[index]
        rel_path = row["relative_path"]
        label = int(row["label"])

        image_rgb: Optional[np.ndarray] = None
        if self.cache_mode == "ram" and self.shared_ram_cache is not None:
            image_rgb = self.shared_ram_cache.get(rel_path)

        if image_rgb is None:
            abs_path = str(self.dataset_path / rel_path)
            if self.cache_mode == "disk":
                image_rgb = _load_or_create_disk_cached_image(
                    abs_path=abs_path,
                    relative_path=rel_path,
                    image_size=self.image_size,
                    cache_root=self.image_cache_dir,
                )
            else:
                image_rgb = decode_image_opencv(abs_path, image_size=self.image_size)

        tensor = self.transform(image_rgb)
        return {
            "image_name": rel_path,
            "image": tensor,
            "target": label,
        }


class WasteImageDataLoader:
    """Manages Stratified 10-Fold splits and PyTorch DataLoaders for one fold."""

    def __init__(
        self,
        batch_size: int = 64,
        dataloader_workers: int = -1,
        prefetch_factor: Optional[int] = None,
        cache_mode: str = "ram",
        image_cache_dir: str = DEFAULT_IMAGE_CACHE_ROOT,
        image_size: int = 224,
        seed: int = 42,
        splitter_config: Optional[SplitterConfig] = None,
        shared_ram_cache: Optional[SharedRAMImageCache] = None,
    ) -> None:
        if cache_mode not in VALID_CACHE_MODES:
            raise ValueError(f"Invalid cache_mode='{cache_mode}'. Expected one of {VALID_CACHE_MODES}.")

        self.batch_size = int(batch_size)
        self.cache_mode = cache_mode
        self.image_cache_dir = image_cache_dir
        self.image_size = int(image_size)
        self.seed = int(seed)
        self.dataloader_workers = resolve_dataloader_workers(dataloader_workers, cache_mode)
        self.prefetch_factor = prefetch_factor
        self.splitter_config = splitter_config or SplitterConfig()
        self.dataset_path = Path(self.splitter_config.dataset_path).resolve()

        self.splitter = WasteDataSplitter(self.splitter_config)
        train_rows, val_rows, test_rows = self.splitter.get_split(self.splitter_config.fold_index)
        self.splits = {
            "train": train_rows,
            "val": val_rows,
            "test": test_rows,
        }
        self.transforms = ImageTransform.get_transforms(image_size=self.image_size)

        if self.cache_mode == "ram":
            self.shared_ram_cache = shared_ram_cache or SharedRAMImageCache(
                dataset_path=str(self.dataset_path),
                image_size=self.image_size,
            )
            all_paths = [r["relative_path"] for rows in self.splits.values() for r in rows]
            preload_workers = self.dataloader_workers if self.dataloader_workers > 0 else 1
            self.shared_ram_cache.preload(all_paths, max_workers=preload_workers)
        else:
            self.shared_ram_cache = None

        logger.info("==================================================")
        logger.info("Initialized WasteImageDataLoader:")
        logger.info(f"  - Dataset Path:    {self.dataset_path}")
        logger.info(f"  - Num Classes:     {len(CLASS_NAMES)}")
        logger.info(f"  - Image Size:      {self.image_size}x{self.image_size} (OpenCV INTER_LINEAR)")
        logger.info(f"  - Cache Mode:      {self.cache_mode}")
        logger.info(f"  - Workers:         {self.dataloader_workers}")
        logger.info(f"  - Split Sizes:     train={len(train_rows):,}, val={len(val_rows):,}, test={len(test_rows):,}")
        logger.info("==================================================")

    def get_dataloader(self, split: str, shuffle: bool = False, drop_last: bool = False) -> DataLoader:
        if split not in self.splits:
            raise ValueError(f"Unknown split='{split}'. Expected one of {list(self.splits.keys())}.")

        dataset = WasteImageDataset(
            rows=self.splits[split],
            dataset_path=self.dataset_path,
            transform=self.transforms[split],
            image_size=self.image_size,
            cache_mode=self.cache_mode,
            image_cache_dir=self.image_cache_dir,
            shared_ram_cache=self.shared_ram_cache,
        )

        generator = torch.Generator()
        generator.manual_seed(self.seed)

        kwargs: Dict[str, Any] = {
            "dataset": dataset,
            "batch_size": self.batch_size,
            "shuffle": shuffle,
            "drop_last": drop_last,
            "num_workers": self.dataloader_workers,
            "worker_init_fn": _seed_worker,
            "generator": generator,
            "pin_memory": torch.cuda.is_available(),
            "persistent_workers": self.dataloader_workers > 0,
        }
        if self.dataloader_workers > 0 and self.prefetch_factor is not None:
            kwargs["prefetch_factor"] = self.prefetch_factor

        return DataLoader(**kwargs)
