import concurrent.futures
import logging
import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)


def decode_image_opencv_pair(
    abs_path: str,
    teacher_size: int = 384,
    student_size: int = 124,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Decode raw image ONCE via OpenCV (cv2.imdecode + BGR2RGB) and directly Squash-resize
    to both teacher_size (384) and student_size (124) with cv2.INTER_LINEAR.

    Directly resizing both from the original decoded RGB array ensures bit-exact parity
    with both standalone Teacher (384) and standalone Student (124) training/evaluation.
    """
    raw = np.fromfile(abs_path, dtype=np.uint8)
    if raw.size == 0:
        raise ValueError(f"Empty image file: '{abs_path}'")

    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None or bgr.ndim != 3:
        raise ValueError(f"OpenCV failed to decode image: '{abs_path}'")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    if rgb.shape[0] != teacher_size or rgb.shape[1] != teacher_size:
        img_t = cv2.resize(rgb, (teacher_size, teacher_size), interpolation=cv2.INTER_LINEAR)
    else:
        img_t = rgb

    if rgb.shape[0] != student_size or rgb.shape[1] != student_size:
        img_s = cv2.resize(rgb, (student_size, student_size), interpolation=cv2.INTER_LINEAR)
    else:
        img_s = rgb

    return np.ascontiguousarray(img_t, dtype=np.uint8), np.ascontiguousarray(img_s, dtype=np.uint8)


def _disk_cache_path(cache_root: str, teacher_size: int, student_size: int, relative_path: str) -> Path:
    stem_rel = Path(relative_path).with_suffix(".pkl")
    return Path(cache_root) / f"opencv_dual_t{teacher_size}_s{student_size}" / stem_rel


def load_or_create_disk_cached_pair(
    abs_path: str,
    relative_path: str,
    teacher_size: int,
    student_size: int,
    cache_root: str,
) -> Tuple[np.ndarray, np.ndarray]:
    cpath = _disk_cache_path(cache_root, teacher_size, student_size, relative_path)
    if cpath.is_file():
        try:
            with cpath.open("rb") as f:
                payload = pickle.load(f)
            arr_t = payload.get("teacher")
            arr_s = payload.get("student")
            if (
                isinstance(arr_t, np.ndarray)
                and isinstance(arr_s, np.ndarray)
                and arr_t.shape == (teacher_size, teacher_size, 3)
                and arr_s.shape == (student_size, student_size, 3)
                and arr_t.dtype == np.uint8
                and arr_s.dtype == np.uint8
            ):
                return arr_t, arr_s
        except Exception as exc:
            logger.warning(f"Corrupt dual disk cache '{cpath}', regenerating: {exc}")

    arr_t, arr_s = decode_image_opencv_pair(abs_path, teacher_size=teacher_size, student_size=student_size)
    cpath.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cpath.with_name(f"{cpath.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("wb") as f:
            pickle.dump({"teacher": arr_t, "student": arr_s}, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, cpath)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return arr_t, arr_s


class DualRAMImageCache:
    """
    Preload all dataset images once into system RAM as paired uint8 RGB arrays:
      (teacher_size x teacher_size x 3, student_size x student_size x 3)
    Shared read-only across all 10 CV folds (zero redundant disk I/O).
    """

    def __init__(self, dataset_path: str, teacher_size: int = 384, student_size: int = 124) -> None:
        self.dataset_path = Path(dataset_path).resolve()
        self.teacher_size = int(teacher_size)
        self.student_size = int(student_size)
        self._cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return len(self._cache)

    def get(self, relative_path: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        return self._cache.get(relative_path)

    def preload(self, relative_paths: List[str], max_workers: Optional[int] = None) -> None:
        missing = sorted({p for p in relative_paths if p not in self._cache})
        if not missing:
            return

        workers = max_workers or min(16, max(4, (os.cpu_count() or 4) * 2))
        logger.info(
            f"Preloading {len(missing):,} dual-res images "
            f"(Teacher {self.teacher_size}x{self.teacher_size} + Student {self.student_size}x{self.student_size} uint8 RGB) "
            f"into shared RAM cache using {workers} threads..."
        )

        def _load_one(rel_path: str) -> Tuple[str, Tuple[np.ndarray, np.ndarray]]:
            abs_path = str(self.dataset_path / rel_path)
            return rel_path, decode_image_opencv_pair(
                abs_path,
                teacher_size=self.teacher_size,
                student_size=self.student_size,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_load_one, rp) for rp in missing]
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Preloading Dual RAM cache"):
                rel_path, pair = future.result()
                self._cache[rel_path] = pair

        total_bytes = sum(a.nbytes + b.nbytes for a, b in self._cache.values())
        logger.info(
            f"DualRAMImageCache ready: {len(self._cache):,} image pairs "
            f"({total_bytes / (1024 ** 3):.2f} GB in RAM)."
        )
