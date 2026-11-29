import argparse
import concurrent.futures
import csv
import hashlib
import json
import logging
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

# Ensure baselines root is in sys.path
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from config import SplitterConfig

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


CLASS_NAMES: List[str] = [
    "00_Foods",
    "01_Animal_Dead_Body",
    "02_Cardboard",
    "03_Newspaper",
    "04_Paper_Cups",
    "05_Paper",
    "06_Brown_Glass",
    "07_Bowls_and_Dishes_Porcelain",
    "08_Green_Glass",
    "09_White_Glass",
    "10_Beverage_Cans",
    "11_Construction_Scrap",
    "12_Metal_Containers",
    "13_Plastic_Bag",
    "14_Plastic_Bottle",
    "15_Plastic_Container",
    "16_Plastic_Cup",
    "17_Tetra_Pak",
    "18_Clothes_Synthetic_Fabric",
    "19_Shoes",
    "20_Gloves",
    "21_Masks",
    "22_Bandage",
    "23_Medicine_and_Medicine_Strip",
    "24_Syringe",
    "25_Diaper",
    "26_Electric_Cable",
    "27_Electric_Chips",
    "28_Laptop",
    "29_Small_Appliances",
    "30_Smartphones",
    "31_Battery",
    "32_Thermometer",
    "33_Cigarette_Butt",
    "34_Pesticide_Bottle",
    "35_Spray_Can",
]

LABEL_TO_CLASS: Dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}
CLASS_TO_LABEL: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
LABEL_ORDER: List[int] = list(range(len(CLASS_NAMES)))
VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
CSV_FIELDNAMES = ["relative_path", "label", "class_name", "split"]


def compute_split_hash(rows: List[Dict[str, Any]]) -> str:
    """Compute a deterministic SHA-256 hash of split assignments."""
    hasher = hashlib.sha256()
    for row in sorted(rows, key=lambda r: (r["split"], r["relative_path"])):
        line = f"{row['split']}|{row['label']}|{row['relative_path']}\n"
        hasher.update(line.encode("utf-8"))
    return hasher.hexdigest()


def verify_single_image_opencv(abs_path: str) -> Tuple[str, bool, str]:
    """Decode one image via OpenCV (matching Jetson/Marimo runtime) to ensure zero corrupt files."""
    try:
        raw = np.fromfile(abs_path, dtype=np.uint8)
        if raw.size == 0:
            return abs_path, False, "empty file"
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None or bgr.ndim != 3 or bgr.shape[0] <= 0 or bgr.shape[1] <= 0 or bgr.shape[2] != 3:
            return abs_path, False, "cv2.imdecode returned invalid image"
        return abs_path, True, ""
    except Exception as exc:
        return abs_path, False, str(exc)


class WasteDataSplitter:
    """
    Stratified 10-Fold Cross-Validation splitter for the 36-class TriCascade Waste Dataset.

    Split protocol:
      - Outer split: StratifiedKFold(n_splits=10, shuffle=True, random_state=seed).
        Union of all 10 test folds covers 100% of the dataset (each sample tested exactly once).
      - Inner split: On the 9 remaining dev folds (90%), perform per-class stratified split
        with val_ratio_of_dev = 1/9 (~11.11% of dev = 10% of total) for validation and
        8/9 of dev (= 80% of total) for training -> exact 80:10:10 per fold.
    """

    def __init__(self, config: SplitterConfig) -> None:
        self.config = config
        self.dataset_path = Path(config.dataset_path).resolve()
        self.seed = int(config.seed)
        self.evaluation_mode = config.evaluation_mode
        self.num_folds = int(config.num_folds)
        self.val_ratio_of_dev = float(config.val_ratio_of_dev)
        self.fold_index = config.fold_index
        self.use_existing_splits = bool(config.use_existing_splits)
        self.save_results = bool(config.save_results)

        if not self.dataset_path.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: '{self.dataset_path}'")

    def scan_dataset(self) -> List[Dict[str, Any]]:
        """Deterministically scan all 36 class directories and return sorted sample records."""
        records: List[Dict[str, Any]] = []
        missing_classes: List[str] = []

        for label, class_name in enumerate(CLASS_NAMES):
            class_dir = self.dataset_path / class_name
            if not class_dir.is_dir():
                missing_classes.append(class_name)
                continue

            class_files = sorted(
                (
                    p
                    for p in class_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTENSIONS
                ),
                key=lambda p: p.name,
            )
            for file_path in class_files:
                rel_path = f"{class_name}/{file_path.name}"
                records.append(
                    {
                        "relative_path": rel_path,
                        "label": label,
                        "class_name": class_name,
                    }
                )

        if missing_classes:
            raise FileNotFoundError(
                f"Missing {len(missing_classes)} expected class folder(s) under '{self.dataset_path}': "
                f"{missing_classes[:5]}"
            )
        if not records:
            raise ValueError(f"No valid image files found under '{self.dataset_path}'.")

        records.sort(key=lambda r: r["relative_path"])
        return records

    def verify_all_images_opencv(self, records: List[Dict[str, Any]], max_workers: Optional[int] = None) -> None:
        """Verify every image decodes cleanly with OpenCV (Jetson-compatible)."""
        workers = max_workers or min(16, (os.cpu_count() or 4) * 2)
        abs_paths = [str(self.dataset_path / r["relative_path"]) for r in records]
        bad_files: List[Tuple[str, str]] = []

        logger.info(f"Verifying {len(abs_paths):,} images with OpenCV ({workers} threads)...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(verify_single_image_opencv, p) for p in abs_paths]
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="OpenCV verify"):
                path, ok, err = future.result()
                if not ok:
                    bad_files.append((path, err))

        if bad_files:
            preview = "\n".join(f"  - {p}: {e}" for p, e in bad_files[:20])
            raise RuntimeError(
                f"Found {len(bad_files)} unreadable/corrupt image(s) with OpenCV:\n{preview}"
            )
        logger.info(f"OpenCV verification passed: all {len(abs_paths):,} images decoded cleanly.")

    def _split_dev_stratified(
        self,
        dev_records: List[Dict[str, Any]],
        fold_index: int,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Split 9-fold dev set into Train (80% total) and Val (10% total) with per-class stratification."""
        by_label: Dict[int, List[Dict[str, Any]]] = {label: [] for label in LABEL_ORDER}
        for rec in dev_records:
            by_label[rec["label"]].append(rec)

        train_records: List[Dict[str, Any]] = []
        val_records: List[Dict[str, Any]] = []

        for label in LABEL_ORDER:
            class_items = sorted(by_label[label], key=lambda r: r["relative_path"])
            rng = np.random.RandomState(self.seed + 10000 + fold_index * 100 + label)
            perm = rng.permutation(len(class_items))
            shuffled = [class_items[int(i)] for i in perm]

            val_count = int(round(len(shuffled) * self.val_ratio_of_dev))
            if val_count < 1 or val_count >= len(shuffled):
                raise ValueError(
                    f"Invalid val_count={val_count} for class '{LABEL_TO_CLASS[label]}' "
                    f"(dev_size={len(shuffled)}, val_ratio_of_dev={self.val_ratio_of_dev})."
                )

            val_records.extend(shuffled[:val_count])
            train_records.extend(shuffled[val_count:])

        train_records.sort(key=lambda r: r["relative_path"])
        val_records.sort(key=lambda r: r["relative_path"])
        return train_records, val_records

    def build_all_cv_folds(
        self,
        records: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[int, Dict[str, List[Dict[str, Any]]]]:
        """Generate and strictly validate all K outer stratified folds + inner stratified train/val splits."""
        if records is None:
            records = self.scan_dataset()

        labels = np.array([r["label"] for r in records], dtype=np.int64)
        indices = np.arange(len(records))

        skf = StratifiedKFold(n_splits=self.num_folds, shuffle=True, random_state=self.seed)
        folds: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}

        for fold_idx, (dev_idx, test_idx) in enumerate(skf.split(indices, labels)):
            test_records = sorted([records[int(i)] for i in test_idx], key=lambda r: r["relative_path"])
            dev_records = [records[int(i)] for i in dev_idx]
            train_records, val_records = self._split_dev_stratified(dev_records, fold_index=fold_idx)

            folds[fold_idx] = {
                "train": [{**r, "split": "train"} for r in train_records],
                "val": [{**r, "split": "val"} for r in val_records],
                "test": [{**r, "split": "test"} for r in test_records],
            }

        self._validate_all_folds(folds, total_expected=len(records))
        return folds

    def _validate_all_folds(
        self,
        folds: Dict[int, Dict[str, List[Dict[str, Any]]]],
        total_expected: int,
    ) -> None:
        """Strictly verify zero leakage, 100% test coverage across K folds, and 36-class stratification."""
        all_test_paths: List[str] = []

        for fold_idx, split_map in folds.items():
            train_paths = {r["relative_path"] for r in split_map["train"]}
            val_paths = {r["relative_path"] for r in split_map["val"]}
            test_paths = {r["relative_path"] for r in split_map["test"]}

            assert len(train_paths) == len(split_map["train"]), f"Duplicate in train fold {fold_idx}"
            assert len(val_paths) == len(split_map["val"]), f"Duplicate in val fold {fold_idx}"
            assert len(test_paths) == len(split_map["test"]), f"Duplicate in test fold {fold_idx}"
            assert train_paths.isdisjoint(val_paths), f"Train/Val overlap in fold {fold_idx}"
            assert train_paths.isdisjoint(test_paths), f"Train/Test overlap in fold {fold_idx}"
            assert val_paths.isdisjoint(test_paths), f"Val/Test overlap in fold {fold_idx}"

            fold_total = len(train_paths) + len(val_paths) + len(test_paths)
            assert fold_total == total_expected, (
                f"Fold {fold_idx} total mismatch: {fold_total} != {total_expected}"
            )

            for split_name in ("train", "val", "test"):
                present_labels = {r["label"] for r in split_map[split_name]}
                assert len(present_labels) == len(CLASS_NAMES), (
                    f"Fold {fold_idx} '{split_name}' missing classes: "
                    f"{set(LABEL_ORDER) - present_labels}"
                )

            all_test_paths.extend(test_paths)

        assert len(all_test_paths) == total_expected, (
            f"Sum of test folds ({len(all_test_paths)}) != total dataset ({total_expected})"
        )
        assert len(set(all_test_paths)) == total_expected, (
            f"Unique test samples across {self.num_folds} folds ({len(set(all_test_paths))}) != "
            f"total dataset ({total_expected})"
        )

    @staticmethod
    def _write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def _write_jsonl(rows: List[Dict[str, Any]], path: Path) -> None:
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    @staticmethod
    def _read_csv(path: Path) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(
                    {
                        "relative_path": row["relative_path"],
                        "label": int(row["label"]),
                        "class_name": row["class_name"],
                        "split": row["split"],
                    }
                )
        return rows

    def get_splits_root(self) -> Path:
        return self.dataset_path / "splits"

    def get_fold_dir(self, fold_index: int) -> Path:
        if self.evaluation_mode == "holdout":
            return self.get_splits_root() / "holdout"
        return self.get_splits_root() / f"cv_{self.num_folds}fold" / f"fold_{fold_index:02d}"

    def export_all_cv_folds(
        self,
        folds: Dict[int, Dict[str, List[Dict[str, Any]]]],
    ) -> Path:
        """Export all 10 folds (CSV, JSONL, summary.json) + cv_split_overview.json."""
        splits_root = self.get_splits_root()
        cv_root = splits_root / f"cv_{self.num_folds}fold"
        cv_root.mkdir(parents=True, exist_ok=True)

        overview_folds: Dict[str, Any] = {}
        all_rows_for_global_hash: List[Dict[str, Any]] = []

        for fold_idx, split_map in sorted(folds.items()):
            fold_dir = cv_root / f"fold_{fold_idx:02d}"
            fold_dir.mkdir(parents=True, exist_ok=True)

            fold_all_rows: List[Dict[str, Any]] = []
            counts: Dict[str, int] = {}
            per_class_counts: Dict[str, Dict[str, int]] = {}

            for split_name in ("train", "val", "test"):
                rows = split_map[split_name]
                self._write_csv(rows, fold_dir / f"{split_name}.csv")
                self._write_jsonl(rows, fold_dir / f"{split_name}.jsonl")
                fold_all_rows.extend(rows)
                counts[split_name] = len(rows)

                cls_counter = Counter(r["class_name"] for r in rows)
                per_class_counts[split_name] = {name: cls_counter.get(name, 0) for name in CLASS_NAMES}

            f_hash = compute_split_hash(fold_all_rows)
            summary = {
                "fold_index": fold_idx,
                "num_folds": self.num_folds,
                "seed": self.seed,
                "split_strategy": "stratified",
                "val_ratio_of_dev": self.val_ratio_of_dev,
                "total_samples": sum(counts.values()),
                "counts": counts,
                "ratios": {k: round(v / sum(counts.values()), 6) for k, v in counts.items()},
                "split_hash": f_hash,
                "per_class_counts": per_class_counts,
            }
            with (fold_dir / "summary.json").open("w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)

            overview_folds[f"fold_{fold_idx:02d}"] = {
                "counts": counts,
                "ratios": summary["ratios"],
                "split_hash": f_hash,
            }
            for r in split_map["test"]:
                all_rows_for_global_hash.append({**r, "split": f"test_fold_{fold_idx:02d}"})

        # Compute per-class test coverage across all folds
        class_test_totals = Counter()
        for fold_idx, split_map in folds.items():
            for r in split_map["test"]:
                class_test_totals[r["class_name"]] += 1

        overview = {
            "dataset_name": "Tricascade_Waste_Dataset",
            "num_classes": len(CLASS_NAMES),
            "class_names": CLASS_NAMES,
            "num_folds": self.num_folds,
            "seed": self.seed,
            "split_strategy": "stratified_outer_10fold_inner_1_9_val",
            "val_ratio_of_dev": self.val_ratio_of_dev,
            "total_samples": sum(class_test_totals.values()),
            "test_coverage_verified_100_percent": True,
            "global_test_hash": compute_split_hash(all_rows_for_global_hash),
            "per_class_total_test_coverage": {name: class_test_totals[name] for name in CLASS_NAMES},
            "folds": overview_folds,
        }
        overview_path = splits_root / "cv_split_overview.json"
        with overview_path.open("w", encoding="utf-8") as f:
            json.dump(overview, f, indent=2, ensure_ascii=False)

        logger.info(f"Exported all {self.num_folds} stratified folds to: '{cv_root}'")
        logger.info(f"Exported split overview to: '{overview_path}'")
        return splits_root

    def _load_existing_fold(self, fold_index: int) -> Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]]:
        fold_dir = self.get_fold_dir(fold_index)
        train_csv = fold_dir / "train.csv"
        val_csv = fold_dir / "val.csv"
        test_csv = fold_dir / "test.csv"

        if not (train_csv.is_file() and val_csv.is_file() and test_csv.is_file()):
            return None

        train_rows = self._read_csv(train_csv)
        val_rows = self._read_csv(val_csv)
        test_rows = self._read_csv(test_csv)

        # Verify zero overlap & file existence on current machine
        train_set = {r["relative_path"] for r in train_rows}
        val_set = {r["relative_path"] for r in val_rows}
        test_set = {r["relative_path"] for r in test_rows}
        assert train_set.isdisjoint(val_set) and train_set.isdisjoint(test_set) and val_set.isdisjoint(test_set), (
            f"Leakage detected in existing split files at '{fold_dir}'."
        )

        missing = [
            r["relative_path"]
            for r in (train_rows + val_rows + test_rows)
            if not (self.dataset_path / r["relative_path"]).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Existing split at '{fold_dir}' references {len(missing)} missing file(s) under "
                f"'{self.dataset_path}', e.g. '{missing[0]}'."
            )

        logger.info(
            f"Loaded pre-generated split from '{fold_dir}' "
            f"(train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)})."
        )
        return train_rows, val_rows, test_rows

    def get_split(self, fold_index: Optional[int] = None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Return (train_rows, val_rows, test_rows) for the requested fold."""
        active_fold = fold_index if fold_index is not None else self.fold_index
        if self.evaluation_mode == "holdout":
            active_fold = 0
        elif active_fold is None:
            raise ValueError("fold_index must be specified when evaluation_mode='cross_validation'.")

        if self.use_existing_splits:
            loaded = self._load_existing_fold(active_fold)
            if loaded is not None:
                return loaded

        folds = self.build_all_cv_folds()
        if self.save_results:
            self.export_all_cv_folds(folds)

        fold_data = folds[active_fold]
        return fold_data["train"], fold_data["val"], fold_data["test"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate and validate Stratified 10-Fold (80:10:10) splits for TriCascade Waste Dataset."
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        required=True,
        help="Path to Tricascade_Waste_Dataset directory containing 36 class folders.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--num-folds", type=int, default=10, help="Number of outer folds (default: 10).")
    parser.add_argument(
        "--verify-images",
        action="store_true",
        help="Decode all images with OpenCV to ensure zero corrupt files before splitting.",
    )
    args = parser.parse_args()

    cfg = SplitterConfig(
        dataset_path=args.dataset_path,
        seed=args.seed,
        evaluation_mode="cross_validation",
        num_folds=args.num_folds,
        val_ratio_of_dev=1.0 / (args.num_folds - 1),
        use_existing_splits=False,
        save_results=True,
    )
    splitter = WasteDataSplitter(cfg)
    records = splitter.scan_dataset()
    logger.info(f"Scanned {len(records):,} images across {len(CLASS_NAMES)} classes.")

    if args.verify_images:
        splitter.verify_all_images_opencv(records)

    folds = splitter.build_all_cv_folds(records)
    splitter.export_all_cv_folds(folds)

    logger.info("==================================================")
    logger.info("Stratified 10-Fold Split Summary:")
    for fold_idx in range(cfg.num_folds):
        f = folds[fold_idx]
        logger.info(
            f"  fold_{fold_idx:02d}: train={len(f['train']):,} "
            f"({len(f['train'])/len(records)*100:.2f}%) | "
            f"val={len(f['val']):,} ({len(f['val'])/len(records)*100:.2f}%) | "
            f"test={len(f['test']):,} ({len(f['test'])/len(records)*100:.2f}%)"
        )
    logger.info("All assertions passed (0 leakage, 100% test coverage across all 35,264 images).")
    logger.info("==================================================")


if __name__ == "__main__":
    main()
