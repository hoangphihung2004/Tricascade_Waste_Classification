import csv
import hashlib
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold

from configs.schema import SplitterConfig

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
    """Deterministic SHA-256 hash identical to teacher_ldam WasteDataSplitter."""
    hasher = hashlib.sha256()
    for row in sorted(rows, key=lambda r: (r["split"], r["relative_path"])):
        line = f"{row['split']}|{row['label']}|{row['relative_path']}\n"
        hasher.update(line.encode("utf-8"))
    return hasher.hexdigest()


class WasteDataSplitter:
    """
    Bit-exact Stratified 10-Fold CV splitter matching teacher_ldam (0% data leakage).

    Protocol:
      - Outer: StratifiedKFold(n_splits=10, shuffle=True, random_state=seed).
      - Inner: Per-class RandomState(seed + 10000 + fold_index * 100 + label) with
        val_ratio_of_dev = 1/9 -> exact 80:10:10 per fold.
    """

    def __init__(self, config: SplitterConfig) -> None:
        self.config = config
        self.dataset_path = Path(config.dataset_path).resolve()
        self.seed = int(config.seed)
        self.evaluation_mode = config.evaluation_mode
        self.num_folds = int(config.num_folds)
        self.val_ratio_of_dev = float(config.val_ratio_of_dev)
        self.use_existing_splits = bool(config.use_existing_splits)
        self.save_results = bool(config.save_results)

        if not self.dataset_path.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: '{self.dataset_path}'")

    def scan_dataset(self) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        missing_classes: List[str] = []

        for label, class_name in enumerate(CLASS_NAMES):
            class_dir = self.dataset_path / class_name
            if not class_dir.is_dir():
                missing_classes.append(class_name)
                continue
            class_files = sorted(
                (p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTENSIONS),
                key=lambda p: p.name,
            )
            for fp in class_files:
                records.append(
                    {
                        "relative_path": f"{class_name}/{fp.name}",
                        "label": label,
                        "class_name": class_name,
                    }
                )

        if missing_classes:
            raise FileNotFoundError(f"Missing class folders under '{self.dataset_path}': {missing_classes[:5]}")
        if not records:
            raise ValueError(f"No valid image files found under '{self.dataset_path}'.")

        records.sort(key=lambda r: r["relative_path"])
        return records

    def _split_dev_stratified(
        self,
        dev_records: List[Dict[str, Any]],
        fold_index: int,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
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
                raise ValueError(f"Invalid val_count={val_count} for class '{LABEL_TO_CLASS[label]}'")

            val_records.extend(shuffled[:val_count])
            train_records.extend(shuffled[val_count:])

        train_records.sort(key=lambda r: r["relative_path"])
        val_records.sort(key=lambda r: r["relative_path"])
        return train_records, val_records

    def build_all_cv_folds(
        self,
        records: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[int, Dict[str, List[Dict[str, Any]]]]:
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
        all_test_paths: List[str] = []
        for fold_idx, split_map in folds.items():
            train_p = {r["relative_path"] for r in split_map["train"]}
            val_p = {r["relative_path"] for r in split_map["val"]}
            test_p = {r["relative_path"] for r in split_map["test"]}

            assert len(train_p) == len(split_map["train"]), f"Duplicate in train fold {fold_idx}"
            assert len(val_p) == len(split_map["val"]), f"Duplicate in val fold {fold_idx}"
            assert len(test_p) == len(split_map["test"]), f"Duplicate in test fold {fold_idx}"
            assert train_p.isdisjoint(val_p), f"Train/Val leakage in fold {fold_idx}"
            assert train_p.isdisjoint(test_p), f"Train/Test leakage in fold {fold_idx}"
            assert val_p.isdisjoint(test_p), f"Val/Test leakage in fold {fold_idx}"
            assert len(train_p) + len(val_p) + len(test_p) == total_expected

            for sname in ("train", "val", "test"):
                assert len({r["label"] for r in split_map[sname]}) == len(CLASS_NAMES)
            all_test_paths.extend(test_p)

        assert len(all_test_paths) == total_expected
        assert len(set(all_test_paths)) == total_expected

    @staticmethod
    def _write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def _read_csv(path: Path) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows.append(
                    {
                        "relative_path": row["relative_path"],
                        "label": int(row["label"]),
                        "class_name": row["class_name"],
                        "split": row["split"],
                    }
                )
        return rows

    def get_fold_dir(self, fold_index: int) -> Path:
        return self.dataset_path / "splits" / f"cv_{self.num_folds}fold" / f"fold_{fold_index:02d}"

    def _export_all_cv_folds(self, folds: Dict[int, Dict[str, List[Dict[str, Any]]]]) -> None:
        cv_root = self.dataset_path / "splits" / f"cv_{self.num_folds}fold"
        cv_root.mkdir(parents=True, exist_ok=True)
        for fold_idx, split_map in sorted(folds.items()):
            fold_dir = cv_root / f"fold_{fold_idx:02d}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            all_rows: List[Dict[str, Any]] = []
            counts: Dict[str, int] = {}
            for sname in ("train", "val", "test"):
                self._write_csv(split_map[sname], fold_dir / f"{sname}.csv")
                all_rows.extend(split_map[sname])
                counts[sname] = len(split_map[sname])
            summary = {
                "fold_index": fold_idx,
                "num_folds": self.num_folds,
                "seed": self.seed,
                "val_ratio_of_dev": self.val_ratio_of_dev,
                "counts": counts,
                "split_hash": compute_split_hash(all_rows),
            }
            with (fold_dir / "summary.json").open("w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)

    def get_split(self, fold_index: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        fold_dir = self.get_fold_dir(fold_index)
        csv_paths = [fold_dir / f"{s}.csv" for s in ("train", "val", "test")]
        if self.use_existing_splits and all(p.is_file() for p in csv_paths):
            train_rows = self._read_csv(csv_paths[0])
            val_rows = self._read_csv(csv_paths[1])
            test_rows = self._read_csv(csv_paths[2])
            # Verify zero overlap
            t_set = {r["relative_path"] for r in train_rows}
            v_set = {r["relative_path"] for r in val_rows}
            te_set = {r["relative_path"] for r in test_rows}
            assert t_set.isdisjoint(v_set) and t_set.isdisjoint(te_set) and v_set.isdisjoint(te_set), (
                f"Data leakage detected in existing split CSVs at '{fold_dir}'"
            )
            f_hash = compute_split_hash(train_rows + val_rows + test_rows)
            summary_path = fold_dir / "summary.json"
            if summary_path.is_file():
                with summary_path.open("r", encoding="utf-8") as f:
                    meta = json.load(f)
                expected_hash = meta.get("split_hash")
                if expected_hash and expected_hash != f_hash:
                    raise RuntimeError(
                        f"Split hash mismatch in fold_{fold_index:02d}: "
                        f"expected {expected_hash}, got {f_hash}"
                    )
            logger.info(
                f"Loaded verified existing split fold_{fold_index:02d} "
                f"(train={len(train_rows):,}, val={len(val_rows):,}, test={len(test_rows):,}, "
                f"sha256={f_hash[:12]}...)"
            )
            return train_rows, val_rows, test_rows

        folds = self.build_all_cv_folds()
        if self.save_results:
            self._export_all_cv_folds(folds)
        split_map = folds[fold_index]
        f_hash = compute_split_hash(split_map["train"] + split_map["val"] + split_map["test"])
        logger.info(
            f"Generated deterministic split fold_{fold_index:02d} "
            f"(train={len(split_map['train']):,}, val={len(split_map['val']):,}, "
            f"test={len(split_map['test']):,}, sha256={f_hash[:12]}...)"
        )
        return split_map["train"], split_map["val"], split_map["test"]
