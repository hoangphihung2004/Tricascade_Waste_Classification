import argparse
import csv
import json
import logging
import statistics
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

project_root = str(Path(__file__).resolve().parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _read_single_summary_row(summary_path: Path) -> Dict[str, str]:
    with summary_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Summary CSV is empty: '{summary_path}'")
    return rows[-1]


def _read_confusion_matrix_csv(cm_path: Path):
    with cm_path.open("r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = rows[0][1:]
    matrix = np.array([[int(v) for v in row[1:]] for row in rows[1:]], dtype=np.int64)
    return header, matrix


def aggregate_cv_summaries(model_dir: str, num_folds: int = 10) -> bool:
    """
    Aggregate fold_00 .. fold_{K-1} summary.csv and confusion_matrix_test.csv
    into cv_summary.csv, cv_summary.json, and oof_confusion_matrix_test.csv.

    Returns True if all K folds were present and aggregated, False otherwise.
    """
    output_dir = Path(model_dir)
    missing_folds = [
        fold_idx
        for fold_idx in range(num_folds)
        if not (output_dir / f"fold_{fold_idx:02d}" / "summary.csv").is_file()
    ]
    if missing_folds:
        logger.info(
            f"Skipping cv_summary aggregation for '{output_dir}': waiting for missing fold(s) {missing_folds}."
        )
        return False

    fold_rows: List[Dict[str, str]] = []
    for fold_idx in range(num_folds):
        summary_path = output_dir / f"fold_{fold_idx:02d}" / "summary.csv"
        row = _read_single_summary_row(summary_path)
        fold_rows.append({"fold": f"fold_{fold_idx:02d}", **row})

    metric_columns = [k for k in fold_rows[0].keys() if k != "fold"]
    numeric_columns = []
    for col in metric_columns:
        try:
            [float(row[col]) for row in fold_rows]
            numeric_columns.append(col)
        except (TypeError, ValueError):
            pass

    mean_row: Dict[str, str] = {"fold": "mean"}
    std_row: Dict[str, str] = {"fold": "std"}
    for col in metric_columns:
        if col in numeric_columns:
            vals = [float(row[col]) for row in fold_rows]
            mean_row[col] = f"{statistics.mean(vals):.6f}"
            std_row[col] = f"{statistics.stdev(vals) if len(vals) > 1 else 0.0:.6f}"
        else:
            mean_row[col] = ""
            std_row[col] = ""

    csv_path = output_dir / "cv_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["fold"] + metric_columns)
        writer.writeheader()
        writer.writerows(fold_rows)
        writer.writerow(mean_row)
        writer.writerow(std_row)

    json_path = output_dir / "cv_summary.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "num_folds": num_folds,
                "folds": fold_rows,
                "mean": mean_row,
                "std": std_row,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    logger.info(f"Saved 10-fold CV summary CSV -> '{csv_path}'")
    logger.info(f"Saved 10-fold CV summary JSON -> '{json_path}'")

    # Aggregate Out-of-Fold 36x36 Test Confusion Matrix across all K folds
    cm_paths = [output_dir / f"fold_{i:02d}" / "confusion_matrix_test.csv" for i in range(num_folds)]
    if all(p.is_file() for p in cm_paths):
        labels_ref = None
        oof_cm = None
        for p in cm_paths:
            labels, mat = _read_confusion_matrix_csv(p)
            if labels_ref is None:
                labels_ref = labels
                oof_cm = mat.copy()
            else:
                oof_cm += mat

        oof_path = output_dir / "oof_confusion_matrix_test.csv"
        with oof_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Actual\\Predicted"] + labels_ref)
            for idx, label in enumerate(labels_ref):
                writer.writerow([label] + [int(v) for v in oof_cm[idx]])

        logger.info(
            f"Saved Out-of-Fold Test Confusion Matrix ({int(oof_cm.sum()):,} total test samples) -> '{oof_path}'"
        )

    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate individually executed CV folds into cv_summary.csv/json and OOF Confusion Matrix."
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        required=True,
        help="Path to checkpoint/<model_name> containing fold_00 .. fold_09.",
    )
    parser.add_argument("--num-folds", type=int, default=10, help="Total number of folds (default: 10).")
    args = parser.parse_args()

    ok = aggregate_cv_summaries(args.model_dir, num_folds=args.num_folds)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
