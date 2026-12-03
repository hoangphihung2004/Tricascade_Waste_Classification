import copy
import csv
import logging
import statistics
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

logger = logging.getLogger(__name__)

SUMMARY_FIELDNAMES = [
    "Fold",
    "Best Epoch",
    "Total Params (M)",
    "GFLOPs",
    "Accuracy Val",
    "Precision Val (Macro)",
    "Recall Val (Macro)",
    "F1-score Val (Macro)",
    "Accuracy Test",
    "Precision Test (Macro)",
    "Recall Test (Macro)",
    "F1-score Test (Macro)",
]


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "accuracy": acc,
        "precision_macro": float(prec),
        "recall_macro": float(rec),
        "f1_macro": float(f1),
    }


def measure_student_complexity(student_model: nn.Module, image_size: int = 124) -> Tuple[float, float]:
    """Measure Student-only Params (M) and GFLOPs (no Teacher, no KD Projector)."""
    total_params = sum(p.numel() for p in student_model.parameters())
    params_m = total_params / 1e6

    gflops = 0.0
    try:
        from thop import profile

        model_copy = copy.deepcopy(student_model).cpu().eval()
        dummy = torch.randn(1, 3, image_size, image_size)
        with torch.no_grad():
            macs, _ = profile(model_copy, inputs=(dummy,), verbose=False)
        gflops = float(macs) / 1e9
    except Exception as exc:
        logger.warning(f"thop GFLOPs profiling failed (falling back to 0.0): {exc}")

    return params_m, gflops


def write_fold_summary_csv(row: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDNAMES)
        writer.writeheader()
        writer.writerow(row)


def write_cv_summary_csv(fold_rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDNAMES)
        writer.writeheader()
        for r in fold_rows:
            writer.writerow(r)

        if len(fold_rows) >= 2:
            mean_row: Dict[str, Any] = {"Fold": "Mean"}
            std_row: Dict[str, Any] = {"Fold": "Std"}
            for col in SUMMARY_FIELDNAMES[1:]:
                vals = [float(r[col]) for r in fold_rows]
                mean_row[col] = round(statistics.mean(vals), 6)
                std_row[col] = round(statistics.stdev(vals), 6)
            writer.writerow(mean_row)
            writer.writerow(std_row)
