import csv
import json
import logging
import os
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)


SUMMARY_HEADERS = [
    "Total Params (M)",
    "Trainable Params (M)",
    "GFLOPs",
    "Model Size (MB)",
    "Best Epoch",
    "Training Time (s)",
    "Inference Time (ms/sample)",
    "Throughput (FPS)",
    "Accuracy Val",
    "Precision Val (Macro)",
    "Recall Val (Macro)",
    "F1-score Val (Macro)",
    "mAP Val (Macro)",
    "ROC-AUC Val (Macro OvR)",
    "Precision Val (Weighted)",
    "Recall Val (Weighted)",
    "F1-score Val (Weighted)",
    "ROC-AUC Val (Weighted OvR)",
    "Accuracy Test",
    "Precision Test (Macro)",
    "Recall Test (Macro)",
    "F1-score Test (Macro)",
    "mAP Test (Macro)",
    "ROC-AUC Test (Macro OvR)",
    "Precision Test (Weighted)",
    "Recall Test (Weighted)",
    "F1-score Test (Weighted)",
    "ROC-AUC Test (Weighted OvR)",
]


class HistoryLogger:
    """
    Logs epoch-level training history, 36x36 confusion matrices, per-class test
    metrics, classification reports, learning curves, and full fold summaries.
    """

    def __init__(self, log_dir: str, class_names: List[str]) -> None:
        self.log_dir = log_dir
        self.class_names = list(class_names)
        os.makedirs(self.log_dir, exist_ok=True)
        self.history_csv_path = os.path.join(self.log_dir, "history.csv")
        self._write_history_header()

    def _history_headers(self) -> List[str]:
        return [
            "epoch",
            "train_loss",
            "train_accuracy",
            "train_mAP",
            "val_loss",
            "val_accuracy",
            "val_mAP_macro",
            "val_f1_macro",
            "val_f1_weighted",
            "val_roc_auc_macro",
            "val_roc_auc_weighted",
            "learning_rate",
            "is_best",
        ]

    def _write_history_header(self) -> None:
        with open(self.history_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(self._history_headers())

    def save_confusion_matrix_csv(self, filename: str, matrix: np.ndarray) -> str:
        path = os.path.join(self.log_dir, filename)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Actual\\Predicted"] + self.class_names)
            for idx, label in enumerate(self.class_names):
                writer.writerow([label] + [int(v) for v in matrix[idx]])
        return path

    def save_per_class_metrics_csv(self, filename: str, per_class_rows: List[Dict[str, Any]]) -> str:
        path = os.path.join(self.log_dir, filename)
        fieldnames = [
            "class_id",
            "class_name",
            "precision",
            "recall",
            "f1_score",
            "average_precision",
            "roc_auc",
            "support",
        ]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in per_class_rows:
                writer.writerow(
                    {
                        "class_id": row["class_id"],
                        "class_name": row["class_name"],
                        "precision": f"{row['precision']:.6f}",
                        "recall": f"{row['recall']:.6f}",
                        "f1_score": f"{row['f1_score']:.6f}",
                        "average_precision": f"{row['average_precision']:.6f}",
                        "roc_auc": f"{row['roc_auc']:.6f}",
                        "support": int(row["support"]),
                    }
                )
        return path

    def save_classification_report_txt(self, filename: str, report_str: str) -> str:
        path = os.path.join(self.log_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(report_str)
        return path

    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        train_acc: float,
        train_mAP: float,
        val_loss: float,
        val_statistics: Dict[str, Any],
        learning_rate: float,
        is_best: bool = False,
    ) -> None:
        row_data = [
            epoch,
            f"{train_loss:.6f}",
            f"{train_acc:.6f}",
            f"{train_mAP:.6f}",
            f"{val_loss:.6f}",
            f"{val_statistics['accuracy']:.6f}",
            f"{val_statistics['mAP_macro']:.6f}",
            f"{val_statistics['f1_macro']:.6f}",
            f"{val_statistics['f1_weighted']:.6f}",
            f"{val_statistics['roc_auc_macro']:.6f}",
            f"{val_statistics['roc_auc_weighted']:.6f}",
            f"{learning_rate:.8f}",
            int(is_best),
        ]
        with open(self.history_csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(row_data)

        if is_best:
            self.save_confusion_matrix_csv("confusion_matrix_best_val.csv", val_statistics["confu_matrix"])

    def save_summary(
        self,
        complexity: Dict[str, float],
        best_epoch: int,
        training_time: float,
        inference_time_ms: float,
        throughput_fps: float,
        val_statistics: Dict[str, Any],
        test_statistics: Dict[str, Any],
    ) -> None:
        # Save detailed test artifacts
        self.save_confusion_matrix_csv("confusion_matrix_test.csv", test_statistics["confu_matrix"])
        self.save_per_class_metrics_csv("per_class_metrics_test.csv", test_statistics["per_class_rows"])
        self.save_classification_report_txt("classification_report_test.txt", test_statistics["classification_report"])

        summary_dict = {
            "Total Params (M)": round(complexity["params_m"], 6),
            "Trainable Params (M)": round(complexity["trainable_params_m"], 6),
            "GFLOPs": round(complexity["gflops"], 6) if not np.isnan(complexity["gflops"]) else None,
            "Model Size (MB)": round(complexity["model_size_mb"], 4),
            "Best Epoch": int(best_epoch),
            "Training Time (s)": round(training_time, 2),
            "Inference Time (ms/sample)": round(inference_time_ms, 4),
            "Throughput (FPS)": round(throughput_fps, 2),
            "Accuracy Val": round(val_statistics["accuracy"], 6),
            "Precision Val (Macro)": round(val_statistics["prec_macro"], 6),
            "Recall Val (Macro)": round(val_statistics["rec_macro"], 6),
            "F1-score Val (Macro)": round(val_statistics["f1_macro"], 6),
            "mAP Val (Macro)": round(val_statistics["mAP_macro"], 6),
            "ROC-AUC Val (Macro OvR)": round(val_statistics["roc_auc_macro"], 6),
            "Precision Val (Weighted)": round(val_statistics["prec_weighted"], 6),
            "Recall Val (Weighted)": round(val_statistics["rec_weighted"], 6),
            "F1-score Val (Weighted)": round(val_statistics["f1_weighted"], 6),
            "ROC-AUC Val (Weighted OvR)": round(val_statistics["roc_auc_weighted"], 6),
            "Accuracy Test": round(test_statistics["accuracy"], 6),
            "Precision Test (Macro)": round(test_statistics["prec_macro"], 6),
            "Recall Test (Macro)": round(test_statistics["rec_macro"], 6),
            "F1-score Test (Macro)": round(test_statistics["f1_macro"], 6),
            "mAP Test (Macro)": round(test_statistics["mAP_macro"], 6),
            "ROC-AUC Test (Macro OvR)": round(test_statistics["roc_auc_macro"], 6),
            "Precision Test (Weighted)": round(test_statistics["prec_weighted"], 6),
            "Recall Test (Weighted)": round(test_statistics["rec_weighted"], 6),
            "F1-score Test (Weighted)": round(test_statistics["f1_weighted"], 6),
            "ROC-AUC Test (Weighted OvR)": round(test_statistics["roc_auc_weighted"], 6),
        }

        summary_csv_path = os.path.join(self.log_dir, "summary.csv")
        with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=SUMMARY_HEADERS)
            writer.writeheader()
            writer.writerow({k: ("" if summary_dict[k] is None else summary_dict[k]) for k in SUMMARY_HEADERS})

        summary_json_path = os.path.join(self.log_dir, "summary.json")
        with open(summary_json_path, "w", encoding="utf-8") as f:
            json.dump(summary_dict, f, indent=2, ensure_ascii=False)

        logger.info(f"Exported fold summary CSV to: '{summary_csv_path}'")
        logger.info(f"Exported fold summary JSON to: '{summary_json_path}'")

    def plot_history(self) -> None:
        if not os.path.exists(self.history_csv_path):
            return

        epochs, train_losses, val_losses = [], [], []
        train_accs, val_accs = [], []
        train_maps, val_maps = [], []

        with open(self.history_csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    epochs.append(int(row["epoch"]))
                    train_losses.append(float(row["train_loss"]))
                    val_losses.append(float(row["val_loss"]))
                    train_accs.append(float(row["train_accuracy"]))
                    val_accs.append(float(row["val_accuracy"]))
                    train_maps.append(float(row["train_mAP"]))
                    val_maps.append(float(row["val_mAP_macro"]))
                except (KeyError, ValueError):
                    continue

        if not epochs:
            return

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        axes[0].plot(epochs, train_losses, label="Train Loss", marker="o", markersize=2)
        axes[0].plot(epochs, val_losses, label="Val Loss", marker="o", markersize=2)
        axes[0].set_title("Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(epochs, train_accs, label="Train Accuracy", marker="o", markersize=2)
        axes[1].plot(epochs, val_accs, label="Val Accuracy", marker="o", markersize=2)
        axes[1].set_title("Accuracy")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(epochs, train_maps, label="Train mAP", marker="o", markersize=2)
        axes[2].plot(epochs, val_maps, label="Val mAP (Macro)", marker="o", markersize=2)
        axes[2].set_title("mAP (Macro)")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("mAP")
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = os.path.join(self.log_dir, "learning_curves.png")
        plt.savefig(plot_path, dpi=150)
        plt.close(fig)
        logger.info(f"Saved learning curves plot to: '{plot_path}'")
