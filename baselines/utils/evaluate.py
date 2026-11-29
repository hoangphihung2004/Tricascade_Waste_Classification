from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


class ImageEvaluator:
    """
    Comprehensive 36-class evaluator computing Accuracy, Macro & Weighted
    Precision/Recall/F1, mAP (Macro), ROC-AUC (Macro & Weighted OvR),
    36x36 Confusion Matrix, per-class metrics, and classification report.
    """

    def __init__(self, model: nn.Module, class_names: List[str], use_amp: bool = True) -> None:
        self.model = model
        self.class_names = list(class_names)
        self.num_classes = len(self.class_names)
        self.device = next(model.parameters()).device
        self.use_amp = bool(use_amp and self.device.type == "cuda")

    def evaluate(self, data_loader: Any, criterion: nn.Module = None) -> Dict[str, Any]:
        self.model.eval()
        all_probs = []
        all_targets = []
        loss_sum = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in data_loader:
                images = batch["image"].to(self.device, non_blocking=True)
                targets = batch["target"].to(self.device, non_blocking=True)
                if targets.dim() > 1:
                    targets = targets.argmax(dim=1)
                targets = targets.long()

                amp_device = "cuda" if self.device.type == "cuda" else "cpu"
                with torch.amp.autocast(device_type=amp_device, enabled=self.use_amp):
                    outputs = self.model(images)
                    logits = outputs["logits"] if isinstance(outputs, dict) else outputs
                    if criterion is not None:
                        loss_sum += float(criterion(logits, targets).item())
                        num_batches += 1

                probs = torch.softmax(logits.float(), dim=1)
                all_probs.append(probs.cpu().numpy())
                all_targets.append(targets.cpu().numpy())

        y_prob = np.concatenate(all_probs, axis=0)
        y_true = np.concatenate(all_targets, axis=0).astype(np.int64)
        y_pred = np.argmax(y_prob, axis=1)
        labels = list(range(self.num_classes))

        # One-hot ground truth for per-class AP and OvR ROC-AUC
        y_true_onehot = np.eye(self.num_classes, dtype=np.int64)[y_true]

        acc = float(accuracy_score(y_true, y_pred))
        prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average="weighted", zero_division=0
        )
        prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )
        prec_c, rec_c, f1_c, support_c = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=None, zero_division=0
        )

        # Per-class Average Precision & ROC-AUC (guard against edge cases where a class has 0 samples in smoke tests)
        ap_per_class = np.zeros(self.num_classes, dtype=np.float64)
        auc_per_class = np.full(self.num_classes, np.nan, dtype=np.float64)
        valid_ap_mask = np.zeros(self.num_classes, dtype=bool)
        valid_auc_mask = np.zeros(self.num_classes, dtype=bool)

        for c in range(self.num_classes):
            pos = int(y_true_onehot[:, c].sum())
            neg = len(y_true) - pos
            if pos > 0:
                ap_per_class[c] = float(average_precision_score(y_true_onehot[:, c], y_prob[:, c]))
                valid_ap_mask[c] = True
            if pos > 0 and neg > 0:
                auc_per_class[c] = float(roc_auc_score(y_true_onehot[:, c], y_prob[:, c]))
                valid_auc_mask[c] = True

        map_macro = float(ap_per_class[valid_ap_mask].mean()) if valid_ap_mask.any() else 0.0
        auc_macro = float(auc_per_class[valid_auc_mask].mean()) if valid_auc_mask.any() else 0.0
        if valid_auc_mask.any():
            weights = support_c[valid_auc_mask].astype(np.float64)
            auc_weighted = float(np.average(auc_per_class[valid_auc_mask], weights=weights)) if weights.sum() > 0 else 0.0
        else:
            auc_weighted = 0.0

        cm = confusion_matrix(y_true, y_pred, labels=labels)
        report_str = classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=self.class_names,
            digits=4,
            zero_division=0,
        )

        per_class_rows = []
        for c in range(self.num_classes):
            per_class_rows.append(
                {
                    "class_id": c,
                    "class_name": self.class_names[c],
                    "precision": float(prec_c[c]),
                    "recall": float(rec_c[c]),
                    "f1_score": float(f1_c[c]),
                    "average_precision": float(ap_per_class[c]),
                    "roc_auc": float(auc_per_class[c]) if not np.isnan(auc_per_class[c]) else 0.0,
                    "support": int(support_c[c]),
                }
            )

        avg_loss = (loss_sum / num_batches) if num_batches > 0 else None

        return {
            "loss": avg_loss,
            "accuracy": acc,
            "prec_macro": float(prec_m),
            "rec_macro": float(rec_m),
            "f1_macro": float(f1_m),
            "prec_weighted": float(prec_w),
            "rec_weighted": float(rec_w),
            "f1_weighted": float(f1_w),
            "mAP_macro": map_macro,
            "roc_auc_macro": auc_macro,
            "roc_auc_weighted": auc_weighted,
            "average_precision": ap_per_class,
            "roc_auc_per_class": auc_per_class,
            "confu_matrix": cm,
            "per_class_rows": per_class_rows,
            "classification_report": report_str,
        }
