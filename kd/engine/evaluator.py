import logging
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from engine.metrics import compute_classification_metrics
from losses.task_loss import WasteLDAMLoss
from models.feature_extractor import KDModelExtractor

logger = logging.getLogger(__name__)


@torch.no_grad()
def evaluate_student(
    student_extractor: KDModelExtractor,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """
    Evaluate Student ONLY on 124x124 images (bit-exact to standalone MobileViTXXS eval).
    Teacher and KD projectors are never invoked during Val/Test.
    """
    student_extractor.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds = []
    all_targets = []

    for batch in dataloader:
        images_s = batch["image_student"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)

        logits = student_extractor.forward_logits_only(images_s)
        if isinstance(criterion, WasteLDAMLoss):
            loss = criterion(logits, targets, apply_margin=False)
        else:
            loss = criterion(logits, targets)

        bs = targets.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    metrics = compute_classification_metrics(y_true, y_pred)
    metrics["loss"] = total_loss / max(1, total_samples)
    return metrics


@torch.no_grad()
def verify_teacher_sanity(
    teacher_extractor: KDModelExtractor,
    val_loader: DataLoader,
    expected_val_acc: Optional[float],
    tol: float,
    device: torch.device,
    fold_index: int,
) -> float:
    """
    Verify loaded Teacher checkpoint fold_k on 384x384 val_loader matches its recorded
    teacher_ldam Val Accuracy within `tol`. Immediately catches any fold/split/preprocessing bug.
    """
    teacher_extractor.eval()
    all_preds = []
    all_targets = []

    for batch in val_loader:
        images_t = batch["image_teacher"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)
        logits_t = teacher_extractor.forward_logits_only(images_t)
        all_preds.append(logits_t.argmax(dim=1).cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    metrics = compute_classification_metrics(y_true, y_pred)
    measured_acc = metrics["accuracy"]

    if expected_val_acc is not None:
        diff = abs(measured_acc - expected_val_acc)
        logger.info(
            f"[Teacher Sanity Check fold_{fold_index:02d}] "
            f"Measured Val Acc={measured_acc * 100:.2f}% | "
            f"Expected={expected_val_acc * 100:.2f}% | "
            f"Diff={diff * 100:.4f}% (tol={tol * 100:.2f}%)"
        )
        if diff > tol:
            raise RuntimeError(
                f"Teacher Sanity Check FAILED on fold_{fold_index:02d}! "
                f"Measured Val Acc={measured_acc * 100:.2f}% vs Expected={expected_val_acc * 100:.2f}% "
                f"(diff={diff * 100:.2f}% > tol={tol * 100:.2f}%). "
                f"Check split parity or preprocessing alignment before distilling!"
            )
    else:
        logger.info(
            f"[Teacher Sanity Check fold_{fold_index:02d}] "
            f"Measured Val Acc={measured_acc * 100:.2f}%, Val F1={metrics['f1_macro'] * 100:.2f}%"
        )
    return measured_acc
