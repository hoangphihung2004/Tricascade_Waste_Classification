from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from engine.metrics import compute_classification_metrics
from losses.task_loss import WasteLDAMLoss
from models.feature_extractor import KDModelExtractor


@torch.no_grad()
def evaluate_model(
    extractor: KDModelExtractor,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    image_key: str = "image_student",
) -> Dict[str, float]:
    """Evaluate either Student (image_student 124) or Teacher (image_teacher 384)."""
    extractor.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds = []
    all_targets = []

    for batch in dataloader:
        images = batch[image_key].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)

        logits = extractor.forward_logits_only(images)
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
