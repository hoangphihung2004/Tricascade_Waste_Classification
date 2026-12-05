import copy
import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, average_precision_score
from tqdm import tqdm

from config import ImageTrainConfig
from dataset import CLASS_NAMES
from utils import (
    EarlyStopping,
    HistoryLogger,
    ImageEvaluator,
    InferenceTimer,
    WasteCELoss,
    profile_model_complexity,
)

logger = logging.getLogger(__name__)


class ImageTrainer:
    """
    Unified OOP Trainer for 36-class TriCascade Waste Classification.
    Supports:
      - Monitor modes: 'loss' (val_loss min) or 'accuracy' (val_accuracy max)
      - Full FP32 precision training and evaluation
      - EarlyStopping & best checkpointing (image_best.pt)
      - Complexity profiling (Params M, GFLOPs via thop on deepcopy, Model Size MB)
      - Inference latency & FPS measurement
      - Comprehensive Macro & Weighted Val/Test metrics, 36x36 CMs, per-class CSV, learning curves
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: Any,
        val_loader: Any,
        test_loader: Any,
        config: ImageTrainConfig,
        device: torch.device,
        optimizer: Optional[optim.Optimizer] = None,
        train_config_path: str = "config/train_config.json",
        class_names: Optional[List[str]] = None,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config
        self.device = device
        self.class_names = list(class_names or CLASS_NAMES)
        self.num_classes = len(self.class_names)

        model_name = model.get_name() if hasattr(model, "get_name") else model.__class__.__name__.lower()
        base_dir = config.ckpt_dir if config.ckpt_dir else "checkpoint"
        base_path = Path(base_dir)
        if base_path.name.startswith("fold_") and base_path.parent.name == model_name:
            self.ckpt_dir = str(base_path)
        elif not str(base_dir).rstrip("/\\").endswith(model_name):
            self.ckpt_dir = os.path.join(base_dir, model_name)
        else:
            self.ckpt_dir = str(base_dir)

        os.makedirs(self.ckpt_dir, exist_ok=True)
        self._backup_configs_and_splits(train_config_path)

        self.criterion = WasteCELoss()
        self.optimizer = optimizer or optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        self.evaluator = ImageEvaluator(
            model=self.model,
            class_names=self.class_names,
        )
        self.history_logger = HistoryLogger(log_dir=self.ckpt_dir, class_names=self.class_names)

        self.early_stopping = bool(config.early_stopping)
        self.early_stopper = (
            EarlyStopping(patience=config.patience, delta=config.delta, verbose=True)
            if self.early_stopping
            else None
        )

    def _backup_configs_and_splits(self, train_config_path: str) -> None:
        try:
            dst_train_cfg = os.path.join(self.ckpt_dir, "train_config.json")
            if os.path.exists(train_config_path) and os.path.abspath(train_config_path) != os.path.abspath(dst_train_cfg):
                shutil.copy(train_config_path, dst_train_cfg)
            elif not os.path.exists(dst_train_cfg):
                with open(dst_train_cfg, "w", encoding="utf-8") as f:
                    json.dump(self.config.model_dump(), f, indent=2)

            with open(os.path.join(self.ckpt_dir, "splitter_config.json"), "w", encoding="utf-8") as f:
                json.dump(self.config.dataset_splitter.model_dump(), f, indent=2)

            dataset_path = Path(self.config.dataset_splitter.dataset_path)
            if self.config.dataset_splitter.evaluation_mode == "cross_validation":
                fold_idx = int(self.config.dataset_splitter.fold_index)
                num_folds = int(self.config.dataset_splitter.num_folds)
                splits_dir = dataset_path / "splits" / f"cv_{num_folds}fold" / f"fold_{fold_idx:02d}"
            else:
                splits_dir = dataset_path / "splits" / "holdout"

            if splits_dir.is_dir():
                shutil.copytree(splits_dir, os.path.join(self.ckpt_dir, "splits"), dirs_exist_ok=True)
                logger.info(f"Backed up split manifests from '{splits_dir}' into checkpoint directory.")
            else:
                logger.warning(f"Split directory not found for backup: '{splits_dir}'")
        except Exception as exc:
            logger.warning(f"Failed to backup configs/splits to checkpoint dir: {exc}")

    def _save_checkpoint(self, save_path: str, epoch: int, best_metric: float) -> None:
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "best_metric": float(best_metric),
                "monitor": self.config.monitor,
                "class_names": self.class_names,
                "image_size": self.config.image_features.image_size,
            },
            save_path,
        )
        logger.info(f"Saved best checkpoint at Epoch {epoch} (monitor={self.config.monitor}: {best_metric:.5f}) -> '{save_path}'")

    def _train_one_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        loss_sum = 0.0
        num_batches = 0
        all_probs = []
        all_targets = []

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.config.epochs} [Train]", leave=False)
        for batch in pbar:
            images = batch["image"].to(self.device, non_blocking=True)
            targets = batch["target"].to(self.device, non_blocking=True).long()

            self.optimizer.zero_grad(set_to_none=True)
            outputs = self.model(images)
            logits = outputs["logits"] if isinstance(outputs, dict) else outputs
            loss = self.criterion(logits, targets)

            loss.backward()
            self.optimizer.step()

            loss_val = float(loss.item())
            loss_sum += loss_val
            num_batches += 1

            with torch.no_grad():
                probs = torch.softmax(logits.detach(), dim=1)
                all_probs.append(probs.cpu().numpy())
                all_targets.append(targets.detach().cpu().numpy())

            pbar.set_postfix(loss=f"{loss_val:.4f}")

        avg_loss = loss_sum / max(1, num_batches)
        y_prob = np.concatenate(all_probs, axis=0)
        y_true = np.concatenate(all_targets, axis=0).astype(np.int64)
        y_pred = np.argmax(y_prob, axis=1)
        train_acc = float(accuracy_score(y_true, y_pred))

        y_true_onehot = np.eye(self.num_classes, dtype=np.int64)[y_true]
        ap_vals = []
        for c in range(self.num_classes):
            if y_true_onehot[:, c].sum() > 0:
                ap_vals.append(float(average_precision_score(y_true_onehot[:, c], y_prob[:, c])))
        train_mAP = float(np.mean(ap_vals)) if ap_vals else 0.0

        return {
            "loss": avg_loss,
            "accuracy": train_acc,
            "mAP": train_mAP,
        }

    def fit(self) -> None:
        img_size = self.config.image_features.image_size
        complexity = profile_model_complexity(
            model=self.model,
            device=self.device,
            input_shape=(1, 3, img_size, img_size),
        )

        best_val_metric = -float("inf") if self.config.monitor == "accuracy" else float("inf")
        best_epoch = 0
        best_val_loss = float("inf")
        best_val_acc = 0.0
        best_val_mAP = 0.0
        best_val_statistics: Optional[Dict[str, Any]] = None

        train_start_time = time.perf_counter()

        for epoch in range(1, self.config.epochs + 1):
            train_metrics = self._train_one_epoch(epoch)
            val_statistics = self.evaluator.evaluate(self.val_loader, criterion=self.criterion)

            val_loss = float(val_statistics["loss"])
            val_acc = float(val_statistics["accuracy"])
            val_mAP = float(val_statistics["mAP_macro"])
            val_f1_m = float(val_statistics["f1_macro"])
            current_lr = float(self.optimizer.param_groups[0]["lr"])

            logger.info(
                f"Epoch {epoch:03d}/{self.config.epochs:03d} | "
                f"Train Loss={train_metrics['loss']:.5f}, Acc={train_metrics['accuracy']:.4f}, mAP={train_metrics['mAP']:.4f} | "
                f"Val Loss={val_loss:.5f}, Acc={val_acc:.4f}, F1(M)={val_f1_m:.4f}, mAP={val_mAP:.4f}"
            )

            is_best = False
            if self.config.monitor == "accuracy":
                score = val_acc
                if val_acc > best_val_metric:
                    best_val_metric = val_acc
                    is_best = True
            else:
                score = -val_loss
                if val_loss < best_val_metric:
                    best_val_metric = val_loss
                    is_best = True

            if is_best:
                best_epoch = epoch
                best_val_loss = val_loss
                best_val_acc = val_acc
                best_val_mAP = val_mAP
                best_val_statistics = val_statistics
                save_path = os.path.join(self.ckpt_dir, "image_best.pt")
                self._save_checkpoint(save_path, epoch, best_val_metric)

            self.history_logger.log_epoch(
                epoch=epoch,
                train_loss=train_metrics["loss"],
                train_acc=train_metrics["accuracy"],
                train_mAP=train_metrics["mAP"],
                val_loss=val_loss,
                val_statistics=val_statistics,
                learning_rate=current_lr,
                is_best=is_best,
            )

            if self.early_stopping and self.early_stopper is not None:
                if self.early_stopper.step(score):
                    logger.info(f"Early stopping triggered at epoch {epoch}.")
                    break

            logger.info(
                f"Current Best -> Epoch {best_epoch} | Val Loss={best_val_loss:.5f} | "
                f"Val Acc={best_val_acc:.4f} | Val mAP={best_val_mAP:.4f}"
            )

        training_time = time.perf_counter() - train_start_time

        try:
            self.history_logger.plot_history()
        except Exception as exc:
            logger.warning(f"Failed to plot learning curves: {exc}")

        best_ckpt = os.path.join(self.ckpt_dir, "image_best.pt")
        if not os.path.exists(best_ckpt):
            logger.error(f"Best checkpoint not found at '{best_ckpt}'. Skipping test evaluation.")
            return

        logger.info("==================================================")
        logger.info("Reloading best checkpoint for Test evaluation...")
        checkpoint = torch.load(best_ckpt, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        test_statistics = self.evaluator.evaluate(self.test_loader, criterion=self.criterion)
        logger.info(
            f"TEST Results -> Acc={test_statistics['accuracy']:.4f} | "
            f"F1(Macro)={test_statistics['f1_macro']:.4f} | "
            f"F1(Weighted)={test_statistics['f1_weighted']:.4f} | "
            f"mAP={test_statistics['mAP_macro']:.4f} | "
            f"ROC-AUC(Macro)={test_statistics['roc_auc_macro']:.4f}"
        )

        timer = InferenceTimer(model=self.model, device=self.device)
        latency_ms, throughput_fps = timer.measure_latency_per_sample(
            input_shape=(1, 3, img_size, img_size),
            warm_up_steps=10,
            num_steps=50,
        )

        # Log stem diagnostics and verify exact deploy re-parameterization when supported
        stem_stats = self.model.get_stem_stats() if hasattr(self.model, "get_stem_stats") else {}
        if stem_stats:
            logger.info(f"Learned Stem Branch Stats: {stem_stats}")

        if hasattr(self.model, "supports_reparameterize") and self.model.supports_reparameterize():
            deploy_model = copy.deepcopy(self.model).to(self.device)
            deploy_model.eval()
            with torch.no_grad():
                probe = torch.randn(2, 3, img_size, img_size, device=self.device)
                out_train_graph = self.model(probe)["logits"]
                deploy_model.switch_to_deploy()
                out_deploy_graph = deploy_model(probe)["logits"]
                max_abs_diff = float((out_train_graph - out_deploy_graph).abs().max().item())

            deploy_complexity = profile_model_complexity(
                model=deploy_model,
                device=self.device,
                input_shape=(1, 3, img_size, img_size),
            )
            deploy_timer = InferenceTimer(model=deploy_model, device=self.device)
            deploy_latency_ms, deploy_fps = deploy_timer.measure_latency_per_sample(
                input_shape=(1, 3, img_size, img_size),
                warm_up_steps=10,
                num_steps=50,
            )
            deploy_info = {
                "stem_stats": stem_stats,
                "reparam_max_abs_diff": max_abs_diff,
                "train_graph_complexity": complexity,
                "deploy_complexity": deploy_complexity,
                "train_graph_latency_ms": round(float(latency_ms), 4),
                "train_graph_fps": round(float(throughput_fps), 2),
                "deploy_latency_ms": round(float(deploy_latency_ms), 4),
                "deploy_fps": round(float(deploy_fps), 2),
            }
            deploy_json = os.path.join(self.ckpt_dir, "deploy_reparam_verification.json")
            with open(deploy_json, "w", encoding="utf-8") as f:
                json.dump(deploy_info, f, indent=2)
            logger.info(
                f"Deploy Re-param Verified | max_abs_diff={max_abs_diff:.2e} | "
                f"Deploy Params={deploy_complexity.get('Total Params (M)')}M | "
                f"Deploy GFLOPs={deploy_complexity.get('GFLOPs')} | "
                f"Deploy Latency={deploy_latency_ms:.3f}ms ({deploy_fps:.1f} FPS)"
            )
            # Report deployed complexity & latency in summary.json so paper tables reflect actual deployment cost
            complexity = deploy_complexity
            latency_ms = deploy_latency_ms
            throughput_fps = deploy_fps

        if best_val_statistics is not None:
            self.history_logger.save_summary(
                complexity=complexity,
                best_epoch=best_epoch,
                training_time=training_time,
                inference_time_ms=latency_ms,
                throughput_fps=throughput_fps,
                val_statistics=best_val_statistics,
                test_statistics=test_statistics,
            )
