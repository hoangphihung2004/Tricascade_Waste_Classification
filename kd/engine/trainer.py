import csv
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs.schema import KDConfig
from data.paired_mixup import PairedMixupCutMix
from data.splitter import CLASS_NAMES
from engine.evaluator import evaluate_student, verify_teacher_sanity
from engine.metrics import measure_student_complexity, write_fold_summary_csv
from losses.distillers.base import BaseDistiller
from losses.task_loss import WasteLDAMLoss, build_lr_scheduler
from models.feature_extractor import KDModelExtractor

logger = logging.getLogger(__name__)


class OfflineKDTrainer:
    """
    Offline Cross-Resolution Knowledge Distillation Trainer:
      - Teacher (MambaOutTiny 384x384): frozen, eval(), torch.no_grad()
      - Student (MobileViTXXS 124x124): LDAM + Cosine Head + Mixup/CutMix + Warmup-Cosine LR
      - Distiller: pluggable KD loss + optional train-only projector (discarded at test time)
    """

    def __init__(
        self,
        cfg: KDConfig,
        fold_index: int,
        student: KDModelExtractor,
        teacher: Optional[KDModelExtractor],
        expected_teacher_val_acc: Optional[float],
        task_criterion: nn.Module,
        distiller: BaseDistiller,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        fold_ckpt_dir: Path,
        device: torch.device,
    ) -> None:
        self.cfg = cfg
        self.fold_index = int(fold_index)
        self.student = student.to(device)
        self.teacher = teacher.to(device) if teacher is not None else None
        self.expected_teacher_val_acc = expected_teacher_val_acc
        self.task_criterion = task_criterion.to(device)
        self.distiller = distiller.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.fold_ckpt_dir = fold_ckpt_dir
        self.fold_ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.device = device

        self.paired_mixup = PairedMixupCutMix(
            mixup_alpha=cfg.augmentation.mixup_alpha,
            cutmix_alpha=cfg.augmentation.cutmix_alpha,
            mix_prob=cfg.augmentation.mix_prob,
        )

        # Optimize Student + any train-only KD projector parameters together
        opt_params = list(self.student.model.parameters()) + list(self.distiller.trainable_parameters())
        distiller_param_cnt = sum(p.numel() for p in self.distiller.trainable_parameters())
        logger.info(
            f"Optimizer AdamW (lr={cfg.learning_rate}, wd={cfg.weight_decay}) | "
            f"Student params={sum(p.numel() for p in self.student.model.parameters()) / 1e6:.2f}M | "
            f"Train-only KD projector params={distiller_param_cnt / 1e6:.3f}M"
        )
        self.optimizer = optim.AdamW(
            opt_params,
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        self.scheduler = build_lr_scheduler(
            optimizer=self.optimizer,
            scheduler_cfg=cfg.scheduler,
            total_epochs=cfg.epochs,
            base_lr=cfg.learning_rate,
            steps_per_epoch=len(self.train_loader),
        )
        self._step_scheduler_per_batch = cfg.scheduler.type == "onecycle"

    def _compute_task_loss(
        self,
        logits: torch.Tensor,
        targets_a: torch.Tensor,
        targets_b: torch.Tensor,
        lam: float,
        mixed: bool,
    ) -> torch.Tensor:
        if isinstance(self.task_criterion, WasteLDAMLoss):
            return self.task_criterion(
                logits,
                targets_a,
                targets_b=targets_b if mixed else None,
                lam=lam,
                apply_margin=True,
            )
        if mixed:
            return lam * self.task_criterion(logits, targets_a) + (1.0 - lam) * self.task_criterion(logits, targets_b)
        return self.task_criterion(logits, targets_a)

    def _save_student_checkpoint(self, save_path: Path, epoch: int, best_metric: float) -> None:
        """Save Student-only state_dict (zero Teacher weights, zero KD projector weights)."""
        torch.save(
            {
                "epoch": int(epoch),
                "model_state_dict": self.student.model.state_dict(),
                "best_metric": float(best_metric),
                "monitor": self.cfg.monitor,
                "class_names": CLASS_NAMES,
                "student_backbone": self.cfg.student.backbone,
                "student_image_size": self.cfg.student.image_size,
                "kd_method": self.cfg.kd.method,
            },
            save_path,
        )

    def _is_better(self, current: float, best: Optional[float]) -> bool:
        if best is None:
            return True
        if self.cfg.monitor == "accuracy":
            return current > best + self.cfg.delta
        return current < best - self.cfg.delta

    def fit(self) -> Dict[str, Any]:
        # 1. Verify Teacher checkpoint parity on Val before spending GPU hours distilling
        if self.teacher is not None and self.cfg.teacher.verify_teacher_on_val:
            verify_teacher_sanity(
                teacher_extractor=self.teacher,
                val_loader=self.val_loader,
                expected_val_acc=self.expected_teacher_val_acc,
                tol=self.cfg.teacher.verify_val_tol,
                device=self.device,
                fold_index=self.fold_index,
            )

        best_ckpt_path = self.fold_ckpt_dir / "image_best.pt"
        history_path = self.fold_ckpt_dir / "history.csv"
        history_fields = [
            "epoch",
            "lr",
            "train_loss",
            "train_task_loss",
            "train_kd_loss",
            "val_loss",
            "val_acc",
            "val_precision",
            "val_recall",
            "val_f1",
            "epoch_sec",
        ]

        best_metric: Optional[float] = None
        best_val_metrics: Dict[str, float] = {}
        best_epoch = 0
        no_improve_epochs = 0
        logged_shapes = False

        # Warm-start Epoch 0 baseline check: initialize best_metric & image_best.pt so KD fine-tuning
        # never degrades below the loaded standalone checkpoint.
        if getattr(self.cfg.student, "warm_start", False):
            init_val = evaluate_student(
                student_extractor=self.student,
                dataloader=self.val_loader,
                criterion=self.task_criterion,
                device=self.device,
            )
            best_metric = init_val["accuracy"] if self.cfg.monitor == "accuracy" else init_val["loss"]
            best_val_metrics = dict(init_val)
            best_epoch = 0
            self._save_student_checkpoint(best_ckpt_path, epoch=0, best_metric=best_metric)
            logger.info(
                f"[Student Warm-Start Epoch 0 fold_{self.fold_index:02d}] "
                f"Val Acc={init_val['accuracy'] * 100:.2f}% | Val F1={init_val['f1_macro'] * 100:.2f}% "
                f"(saved as initial best checkpoint)"
            )

        with history_path.open("w", newline="", encoding="utf-8") as hf:
            writer = csv.DictWriter(hf, fieldnames=history_fields)
            writer.writeheader()

            for epoch in range(self.cfg.epochs):
                t0 = time.time()
                if isinstance(self.task_criterion, WasteLDAMLoss):
                    self.task_criterion.set_epoch(epoch)

                self.student.train()
                self.distiller.train()
                if self.teacher is not None:
                    self.teacher.eval()

                sum_total = 0.0
                sum_task = 0.0
                sum_kd = 0.0
                n_samples = 0

                pbar = tqdm(
                    self.train_loader,
                    desc=f"Fold {self.fold_index:02d} | Ep {epoch + 1:03d}/{self.cfg.epochs:03d}",
                    leave=False,
                )
                for batch in pbar:
                    images_t = batch["image_teacher"].to(self.device, non_blocking=True)
                    images_s = batch["image_student"].to(self.device, non_blocking=True)
                    targets = batch["target"].to(self.device, non_blocking=True)

                    images_t, images_s, targets_a, targets_b, lam, mixed = self.paired_mixup(
                        images_t, images_s, targets
                    )

                    self.optimizer.zero_grad(set_to_none=True)

                    s_out = self.student(images_s)
                    if self.teacher is not None:
                        with torch.no_grad():
                            t_out = self.teacher(images_t)
                    else:
                        t_out = s_out

                    if not logged_shapes:
                        s_shapes = {k: tuple(v.shape) for k, v in s_out["stages"].items()}
                        t_shapes = {k: tuple(v.shape) for k, v in t_out["stages"].items()}
                        logger.info(
                            f"[Tap Shapes Verified] "
                            f"Student logits={tuple(s_out['logits'].shape)}, pre_logits={tuple(s_out['pre_logits'].shape)}, stages={s_shapes} | "
                            f"Teacher logits={tuple(t_out['logits'].shape)}, pre_logits={tuple(t_out['pre_logits'].shape)}, stages={t_shapes}"
                        )
                        logged_shapes = True

                    loss_task = self._compute_task_loss(s_out["logits"], targets_a, targets_b, lam, mixed)
                    loss_kd, _ = self.distiller(
                        s_out=s_out,
                        t_out=t_out,
                        targets_a=targets_a,
                        targets_b=targets_b if mixed else None,
                        lam=lam,
                        epoch=epoch,
                    )
                    loss_total = loss_task + loss_kd

                    loss_total.backward()
                    self.optimizer.step()
                    if self.scheduler is not None and self._step_scheduler_per_batch:
                        self.scheduler.step()

                    bs = targets.size(0)
                    sum_total += float(loss_total.item()) * bs
                    sum_task += float(loss_task.item()) * bs
                    sum_kd += float(loss_kd.item()) * bs
                    n_samples += bs

                current_lr = self.optimizer.param_groups[0]["lr"]
                if self.scheduler is not None and not self._step_scheduler_per_batch:
                    self.scheduler.step()

                val_metrics = evaluate_student(
                    student_extractor=self.student,
                    dataloader=self.val_loader,
                    criterion=self.task_criterion,
                    device=self.device,
                )
                elapsed = time.time() - t0

                train_loss = sum_total / max(1, n_samples)
                train_task = sum_task / max(1, n_samples)
                train_kd = sum_kd / max(1, n_samples)

                writer.writerow(
                    {
                        "epoch": epoch + 1,
                        "lr": f"{current_lr:.6e}",
                        "train_loss": f"{train_loss:.6f}",
                        "train_task_loss": f"{train_task:.6f}",
                        "train_kd_loss": f"{train_kd:.6f}",
                        "val_loss": f"{val_metrics['loss']:.6f}",
                        "val_acc": f"{val_metrics['accuracy']:.6f}",
                        "val_precision": f"{val_metrics['precision_macro']:.6f}",
                        "val_recall": f"{val_metrics['recall_macro']:.6f}",
                        "val_f1": f"{val_metrics['f1_macro']:.6f}",
                        "epoch_sec": f"{elapsed:.2f}",
                    }
                )
                hf.flush()

                monitored = val_metrics["accuracy"] if self.cfg.monitor == "accuracy" else val_metrics["loss"]
                if self._is_better(monitored, best_metric):
                    best_metric = monitored
                    best_epoch = epoch + 1
                    best_val_metrics = dict(val_metrics)
                    no_improve_epochs = 0
                    self._save_student_checkpoint(best_ckpt_path, epoch=best_epoch, best_metric=best_metric)
                    mark = " *"
                else:
                    no_improve_epochs += 1
                    mark = ""

                logger.info(
                    f"Fold {self.fold_index:02d} | Ep {epoch + 1:03d}/{self.cfg.epochs:03d} | "
                    f"LR={current_lr:.2e} | Loss={train_loss:.4f} (task={train_task:.4f}, kd={train_kd:.4f}) | "
                    f"Val Acc={val_metrics['accuracy'] * 100:.2f}% | Val F1={val_metrics['f1_macro'] * 100:.2f}% | "
                    f"{elapsed:.1f}s{mark}"
                )

                if self.cfg.early_stopping and no_improve_epochs >= self.cfg.patience:
                    logger.info(
                        f"Early stopping triggered at epoch {epoch + 1} "
                        f"(best_epoch={best_epoch}, patience={self.cfg.patience})."
                    )
                    break

        # Reload best Student-only checkpoint for Test evaluation
        ckpt = torch.load(best_ckpt_path, map_location=self.device, weights_only=False)
        self.student.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.student.eval()

        test_metrics = evaluate_student(
            student_extractor=self.student,
            dataloader=self.test_loader,
            criterion=self.task_criterion,
            device=self.device,
        )
        params_m, gflops = measure_student_complexity(
            self.student.model, image_size=self.cfg.student.image_size
        )

        summary_row = {
            "Fold": f"fold_{self.fold_index:02d}",
            "Best Epoch": best_epoch,
            "Total Params (M)": round(params_m, 4),
            "GFLOPs": round(gflops, 4),
            "Accuracy Val": round(best_val_metrics["accuracy"], 6),
            "Precision Val (Macro)": round(best_val_metrics["precision_macro"], 6),
            "Recall Val (Macro)": round(best_val_metrics["recall_macro"], 6),
            "F1-score Val (Macro)": round(best_val_metrics["f1_macro"], 6),
            "Accuracy Test": round(test_metrics["accuracy"], 6),
            "Precision Test (Macro)": round(test_metrics["precision_macro"], 6),
            "Recall Test (Macro)": round(test_metrics["recall_macro"], 6),
            "F1-score Test (Macro)": round(test_metrics["f1_macro"], 6),
        }
        write_fold_summary_csv(summary_row, self.fold_ckpt_dir / "summary.csv")
        logger.info(
            f"[Fold {self.fold_index:02d} DONE] Best Ep={best_epoch} | "
            f"Params={params_m:.2f}M, GFLOPs={gflops:.2f} | "
            f"Val Acc={best_val_metrics['accuracy'] * 100:.2f}%, Val F1={best_val_metrics['f1_macro'] * 100:.2f}% | "
            f"Test Acc={test_metrics['accuracy'] * 100:.2f}%, Test F1={test_metrics['f1_macro'] * 100:.2f}%"
        )
        return summary_row
