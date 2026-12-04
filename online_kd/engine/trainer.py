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

from configs.schema import OnlineKDConfig
from data.paired_mixup import PairedMixupCutMix
from data.splitter import CLASS_NAMES
from engine.evaluator import evaluate_model
from engine.metrics import measure_student_complexity, write_fold_summary_csv
from losses.distillers.base import BaseOnlineDistiller
from losses.task_loss import WasteLDAMLoss, build_lr_scheduler
from models.feature_extractor import KDModelExtractor

logger = logging.getLogger(__name__)


class OnlineKDTrainer:
    """
    Online Cross-Resolution Knowledge Distillation Trainer:
      - Teacher (MambaOutTiny 384x384): trainable from ImageNet pretrained, AdamW(1e-4) + Cosine
      - Student (MobileViTXXS 124x124): trainable from ImageNet pretrained, AdamW(1e-3) + OneCycleLR
      - Mutual (T <-> S) or Unidirectional Co-Training (T -> S), always detaching peer targets
      - Checkpoint & Early Stopping track Student (124x124); saves Student-only state_dict (0.96M)
    """

    def __init__(
        self,
        cfg: OnlineKDConfig,
        fold_index: int,
        student: KDModelExtractor,
        teacher: KDModelExtractor,
        task_criterion: nn.Module,
        distiller: BaseOnlineDistiller,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        fold_ckpt_dir: Path,
        device: torch.device,
    ) -> None:
        self.cfg = cfg
        self.fold_index = int(fold_index)
        self.student = student.to(device)
        self.teacher = teacher.to(device)
        self.task_criterion = task_criterion.to(device)
        self.distiller = distiller.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.fold_ckpt_dir = fold_ckpt_dir
        self.fold_ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.use_amp = bool(cfg.use_amp and device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.paired_mixup = PairedMixupCutMix(
            mixup_alpha=cfg.augmentation.mixup_alpha,
            cutmix_alpha=cfg.augmentation.cutmix_alpha,
            mix_prob=cfg.augmentation.mix_prob,
        )

        # Student optimizer (Student + train-only KD projector params)
        s_params = list(self.student.model.parameters()) + list(self.distiller.trainable_parameters())
        self.student_optimizer = optim.AdamW(
            s_params,
            lr=cfg.student.learning_rate,
            weight_decay=cfg.student.weight_decay,
        )
        self.student_scheduler = build_lr_scheduler(
            optimizer=self.student_optimizer,
            scheduler_cfg=cfg.student.scheduler,
            total_epochs=cfg.epochs,
            base_lr=cfg.student.learning_rate,
            steps_per_epoch=len(self.train_loader),
        )
        self._step_s_per_batch = cfg.student.scheduler.type == "onecycle"

        # Teacher optimizer (independent LR & scheduler)
        self.teacher_optimizer = optim.AdamW(
            self.teacher.model.parameters(),
            lr=cfg.teacher.learning_rate,
            weight_decay=cfg.teacher.weight_decay,
        )
        self.teacher_scheduler = build_lr_scheduler(
            optimizer=self.teacher_optimizer,
            scheduler_cfg=cfg.teacher.scheduler,
            total_epochs=cfg.epochs,
            base_lr=cfg.teacher.learning_rate,
            steps_per_epoch=len(self.train_loader),
        )
        self._step_t_per_batch = cfg.teacher.scheduler.type == "onecycle"

        proj_cnt = sum(p.numel() for p in self.distiller.trainable_parameters())
        logger.info(
            f"OnlineKDTrainer fold_{self.fold_index:02d} | AMP={self.use_amp} | mutual={cfg.kd.mutual} | "
            f"Student lr={cfg.student.learning_rate} ({cfg.student.scheduler.type}) | "
            f"Teacher lr={cfg.teacher.learning_rate} ({cfg.teacher.scheduler.type}) | "
            f"Projector params={proj_cnt / 1e6:.3f}M"
        )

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
        """Save Student-only state_dict (0.96M params, 0.16 GFLOPs — zero Teacher/Projector weights)."""
        torch.save(
            {
                "epoch": int(epoch),
                "model_state_dict": self.student.model.state_dict(),
                "best_metric": float(best_metric),
                "monitor": self.cfg.monitor,
                "class_names": CLASS_NAMES,
                "student_backbone": self.cfg.student.backbone,
                "student_image_size": self.cfg.student.image_size,
                "kd_method": f"online_{self.cfg.kd.method}",
                "mutual": self.cfg.kd.mutual,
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
        best_ckpt_path = self.fold_ckpt_dir / "image_best.pt"
        history_path = self.fold_ckpt_dir / "history.csv"
        history_fields = [
            "epoch",
            "lr_student",
            "lr_teacher",
            "train_s_task",
            "train_s_kd",
            "train_t_task",
            "train_t_kd",
            "val_loss",
            "val_acc",
            "val_precision",
            "val_recall",
            "val_f1",
            "teacher_val_acc",
            "teacher_val_f1",
            "epoch_sec",
        ]

        best_metric: Optional[float] = None
        best_val_metrics: Dict[str, float] = {}
        best_epoch = 0
        no_improve_epochs = 0
        logged_shapes = False

        with history_path.open("w", newline="", encoding="utf-8") as hf:
            writer = csv.DictWriter(hf, fieldnames=history_fields)
            writer.writeheader()

            for epoch in range(self.cfg.epochs):
                t0 = time.time()
                if isinstance(self.task_criterion, WasteLDAMLoss):
                    self.task_criterion.set_epoch(epoch)

                self.student.train()
                self.teacher.train()
                self.distiller.train()

                sum_s_task = 0.0
                sum_s_kd = 0.0
                sum_t_task = 0.0
                sum_t_kd = 0.0
                n_samples = 0

                pbar = tqdm(
                    self.train_loader,
                    desc=f"Online Fold {self.fold_index:02d} | Ep {epoch + 1:03d}/{self.cfg.epochs:03d}",
                    leave=False,
                )
                for batch in pbar:
                    images_t = batch["image_teacher"].to(self.device, non_blocking=True)
                    images_s = batch["image_student"].to(self.device, non_blocking=True)
                    targets = batch["target"].to(self.device, non_blocking=True)

                    images_t, images_s, targets_a, targets_b, lam, mixed = self.paired_mixup(
                        images_t, images_s, targets
                    )

                    self.student_optimizer.zero_grad(set_to_none=True)
                    self.teacher_optimizer.zero_grad(set_to_none=True)

                    with torch.amp.autocast("cuda", enabled=self.use_amp):
                        s_out = self.student(images_s)
                        t_out = self.teacher(images_t)

                        if not logged_shapes:
                            s_shapes = {k: tuple(v.shape) for k, v in s_out["stages"].items()}
                            t_shapes = {k: tuple(v.shape) for k, v in t_out["stages"].items()}
                            logger.info(
                                f"[Online Tap Shapes Verified] "
                                f"Student logits={tuple(s_out['logits'].shape)}, pre_logits={tuple(s_out['pre_logits'].shape)}, stages={s_shapes} | "
                                f"Teacher logits={tuple(t_out['logits'].shape)}, pre_logits={tuple(t_out['pre_logits'].shape)}, stages={t_shapes}"
                            )
                            logged_shapes = True

                        loss_s_task = self._compute_task_loss(s_out["logits"], targets_a, targets_b, lam, mixed)
                        loss_t_task = self._compute_task_loss(t_out["logits"], targets_a, targets_b, lam, mixed)

                        loss_s_kd, loss_t_kd, _ = self.distiller(
                            s_out=s_out,
                            t_out=t_out,
                            targets_a=targets_a,
                            targets_b=targets_b if mixed else None,
                            lam=lam,
                            epoch=epoch,
                        )
                        # Peer targets are detached inside distiller, so combined backward is strictly decoupled
                        total_loss = (loss_s_task + loss_s_kd) + (loss_t_task + loss_t_kd)

                    self.scaler.scale(total_loss).backward()
                    self.scaler.step(self.student_optimizer)
                    self.scaler.step(self.teacher_optimizer)
                    self.scaler.update()

                    if self.student_scheduler is not None and self._step_s_per_batch:
                        self.student_scheduler.step()
                    if self.teacher_scheduler is not None and self._step_t_per_batch:
                        self.teacher_scheduler.step()

                    bs = targets.size(0)
                    sum_s_task += float(loss_s_task.item()) * bs
                    sum_s_kd += float(loss_s_kd.item()) * bs
                    sum_t_task += float(loss_t_task.item()) * bs
                    sum_t_kd += float(loss_t_kd.item()) * bs
                    n_samples += bs

                lr_s = self.student_optimizer.param_groups[0]["lr"]
                lr_t = self.teacher_optimizer.param_groups[0]["lr"]
                if self.student_scheduler is not None and not self._step_s_per_batch:
                    self.student_scheduler.step()
                if self.teacher_scheduler is not None and not self._step_t_per_batch:
                    self.teacher_scheduler.step()

                val_s = evaluate_model(
                    self.student, self.val_loader, self.task_criterion, self.device, image_key="image_student"
                )
                val_t = evaluate_model(
                    self.teacher, self.val_loader, self.task_criterion, self.device, image_key="image_teacher"
                )
                elapsed = time.time() - t0

                avg_s_task = sum_s_task / max(1, n_samples)
                avg_s_kd = sum_s_kd / max(1, n_samples)
                avg_t_task = sum_t_task / max(1, n_samples)
                avg_t_kd = sum_t_kd / max(1, n_samples)

                writer.writerow(
                    {
                        "epoch": epoch + 1,
                        "lr_student": f"{lr_s:.6e}",
                        "lr_teacher": f"{lr_t:.6e}",
                        "train_s_task": f"{avg_s_task:.6f}",
                        "train_s_kd": f"{avg_s_kd:.6f}",
                        "train_t_task": f"{avg_t_task:.6f}",
                        "train_t_kd": f"{avg_t_kd:.6f}",
                        "val_loss": f"{val_s['loss']:.6f}",
                        "val_acc": f"{val_s['accuracy']:.6f}",
                        "val_precision": f"{val_s['precision_macro']:.6f}",
                        "val_recall": f"{val_s['recall_macro']:.6f}",
                        "val_f1": f"{val_s['f1_macro']:.6f}",
                        "teacher_val_acc": f"{val_t['accuracy']:.6f}",
                        "teacher_val_f1": f"{val_t['f1_macro']:.6f}",
                        "epoch_sec": f"{elapsed:.2f}",
                    }
                )
                hf.flush()

                monitored = val_s["accuracy"] if self.cfg.monitor == "accuracy" else val_s["loss"]
                if self._is_better(monitored, best_metric):
                    best_metric = monitored
                    best_epoch = epoch + 1
                    best_val_metrics = dict(val_s)
                    no_improve_epochs = 0
                    self._save_student_checkpoint(best_ckpt_path, epoch=best_epoch, best_metric=best_metric)
                    mark = " *"
                else:
                    no_improve_epochs += 1
                    mark = ""

                logger.info(
                    f"Online Fold {self.fold_index:02d} | Ep {epoch + 1:03d}/{self.cfg.epochs:03d} | "
                    f"LR(S={lr_s:.2e}, T={lr_t:.2e}) | "
                    f"S(task={avg_s_task:.3f}, kd={avg_s_kd:.3f}) T(task={avg_t_task:.3f}, kd={avg_t_kd:.3f}) | "
                    f"S_Val={val_s['accuracy'] * 100:.2f}%/{val_s['f1_macro'] * 100:.2f}% | "
                    f"T_Val={val_t['accuracy'] * 100:.2f}%/{val_t['f1_macro'] * 100:.2f}% | "
                    f"{elapsed:.1f}s{mark}"
                )

                if self.cfg.early_stopping and no_improve_epochs >= self.cfg.patience:
                    logger.info(
                        f"Early stopping triggered at epoch {epoch + 1} "
                        f"(student best_epoch={best_epoch}, patience={self.cfg.patience})."
                    )
                    break

        # Reload best Student-only checkpoint for Test evaluation
        ckpt = torch.load(best_ckpt_path, map_location=self.device, weights_only=False)
        self.student.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.student.eval()

        test_s = evaluate_model(
            self.student, self.test_loader, self.task_criterion, self.device, image_key="image_student"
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
            "Accuracy Test": round(test_s["accuracy"], 6),
            "Precision Test (Macro)": round(test_s["precision_macro"], 6),
            "Recall Test (Macro)": round(test_s["recall_macro"], 6),
            "F1-score Test (Macro)": round(test_s["f1_macro"], 6),
        }
        write_fold_summary_csv(summary_row, self.fold_ckpt_dir / "summary.csv")
        logger.info(
            f"[Online Fold {self.fold_index:02d} DONE] Best Ep={best_epoch} | "
            f"Params={params_m:.2f}M, GFLOPs={gflops:.2f} | "
            f"Student Val={best_val_metrics['accuracy'] * 100:.2f}%/{best_val_metrics['f1_macro'] * 100:.2f}% | "
            f"Student Test={test_s['accuracy'] * 100:.2f}%/{test_s['f1_macro'] * 100:.2f}%"
        )
        return summary_row
