import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import torch

ONLINE_KD_ROOT = Path(__file__).resolve().parent
if str(ONLINE_KD_ROOT) not in sys.path:
    sys.path.insert(0, str(ONLINE_KD_ROOT))

from configs import load_online_kd_config, load_upload_config
from data import DualRAMImageCache, DualWasteDataLoader
from engine import OnlineKDTrainer, write_cv_summary_csv
from losses import build_task_criterion
from losses.distillers import build_online_distiller
from models import build_student_extractor, build_teacher_extractor
from utils import seed_everything, upload_online_kd_artifacts


def setup_logging() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Online Cross-Resolution KD Training (10-Fold CV)")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ONLINE_KD_ROOT / "configs" / "online_kd_config.json"),
        help="Path to online_kd_config.json",
    )
    parser.add_argument(
        "--upload-config",
        type=str,
        default=str(ONLINE_KD_ROOT / "configs" / "upload_config.json"),
        help="Path to upload_config.json",
    )
    return parser.parse_args()


def main() -> None:
    setup_logging()
    logger = logging.getLogger("online_kd.main")
    args = parse_args()

    cfg = load_online_kd_config(args.config)
    upload_cfg = load_upload_config(args.upload_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    folds_to_run: List[int] = (
        sorted(set(cfg.dataset_splitter.selected_folds))
        if cfg.dataset_splitter.selected_folds
        else list(range(cfg.dataset_splitter.num_folds))
    )

    logger.info("============================================================")
    logger.info(f"Online Cross-Resolution KD | Method: {cfg.kd.method.upper()} (mutual={cfg.kd.mutual})")
    logger.info(
        f"  Teacher: {cfg.teacher.backbone} ({cfg.teacher.image_size}x{cfg.teacher.image_size}, "
        f"lr={cfg.teacher.learning_rate}, sched={cfg.teacher.scheduler.type})"
    )
    logger.info(
        f"  Student: {cfg.student.backbone} ({cfg.student.image_size}x{cfg.student.image_size}, "
        f"lr={cfg.student.learning_rate}, sched={cfg.student.scheduler.type})"
    )
    logger.info(f"  Task Loss: {cfg.loss.type} (cosine_head={cfg.loss.use_cosine_head}, scale={cfg.loss.scale})")
    logger.info(f"  Folds: {folds_to_run} | Device: {device} | AMP={cfg.use_amp}")
    logger.info("============================================================")

    shared_ram_cache = None
    if cfg.cache_mode == "ram":
        shared_ram_cache = DualRAMImageCache(
            dataset_path=cfg.dataset_splitter.dataset_path,
            teacher_size=cfg.teacher.image_size,
            student_size=cfg.student.image_size,
        )

    run_dir = (
        ONLINE_KD_ROOT / cfg.ckpt_dir / f"{cfg.student.backbone.lower()}_online_kd_{cfg.kd.method.lower()}"
    ).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "online_kd_config_snapshot.json").open("w", encoding="utf-8") as f:
        json.dump(cfg.model_dump(), f, indent=2, ensure_ascii=False)

    fold_rows: List[Dict[str, object]] = []
    for fold_idx in folds_to_run:
        seed_everything(cfg.seed + fold_idx)

        data_mgr = DualWasteDataLoader(
            cfg=cfg,
            fold_index=fold_idx,
            shared_ram_cache=shared_ram_cache,
        )
        train_loader = data_mgr.get_dataloader("train", shuffle=True, drop_last=False)
        val_loader = data_mgr.get_dataloader("val", shuffle=False, drop_last=False)
        test_loader = data_mgr.get_dataloader("test", shuffle=False, drop_last=False)

        student = build_student_extractor(cfg.student, cfg.loss)
        teacher = build_teacher_extractor(cfg.teacher, cfg.loss)

        train_labels = [int(r["label"]) for r in data_mgr.splits["train"]]
        task_criterion = build_task_criterion(
            loss_cfg=cfg.loss,
            train_labels=train_labels,
            num_classes=cfg.student.num_classes,
            device=device,
        )
        distiller = build_online_distiller(
            kd_cfg=cfg.kd,
            student_stage_channels=student.stage_channels,
            teacher_stage_channels=teacher.stage_channels,
            student_pre_logits_dim=student.pre_logits_dim,
            teacher_pre_logits_dim=teacher.pre_logits_dim,
        )

        trainer = OnlineKDTrainer(
            cfg=cfg,
            fold_index=fold_idx,
            student=student,
            teacher=teacher,
            task_criterion=task_criterion,
            distiller=distiller,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            fold_ckpt_dir=run_dir / f"fold_{fold_idx:02d}",
            device=device,
        )
        summary_row = trainer.fit()
        fold_rows.append(summary_row)

        del trainer, distiller, task_criterion, teacher, student
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write_cv_summary_csv(fold_rows, run_dir / "cv_summary.csv")
    logger.info(f"Saved CV summary -> {run_dir / 'cv_summary.csv'}")

    upload_online_kd_artifacts(upload_cfg=upload_cfg, kd_cfg=cfg, folds_run=folds_to_run)


if __name__ == "__main__":
    main()
