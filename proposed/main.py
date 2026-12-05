import argparse
import copy
import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Optional

# Ensure proposed root is in sys.path
project_root = str(Path(__file__).resolve().parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import torch
import torch.optim as optim

from aggregate_cv import aggregate_cv_summaries
from config import ArtifactUploadConfig, TrainConfig
from dataset import CLASS_NAMES, SharedRAMImageCache, WasteImageDataLoader
from models import MODEL_REGISTRY, ImageModel
from tasks import ImageTrainer
from utils import upload_artifact_if_enabled

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def validate_backbone_config(config: TrainConfig) -> None:
    backbone_name = config.model.backbone
    if backbone_name not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown backbone '{backbone_name}'. Available backbones: {available}.")


def build_backbone(config: TrainConfig):
    validate_backbone_config(config)
    backbone_cls = MODEL_REGISTRY[config.model.backbone]
    return backbone_cls(classes_num=config.model.num_classes, pretrained=config.model.pretrained)


def model_cv_dir(base_ckpt_dir: str, model_name: str) -> str:
    base_dir = base_ckpt_dir if base_ckpt_dir else "checkpoint"
    if Path(base_dir).name == model_name:
        return base_dir
    return os.path.join(base_dir, model_name)


def write_runtime_config(config: TrainConfig, output_path: str) -> str:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(config.model_dump(), f, indent=2)
    return str(path)


def run_single_fold_training(
    config: TrainConfig,
    train_config_path: str,
    device: torch.device,
    fold_index: Optional[int],
    shared_ram_cache: Optional[SharedRAMImageCache] = None,
) -> tuple[str, str]:
    fold_seed = config.seed + (fold_index if fold_index is not None else 0)
    seed_everything(fold_seed)

    loader_manager = WasteImageDataLoader(
        batch_size=config.batch_size,
        dataloader_workers=config.dataloader_workers,
        prefetch_factor=config.prefetch_factor,
        cache_mode=config.cache_mode,
        image_cache_dir=config.image_cache_dir,
        image_size=config.image_features.image_size,
        seed=fold_seed,
        splitter_config=config.dataset_splitter,
        shared_ram_cache=shared_ram_cache,
    )

    train_loader = loader_manager.get_dataloader(split="train", shuffle=True, drop_last=False)
    val_loader = loader_manager.get_dataloader(split="val", shuffle=False)
    test_loader = loader_manager.get_dataloader(split="test", shuffle=False)

    # Re-seed right before backbone construction so classifier head weight init is identical across runs
    seed_everything(fold_seed)
    backbone = build_backbone(config)
    model = ImageModel(backbone=backbone).to(device)
    model_name = model.get_name()

    if config.dataset_splitter.evaluation_mode == "cross_validation":
        fold_dir = os.path.join(model_cv_dir(config.ckpt_dir, model_name), f"fold_{fold_index:02d}")
        config.ckpt_dir = fold_dir
        runtime_cfg_path = write_runtime_config(config, os.path.join(fold_dir, "fold_train_config.json"))
    else:
        runtime_cfg_path = train_config_path

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    trainer = ImageTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        config=config,
        device=device,
        optimizer=optimizer,
        train_config_path=runtime_cfg_path,
        class_names=CLASS_NAMES,
    )
    trainer.fit()

    if config.dataset_splitter.evaluation_mode == "cross_validation":
        return config.ckpt_dir, model_name
    return os.path.join(config.ckpt_dir if config.ckpt_dir else "checkpoint", model_name), model_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TriCascade 36-Class Waste Proposed MobileViT Architecture Ablation (Baseline CE Protocol)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(Path(__file__).resolve().parent / "config" / "train_config.json"),
        help="Path to train_config.json",
    )
    parser.add_argument(
        "--upload-config",
        type=str,
        default=str(Path(__file__).resolve().parent / "config" / "artifact_upload_config.json"),
        help="Path to artifact_upload_config.json",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default=None,
        choices=sorted(MODEL_REGISTRY.keys()),
        help="Optional override for model.backbone",
    )
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=None,
        help="Optional override for dataset_splitter.selected_folds (e.g. --folds 0 or --folds 0 1 2)",
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=None,
        help="Optional override for dataset_splitter.dataset_path",
    )
    parser.add_argument(
        "--ckpt-dir",
        type=str,
        default=None,
        help="Optional override for ckpt_dir",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Optional override for image_features.image_size",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_config_path = args.config
    artifact_upload_config_path = args.upload_config

    config = TrainConfig.from_json(train_config_path)
    if args.backbone is not None:
        config.model.backbone = args.backbone
    if args.folds is not None:
        config.dataset_splitter.selected_folds = sorted(set(int(f) for f in args.folds))
    if args.dataset_path is not None:
        config.dataset_splitter.dataset_path = args.dataset_path
    if args.ckpt_dir is not None:
        config.ckpt_dir = args.ckpt_dir
    if args.image_size is not None:
        config.image_features.image_size = int(args.image_size)

    validate_backbone_config(config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if config.dataset_splitter.evaluation_mode == "cross_validation":
        run_folds = (
            list(config.dataset_splitter.selected_folds)
            if config.dataset_splitter.selected_folds is not None
            else list(range(config.dataset_splitter.num_folds))
        )
    else:
        run_folds = [0]

    logger.info("==================================================")
    logger.info("Launching TriCascade 36-Class Proposed MobileViT Training (Baseline CE Protocol):")
    logger.info(f"  - Device:           {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} ({device})")
    logger.info(f"  - Seed (Train/Data):{config.seed} / {config.dataset_splitter.seed} (cuDNN deterministic=True)")
    logger.info(f"  - Backbone:         {config.model.backbone} (pretrained={config.model.pretrained})")
    logger.info(f"  - Image Size:       {config.image_features.image_size}x{config.image_features.image_size} (OpenCV INTER_LINEAR)")
    logger.info(f"  - Cache Mode:       {config.cache_mode}")
    logger.info(f"  - Epochs / Batch:   {config.epochs} / {config.batch_size}")
    logger.info(f"  - LR / WeightDecay: {config.learning_rate} / {config.weight_decay}")
    logger.info(f"  - Monitor Metric:   {config.monitor} (early_stopping={config.early_stopping}, patience={config.patience})")
    logger.info(f"  - Evaluation Mode:  {config.dataset_splitter.evaluation_mode} (num_folds={config.dataset_splitter.num_folds})")
    logger.info(f"  - Selected Folds:   {run_folds}")
    logger.info("==================================================")

    # Shared RAM cache created once and reused across all executed folds
    shared_ram_cache: Optional[SharedRAMImageCache] = None
    if config.cache_mode == "ram":
        shared_ram_cache = SharedRAMImageCache(
            dataset_path=config.dataset_splitter.dataset_path,
            image_size=config.image_features.image_size,
        )

    model_dir: Optional[str] = None
    active_model_name: str = config.model.backbone.lower()

    if config.dataset_splitter.evaluation_mode == "cross_validation":
        for fold_index in run_folds:
            logger.info("==================================================")
            logger.info(f"Starting Stratified 10-Fold CV -> Fold {fold_index:02d} ({fold_index + 1}/{config.dataset_splitter.num_folds})")
            logger.info("==================================================")
            fold_config = copy.deepcopy(config)
            fold_config.dataset_splitter.fold_index = fold_index
            fold_output_dir, active_model_name = run_single_fold_training(
                config=fold_config,
                train_config_path=train_config_path,
                device=device,
                fold_index=fold_index,
                shared_ram_cache=shared_ram_cache,
            )
            model_dir = str(Path(fold_output_dir).parent)

        if model_dir is not None:
            aggregate_cv_summaries(model_dir, num_folds=config.dataset_splitter.num_folds)
    else:
        out_dir, active_model_name = run_single_fold_training(
            config=copy.deepcopy(config),
            train_config_path=train_config_path,
            device=device,
            fold_index=None,
            shared_ram_cache=shared_ram_cache,
        )
        model_dir = out_dir

    if os.path.exists(artifact_upload_config_path):
        artifact_upload_config = ArtifactUploadConfig.from_json(artifact_upload_config_path)
        upload_artifact_if_enabled(
            upload_config=artifact_upload_config,
            config=config,
            active_model_name=active_model_name,
            run_folds=run_folds,
        )
    logger.info("Proposed MobileViT training pipeline finished successfully!")


if __name__ == "__main__":
    main()
