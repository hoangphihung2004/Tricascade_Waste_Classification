import json
import logging
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


logger = logging.getLogger(__name__)

DEFAULT_IMAGE_CACHE_ROOT = "/marimo/image_cache"
VALID_CACHE_MODES = ("ram", "disk", "none")
VALID_MONITOR_MODES = ("loss", "accuracy")
VALID_LOSS_TYPES = ("ce", "logit_adjusted_ce", "ldam")
VALID_SCHEDULER_TYPES = ("constant", "cosine")


class LossConfig(BaseModel):
    """Loss configuration supporting Standard CE, Logit-Adjusted CE, and LDAM + Cosine Head."""

    type: Literal["ce", "logit_adjusted_ce", "ldam"] = Field(
        default="ldam",
        description="Loss type: 'ce', 'logit_adjusted_ce', or 'ldam'.",
    )
    tau: float = Field(
        default=0.0,
        ge=0.0,
        description="Logit adjustment strength tau (used when type='logit_adjusted_ce').",
    )
    use_cosine_head: bool = Field(
        default=True,
        description="Replace final linear classifier with NormedLinear (Cosine Classifier) when type='ldam'.",
    )
    max_m: float = Field(
        default=0.5,
        gt=0.0,
        description="Maximum angular margin m_max assigned to the rarest class for LDAM.",
    )
    scale: float = Field(
        default=16.0,
        gt=0.0,
        description="Cosine logit scaling factor s for LDAM (16.0 tuned for 36-class pretrained backbones).",
    )
    use_drw: bool = Field(
        default=False,
        description="Enable Deferred Re-Weighting (DRW) for LDAM.",
    )
    drw_start_epoch: int = Field(
        default=5,
        ge=1,
        description="1-based epoch to activate DRW class weights when use_drw=True.",
    )
    drw_beta: float = Field(
        default=0.999,
        gt=0.0,
        lt=1.0,
        description="Effective number beta for DRW weights.",
    )
    label_smoothing: float = Field(
        default=0.0,
        ge=0.0,
        lt=1.0,
        description="Optional label smoothing factor in [0.0, 1.0).",
    )


class SchedulerConfig(BaseModel):
    """Learning rate scheduler configuration for progressive ablation."""

    type: Literal["constant", "cosine"] = Field(
        default="constant",
        description="LR schedule: 'constant' (fixed LR) or 'cosine' (linear warmup + CosineAnnealingLR).",
    )
    warmup_epochs: int = Field(
        default=3,
        ge=0,
        description="Number of linear warmup epochs when type='cosine'.",
    )
    min_lr: float = Field(
        default=1e-6,
        ge=0.0,
        description="Minimum learning rate at the end of cosine decay.",
    )


class AugmentationConfig(BaseModel):
    """Batch-level Mixup / CutMix augmentation switches (disabled when alphas are 0.0)."""

    mixup_alpha: float = Field(
        default=0.0,
        ge=0.0,
        description="Beta distribution alpha for Mixup (0.0 disables Mixup; typical: 0.2 or 0.4).",
    )
    cutmix_alpha: float = Field(
        default=0.0,
        ge=0.0,
        description="Beta distribution alpha for CutMix (0.0 disables CutMix; typical: 1.0).",
    )
    mix_prob: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Probability of applying Mixup/CutMix to a training batch when enabled.",
    )


class ImageFeaturesConfig(BaseModel):
    """Input image preprocessing parameters."""

    image_size: int = Field(
        default=224,
        gt=0,
        description="Target square width and height (ImageNet standard: 224).",
    )


class ModelConfig(BaseModel):
    """Backbone selection parameters."""

    backbone: str = Field(
        default="ConvNeXtTiny",
        description="Backbone class name registered in baselines.main.MODEL_REGISTRY.",
    )
    pretrained: bool = Field(
        default=True,
        description="Whether to load ImageNet pretrained weights.",
    )
    num_classes: int = Field(
        default=36,
        gt=1,
        description="Number of target waste classes (36).",
    )


class SplitterConfig(BaseModel):
    """Stratified 10-Fold Cross-Validation (80:10:10) dataset splitter settings."""

    dataset_path: str = Field(
        default="/marimo/Tricascade_Waste_Dataset",
        description="Path to the root TriCascade Waste Dataset directory containing 36 class folders.",
    )
    seed: int = Field(
        default=42,
        ge=0,
        description="Random seed for reproducible Stratified 10-Fold outer and inner splits.",
    )
    evaluation_mode: Literal["cross_validation", "holdout"] = Field(
        default="cross_validation",
        description="Evaluation mode: 'cross_validation' (10-fold CV) or 'holdout' (single 80:10:10 split).",
    )
    split_strategy: Literal["stratified"] = Field(
        default="stratified",
        description="Stratified splitting strategy preserving class proportions across all 36 classes.",
    )
    num_folds: int = Field(
        default=10,
        ge=2,
        description="Number of outer stratified folds (default: 10 so each test fold is 10% of the dataset).",
    )
    val_ratio_of_dev: float = Field(
        default=1.0 / 9.0,
        gt=0.0,
        lt=1.0,
        description="Fraction of the 9-fold dev set assigned to validation (1/9 of 90% = 10% total).",
    )
    selected_folds: Optional[List[int]] = Field(
        default=None,
        description="Fold index or list of fold indices to run (e.g. 0, [0], or [0, 1, 2]). None runs all folds 0..num_folds-1.",
    )
    fold_index: Optional[int] = Field(
        default=None,
        description="Active outer fold index set automatically during CV execution.",
    )
    use_existing_splits: bool = Field(
        default=True,
        description="Load pre-generated splits from <dataset_path>/splits/cv_10fold if present.",
    )
    save_results: bool = Field(
        default=True,
        description="Whether to export split manifests (CSV, JSONL, summary.json).",
    )

    @field_validator("selected_folds", mode="before")
    @classmethod
    def coerce_selected_folds(cls, value):
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("selected_folds must be an integer, a list of integers, or null.")
        if isinstance(value, int):
            return [value]
        return value

    @field_validator("selected_folds")
    @classmethod
    def validate_selected_folds(cls, value: Optional[List[int]], info) -> Optional[List[int]]:
        if value is None:
            return None
        if len(value) == 0:
            raise ValueError("selected_folds cannot be an empty list. Use null to run all folds.")
        num_folds = info.data.get("num_folds", 10)
        deduped = sorted(set(int(f) for f in value))
        for fold in deduped:
            if not 0 <= fold < num_folds:
                raise ValueError(f"Fold index {fold} is outside valid range [0, {num_folds - 1}].")
        return deduped


class ImageTrainConfig(BaseModel):
    """Unified training configuration for 36-class TriCascade Waste Classification."""

    seed: int = Field(
        default=42,
        ge=0,
        description="Random seed for weight initialization, augmentation, DataLoader shuffling, and cuDNN determinism.",
    )
    epochs: int = Field(default=100, gt=0, description="Maximum training epochs per fold.")
    batch_size: int = Field(default=64, gt=0, description="Mini-batch size.")
    dataloader_workers: int = Field(
        default=-1,
        ge=-1,
        description="Number of DataLoader workers (-1 selects automatically matching U_FFIA27K_video).",
    )
    prefetch_factor: Optional[int] = Field(
        default=None,
        description="Prefetch factor per DataLoader worker (None uses PyTorch default).",
    )
    learning_rate: float = Field(default=1e-4, gt=0.0, description="AdamW/Adam initial learning rate.")
    weight_decay: float = Field(default=1e-4, ge=0.0, description="Weight decay for AdamW optimizer.")
    ckpt_dir: str = Field(default="checkpoint/", description="Directory to save fold checkpoints and logs.")
    monitor: Literal["loss", "accuracy"] = Field(
        default="loss",
        description="Validation metric to monitor for best checkpoint & early stopping: 'loss' or 'accuracy'.",
    )
    early_stopping: bool = Field(default=True, description="Enable/disable EarlyStopping.")
    patience: int = Field(default=15, gt=0, description="Early stopping patience epochs.")
    delta: float = Field(default=0.0, ge=0.0, description="Minimum improvement threshold for early stopping.")
    cache_mode: Literal["ram", "disk", "none"] = Field(
        default="ram",
        description="Image cache mode: 'ram' (shared across all folds), 'disk' (.pkl cache), or 'none'.",
    )
    image_cache_dir: str = Field(
        default=DEFAULT_IMAGE_CACHE_ROOT,
        description="Root directory for disk cache when cache_mode='disk'.",
    )

    model: ModelConfig = Field(default_factory=ModelConfig)
    loss: LossConfig = Field(default_factory=LossConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    augmentation: AugmentationConfig = Field(default_factory=AugmentationConfig)
    dataset_splitter: SplitterConfig = Field(default_factory=SplitterConfig)
    image_features: ImageFeaturesConfig = Field(default_factory=ImageFeaturesConfig)

    @classmethod
    def from_json(cls, path: str = "config/train_config.json") -> "ImageTrainConfig":
        logger.info(f"Loading training configuration from JSON: '{path}'")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)


TrainConfig = ImageTrainConfig
