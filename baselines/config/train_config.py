import json
import logging
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


logger = logging.getLogger(__name__)

DEFAULT_IMAGE_CACHE_ROOT = "/marimo/image_cache"
VALID_CACHE_MODES = ("ram", "disk", "none")
VALID_MONITOR_MODES = ("loss", "accuracy")
VALID_LOSS_TYPES = ("ce", "grad_adaptive_ce_orig", "grad_adaptive_ce_v2")
VALID_GRAD_SCOPES = ("all", "head")
VALID_WEIGHT_FORMULAS = ("softmax_scaled", "additive_norm")


class LossConfig(BaseModel):
    """Configuration for Dynamic Hard-Class Gradient-Adaptive CE Loss."""

    type: Literal["ce", "grad_adaptive_ce_orig", "grad_adaptive_ce_v2"] = Field(
        default="grad_adaptive_ce_orig",
        description="Loss type: 'ce', 'grad_adaptive_ce_orig' (original proposed), or 'grad_adaptive_ce_v2' (refined).",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        description="Number of hardest classes per mini-batch selected for gradient-adaptive weighting.",
    )
    grad_scope: Literal["all", "head"] = Field(
        default="all",
        description="Parameters used for gradient norm: 'all' (full model) or 'head' (final classifier linear layer).",
    )
    weight_formula: Literal["softmax_scaled", "additive_norm"] = Field(
        default="softmax_scaled",
        description="Weight mapping: 'softmax_scaled' (softmax(g)*K) or 'additive_norm' (1 + lambda*softmax(g/mean(g))).",
    )
    boost_lambda: float = Field(
        default=1.0,
        ge=0.0,
        description="Boost scale lambda for 'additive_norm' formula (ignored for 'softmax_scaled').",
    )
    label_smoothing: float = Field(
        default=0.0,
        ge=0.0,
        lt=1.0,
        description="Optional label smoothing factor in [0.0, 1.0).",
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
    dataset_splitter: SplitterConfig = Field(default_factory=SplitterConfig)
    image_features: ImageFeaturesConfig = Field(default_factory=ImageFeaturesConfig)

    @classmethod
    def from_json(cls, path: str = "config/train_config.json") -> "ImageTrainConfig":
        logger.info(f"Loading training configuration from JSON: '{path}'")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)


TrainConfig = ImageTrainConfig
