import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


VALID_FEATURE_STAGES = ("s1", "s2", "s3", "s4")
VALID_CACHE_MODES = ("ram", "disk", "none")


class StudentConfig(BaseModel):
    backbone: Literal["MobileViTXXS"] = "MobileViTXXS"
    pretrained: bool = True
    num_classes: int = 36
    image_size: int = 124
    warm_start: bool = True
    warm_start_hf_repo_id: str = "hoangphihung442004/Results_Tricascade_Waste"
    warm_start_hf_repo_type: str = "dataset"
    warm_start_hf_revision: str = "teacher_ldam"
    warm_start_hf_filename: str = (
        "MobileViTXXS_cv10_all_monitor-accuracy_ldam-m0.5-s16_cos-w3_mix0.2-cut1_img124_20261203_165652.zip"
    )
    warm_start_local_dir: str = "student_weights/mobilevit_xxs_124"
    warm_start_auto_download: bool = True
    warm_start_cleanup_zip: bool = True


class TeacherConfig(BaseModel):
    backbone: Literal["MambaOutTiny"] = "MambaOutTiny"
    num_classes: int = 36
    image_size: int = 384
    cosine_scale: float = 16.0
    hf_repo_id: str = "hoangphihung442004/Results_Tricascade_Waste"
    hf_repo_type: str = "dataset"
    hf_revision: str = "teacher_ldam"
    local_weights_dir: str = "teacher_weights/mambaout_tiny_384"
    auto_download: bool = True
    cleanup_downloaded_zips: bool = True
    verify_teacher_on_val: bool = True
    verify_val_tol: float = 0.002  # 0.20% tolerance vs recorded summary.csv


class LossConfig(BaseModel):
    type: Literal["ldam", "ce"] = "ldam"
    use_cosine_head: bool = True
    max_m: float = 0.5
    scale: float = 16.0
    use_drw: bool = False
    drw_start_epoch: int = 5
    drw_beta: float = 0.999
    label_smoothing: float = 0.0


class SchedulerConfig(BaseModel):
    type: Literal["cosine", "onecycle", "constant"] = "onecycle"
    warmup_epochs: int = 3
    min_lr: float = 1e-6
    pct_start: float = 0.05
    div_factor: float = 25.0
    final_div_factor: float = 40.0


class AugmentationConfig(BaseModel):
    mixup_alpha: float = 0.2
    cutmix_alpha: float = 1.0
    mix_prob: float = 0.5


class KDMethodConfig(BaseModel):
    method: str = "none"
    kd_weight: float = 1.0
    kd_warmup_epochs: int = 3
    # Logit KD params (kd_logit)
    temperature: float = 4.0
    dkd_alpha: float = 1.0
    dkd_beta: float = 2.0
    # Relational KD params (kd_relational)
    rkd_w_dist: float = 25.0
    rkd_w_angle: float = 50.0
    # Feature KD params (kd_feature)
    feature_stages: List[str] = Field(default_factory=lambda: ["s2", "s3", "s4"])
    fitnet_pooled_loss: Literal["cosine", "mse"] = "cosine"
    reviewkd_mid_channels: int = 256

    @field_validator("feature_stages")
    @classmethod
    def _validate_stages(cls, v: List[str]) -> List[str]:
        if not v:
            raise ValueError("feature_stages must be non-empty.")
        for s in v:
            if s not in VALID_FEATURE_STAGES:
                raise ValueError(f"Invalid stage '{s}'. Valid stages: {VALID_FEATURE_STAGES}")
        # Preserve canonical shallow->deep order
        order = {name: i for i, name in enumerate(VALID_FEATURE_STAGES)}
        return sorted(dict.fromkeys(v), key=lambda x: order[x])


class SplitterConfig(BaseModel):
    dataset_path: str = "/marimo/Tricascade_Waste_Dataset"
    seed: int = 42
    evaluation_mode: Literal["cross_validation", "holdout"] = "cross_validation"
    split_strategy: Literal["stratified"] = "stratified"
    num_folds: int = 10
    val_ratio_of_dev: float = 1.0 / 9.0
    selected_folds: Optional[List[int]] = None
    use_existing_splits: bool = True
    save_results: bool = True
    fold_index: int = 0


class KDConfig(BaseModel):
    seed: int = 42
    epochs: int = 100
    batch_size: int = 32
    dataloader_workers: int = -1
    prefetch_factor: Optional[int] = None
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    ckpt_dir: str = "checkpoint/"
    monitor: Literal["accuracy", "loss"] = "accuracy"
    early_stopping: bool = True
    patience: int = 15
    delta: float = 0.0
    cache_mode: Literal["ram", "disk", "none"] = "ram"
    image_cache_dir: str = "/marimo/.cache/tricascade_kd_images"

    student: StudentConfig = Field(default_factory=StudentConfig)
    teacher: TeacherConfig = Field(default_factory=TeacherConfig)
    loss: LossConfig = Field(default_factory=LossConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    augmentation: AugmentationConfig = Field(default_factory=AugmentationConfig)
    kd: KDMethodConfig = Field(default_factory=KDMethodConfig)
    dataset_splitter: SplitterConfig = Field(default_factory=SplitterConfig)


class ArtifactUploadConfig(BaseModel):
    enabled: bool = True
    source_dir: str = "/marimo/Tricascade_Waste_Classification"
    zip_path: str = "/marimo/Tricascade_Waste_Classification.zip"
    repo_id: str = "hoangphihung442004/Results_Tricascade_Waste"
    repo_type: str = "dataset"
    revision: str = "kd_base"
    path_in_repo: str = "Tricascade_Waste_Classification.zip"
    create_repo: bool = True


def load_kd_config(path: str | Path) -> KDConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        data: Dict[str, Any] = json.load(f)
    return KDConfig.model_validate(data)


def load_upload_config(path: str | Path) -> ArtifactUploadConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        data: Dict[str, Any] = json.load(f)
    return ArtifactUploadConfig.model_validate(data)
