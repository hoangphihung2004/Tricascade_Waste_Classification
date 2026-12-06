from .artifact_uploader import (
    build_artifact_filename,
    format_folds_tag,
    upload_artifact_if_enabled,
    zip_source_and_results,
)
from .early_stopping import EarlyStopping
from .history_logger import SUMMARY_HEADERS, HistoryLogger

__all__ = [
    "build_artifact_filename",
    "format_folds_tag",
    "upload_artifact_if_enabled",
    "zip_source_and_results",
    "EarlyStopping",
    "SUMMARY_HEADERS",
    "HistoryLogger",
]

try:
    from .evaluate import ImageEvaluator
    from .inference_timer import InferenceTimer, profile_model_complexity
    from .losses import (
        NormedLinear,
        WasteCELoss,
        WasteLDAMLoss,
        apply_mixup_cutmix,
        build_lr_scheduler,
        build_task_criterion,
        replace_classifier_with_cosine_head,
    )

    __all__.extend(
        [
            "ImageEvaluator",
            "InferenceTimer",
            "profile_model_complexity",
            "NormedLinear",
            "WasteCELoss",
            "WasteLDAMLoss",
            "apply_mixup_cutmix",
            "build_lr_scheduler",
            "build_task_criterion",
            "replace_classifier_with_cosine_head",
        ]
    )
except ImportError:
    pass
