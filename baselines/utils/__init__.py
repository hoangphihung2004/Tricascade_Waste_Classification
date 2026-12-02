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
        WasteLogitAdjustedCELoss,
        apply_mixup_cutmix,
        build_loss_criterion,
        build_lr_scheduler,
        compute_drw_weights,
        compute_ldam_margins,
        compute_log_prior,
        replace_classifier_with_cosine_head,
    )

    __all__.extend(
        [
            "ImageEvaluator",
            "InferenceTimer",
            "profile_model_complexity",
            "NormedLinear",
            "WasteCELoss",
            "WasteLogitAdjustedCELoss",
            "WasteLDAMLoss",
            "compute_log_prior",
            "compute_ldam_margins",
            "compute_drw_weights",
            "replace_classifier_with_cosine_head",
            "build_loss_criterion",
            "build_lr_scheduler",
            "apply_mixup_cutmix",
        ]
    )
except ImportError:
    pass
