import logging
import os
import zipfile
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Set

from config import ArtifactUploadConfig, TrainConfig

logger = logging.getLogger(__name__)

EXCLUDED_ZIP_DIRS = {
    ".git",
    ".idea",
    ".vscode",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    "ENV",
    "Tricascade_Waste_Dataset",
    "Results",
}
EXCLUDED_ZIP_SUFFIXES = {".pdf", ".zip", ".tar", ".gz", ".pyc", ".pyo"}


def safe_filename_part(value: str) -> str:
    safe_chars = [c if (c.isascii() and (c.isalnum() or c in ("-", "_", "."))) else "_" for c in str(value)]
    return "".join(safe_chars).strip("._-") or "unknown"


def format_folds_tag(run_folds: List[int], num_folds: int, evaluation_mode: str) -> str:
    if evaluation_mode == "holdout":
        return "holdout"
    if len(run_folds) == num_folds and run_folds == list(range(num_folds)):
        return f"cv{num_folds}_all"
    if len(run_folds) == 1:
        return f"cv{num_folds}_fold_{run_folds[0]:02d}"
    return f"cv{num_folds}_folds_{run_folds[0]:02d}-{run_folds[-1]:02d}"


def build_artifact_filename(
    config: TrainConfig,
    run_folds: List[int],
    timestamp: str,
    suffix: str = ".zip",
) -> str:
    suffix = suffix if suffix.startswith(".") else f".{suffix}"
    folds_tag = format_folds_tag(
        run_folds=run_folds,
        num_folds=config.dataset_splitter.num_folds,
        evaluation_mode=config.dataset_splitter.evaluation_mode,
    )
    parts = [
        config.model.backbone,
        folds_tag,
        f"monitor-{config.monitor}",
    ]
    if hasattr(config, "loss"):
        if config.loss.type == "class_balanced":
            cb_tag = f"cb-{config.loss.cb_variant}-b{config.loss.cb_beta:g}"
            if config.loss.cb_variant == "focal":
                cb_tag += f"-g{config.loss.cb_gamma:g}"
            parts.append(cb_tag)
        elif config.loss.type == "logit_adjusted_ce":
            parts.append(f"la-t{config.loss.tau:g}")
        elif config.loss.type != "ce":
            parts.append(f"loss-{config.loss.type}")
        if config.loss.label_smoothing > 0.0:
            parts.append(f"ls{config.loss.label_smoothing:g}")
    if hasattr(config, "scheduler") and config.scheduler.type != "constant":
        parts.append(f"cos-w{config.scheduler.warmup_epochs}")
    if hasattr(config, "augmentation"):
        aug_tags = []
        if config.augmentation.mixup_alpha > 0.0:
            aug_tags.append(f"mix{config.augmentation.mixup_alpha:g}")
        if config.augmentation.cutmix_alpha > 0.0:
            aug_tags.append(f"cut{config.augmentation.cutmix_alpha:g}")
        if aug_tags:
            parts.append("-".join(aug_tags))
    parts.extend(
        [
            f"img{config.image_features.image_size}",
            timestamp,
        ]
    )
    stem = "_".join(safe_filename_part(p) for p in parts)
    return f"{stem}{suffix}"


def zip_source_and_results(
    source_dir: str,
    zip_path: str,
    active_model_name: str,
    run_folds: List[int],
    evaluation_mode: str,
) -> Path:
    """
    Zip BOTH source code (baselines/, README.md, .gitignore) AND the checkpoints/results
    produced by the current run (active model & executed folds + cv_summary/OOF CM if present).
    Strictly excludes Tricascade_Waste_Dataset/, .git/, __pycache__/, .venv/, *.pdf, *.zip.
    """
    source_path = Path(source_dir).resolve()
    output_path = Path(zip_path).resolve()

    if not source_path.is_dir():
        raise FileNotFoundError(f"Artifact source_dir not found: '{source_path}'")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    allowed_fold_names: Set[str] = {f"fold_{idx:02d}" for idx in run_folds}
    file_count = 0

    logger.info("==================================================")
    logger.info(f"Creating artifact zip (source code + results) from: '{source_path}'")
    logger.info(f"Output zip path:                                     '{output_path}'")
    logger.info("==================================================")

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(source_path.rglob("*")):
            if not file_path.is_file():
                continue

            resolved_file = file_path.resolve()
            if resolved_file == output_path:
                continue

            rel_parts = file_path.relative_to(source_path).parts
            if any(part in EXCLUDED_ZIP_DIRS for part in rel_parts):
                continue
            if file_path.suffix.lower() in EXCLUDED_ZIP_SUFFIXES:
                continue

            # Filter checkpoint/ so we only pack the active model & executed folds (plus CV summaries)
            if "checkpoint" in rel_parts:
                ckpt_idx = rel_parts.index("checkpoint")
                sub_parts = rel_parts[ckpt_idx + 1 :]
                if not sub_parts or sub_parts[0] != active_model_name:
                    continue
                if evaluation_mode == "cross_validation" and len(sub_parts) >= 2:
                    second = sub_parts[1]
                    if second.startswith("fold_") and second not in allowed_fold_names:
                        continue

            zf.write(resolved_file, arcname=file_path.relative_to(source_path).as_posix())
            file_count += 1

    size_mb = output_path.stat().st_size / (1024 ** 2)
    logger.info(f"Artifact zip created successfully: {file_count:,} files | {size_mb:.2f} MB -> '{output_path}'")
    return output_path


def upload_artifact_if_enabled(
    upload_config: ArtifactUploadConfig,
    config: TrainConfig,
    active_model_name: str,
    run_folds: List[int],
) -> Optional[Path]:
    if not upload_config.enabled:
        logger.info("Artifact upload is disabled. Skipping Hugging Face upload.")
        return None

    if not upload_config.repo_id:
        raise ValueError("artifact_upload.repo_id must be set when artifact_upload.enabled is true.")

    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from huggingface_hub import get_token

            token = get_token()
        except ImportError:
            token = None
    if not token:
        raise EnvironmentError(
            "HF_TOKEN environment variable must be set or Hugging Face CLI login must be active for upload."
        )

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = Path(upload_config.path_in_repo).suffix or ".zip"
    artifact_filename = build_artifact_filename(config, run_folds, timestamp, suffix=suffix)

    output_zip_path = Path(upload_config.zip_path).with_name(artifact_filename)
    artifact_zip = zip_source_and_results(
        source_dir=upload_config.source_dir,
        zip_path=str(output_zip_path),
        active_model_name=active_model_name,
        run_folds=run_folds,
        evaluation_mode=config.dataset_splitter.evaluation_mode,
    )

    revision = upload_config.revision or "baseline"
    if upload_config.create_repo:
        api.create_repo(
            repo_id=upload_config.repo_id,
            repo_type=upload_config.repo_type,
            exist_ok=True,
        )
        if revision != "main":
            api.create_branch(
                repo_id=upload_config.repo_id,
                repo_type=upload_config.repo_type,
                branch=revision,
                exist_ok=True,
            )

    parent = Path(upload_config.path_in_repo).parent
    path_in_repo = artifact_filename if str(parent) == "." else (parent / artifact_filename).as_posix()

    logger.info("==================================================")
    logger.info(f"Uploading artifact to Hugging Face repo: '{upload_config.repo_id}'")
    logger.info(f"  - Repo type:    '{upload_config.repo_type}'")
    logger.info(f"  - Branch:       '{revision}'")
    logger.info(f"  - Path in repo: '{path_in_repo}'")
    logger.info("==================================================")

    api.upload_file(
        path_or_fileobj=str(artifact_zip),
        path_in_repo=path_in_repo,
        repo_id=upload_config.repo_id,
        repo_type=upload_config.repo_type,
        revision=revision,
        commit_message=f"Upload {artifact_filename}",
    )
    logger.info(f"Successfully uploaded '{artifact_filename}' to '{upload_config.repo_id}@{revision}'.")
    return artifact_zip
