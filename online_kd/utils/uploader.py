import logging
import os
import zipfile
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from configs.schema import ArtifactUploadConfig, OnlineKDConfig

logger = logging.getLogger(__name__)

EXCLUDED_DIR_NAMES = {
    ".git",
    ".idea",
    "__pycache__",
    "Results",
    "teacher_weights",
    "Tricascade_Waste_Dataset",
    ".cache",
}


def _format_fold_tag(selected_folds: Optional[List[int]], num_folds: int) -> str:
    if not selected_folds or len(selected_folds) == num_folds:
        return "all"
    ordered = sorted(set(selected_folds))
    if len(ordered) == 1:
        return f"fold_{ordered[0]:02d}"
    if ordered == list(range(ordered[0], ordered[-1] + 1)):
        return f"folds_{ordered[0]:02d}-{ordered[-1]:02d}"
    return "folds_" + "_".join(f"{f:02d}" for f in ordered)


def build_artifact_filename(cfg: OnlineKDConfig, folds_run: List[int]) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fold_tag = _format_fold_tag(folds_run, cfg.dataset_splitter.num_folds)
    kd_tag = cfg.kd.method.lower()
    if kd_tag in ("at", "reviewkd", "fitnet"):
        kd_tag += "-" + "".join(cfg.kd.feature_stages)
    elif kd_tag == "fitnet_pooled":
        kd_tag += f"-{cfg.kd.fitnet_pooled_loss}"
    elif kd_tag == "dkd":
        kd_tag += f"-T{cfg.kd.temperature:g}-a{cfg.kd.dkd_alpha:g}-b{cfg.kd.dkd_beta:g}"
    elif kd_tag == "kd":
        kd_tag += f"-T{cfg.kd.temperature:g}"
    mode_tag = "mutual" if cfg.kd.mutual else "uni"
    return (
        f"{cfg.student.backbone}_online_kd-{kd_tag}_{mode_tag}_ws{cfg.kd.student_kd_weight:g}_"
        f"cv{cfg.dataset_splitter.num_folds}_{fold_tag}_"
        f"t{cfg.teacher.image_size}-s{cfg.student.image_size}_{ts}.zip"
    )


def create_clean_zip(source_dir: Path, zip_path: Path) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()

    file_count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(source_dir):
            dirs[:] = [d for d in dirs if d not in EXCLUDED_DIR_NAMES]
            for fname in files:
                if fname.endswith(".zip") or fname.endswith(".pyc"):
                    continue
                full_path = Path(root) / fname
                rel_path = full_path.relative_to(source_dir)
                zf.write(full_path, arcname=str(rel_path))
                file_count += 1

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    logger.info(f"Created artifact zip '{zip_path}' ({file_count} files, {size_mb:.2f} MB)")
    return zip_path


def upload_online_kd_artifacts(
    upload_cfg: ArtifactUploadConfig,
    kd_cfg: OnlineKDConfig,
    folds_run: List[int],
) -> Optional[str]:
    if not upload_cfg.enabled:
        logger.info("Artifact upload disabled in upload_config.json; skipping.")
        return None

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        logger.warning(f"huggingface_hub not installed; skipping upload: {exc}")
        return None

    source_dir = Path(upload_cfg.source_dir).resolve()
    if not source_dir.is_dir():
        logger.warning(f"Upload source_dir does not exist: '{source_dir}'; skipping upload.")
        return None

    filename = build_artifact_filename(kd_cfg, folds_run)
    zip_path = Path(upload_cfg.zip_path).with_name(filename)
    create_clean_zip(source_dir, zip_path)

    api = HfApi()
    if upload_cfg.create_repo:
        api.create_repo(
            repo_id=upload_cfg.repo_id,
            repo_type=upload_cfg.repo_type,
            exist_ok=True,
        )
    try:
        api.create_branch(
            repo_id=upload_cfg.repo_id,
            repo_type=upload_cfg.repo_type,
            branch=upload_cfg.revision,
            exist_ok=True,
        )
    except Exception as exc:
        logger.warning(f"Branch creation check for '{upload_cfg.revision}': {exc}")

    logger.info(
        f"Uploading '{zip_path.name}' -> {upload_cfg.repo_id} "
        f"(revision='{upload_cfg.revision}')..."
    )
    api.upload_file(
        path_or_fileobj=str(zip_path),
        path_in_repo=filename,
        repo_id=upload_cfg.repo_id,
        repo_type=upload_cfg.repo_type,
        revision=upload_cfg.revision,
        commit_message=f"Upload Online KD results: {filename}",
    )
    logger.info(f"Upload complete: {upload_cfg.repo_id}/{filename} @ {upload_cfg.revision}")
    return filename
