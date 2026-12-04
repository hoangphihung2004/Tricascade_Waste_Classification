import csv
import logging
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import torch

from configs.schema import StudentConfig
from data.splitter import CLASS_NAMES
from models.feature_extractor import KDModelExtractor

logger = logging.getLogger(__name__)


def _resolve_student_weights_root(student_cfg: StudentConfig, kd_root: Path) -> Path:
    p = Path(student_cfg.warm_start_local_dir)
    if not p.is_absolute():
        p = kd_root / p
    return p.resolve()


def _strip_state_dict_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    prefixes = ("module.backbone.model.", "backbone.model.", "module.model.", "model.")
    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        new_k = k
        for pfx in prefixes:
            if new_k.startswith(pfx):
                new_k = new_k[len(pfx):]
                break
        cleaned[new_k] = v
    return cleaned


def _read_expected_val_acc(fold_dir: Path) -> Optional[float]:
    summary_csv = fold_dir / "summary.csv"
    if not summary_csv.is_file():
        return None
    try:
        with summary_csv.open("r", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if rows and "Accuracy Val" in rows[0]:
            return float(rows[0]["Accuracy Val"])
    except Exception as exc:
        logger.warning(f"Could not read Student warm-start summary.csv at '{summary_csv}': {exc}")
    return None


def ensure_student_warmstart_weights(
    student_cfg: StudentConfig,
    folds: List[int],
    kd_root: Path,
) -> Path:
    """
    Auto-download standalone trained MobileViTXXS (124x124, LDAM+Cosine+Mixup/CutMix)
    checkpoints for all requested folds from HF `teacher_ldam` (0% leakage per fold).
    """
    weights_root = _resolve_student_weights_root(student_cfg, kd_root)
    weights_root.mkdir(parents=True, exist_ok=True)

    missing_folds = [
        f for f in sorted(set(folds)) if not (weights_root / f"fold_{f:02d}" / "image_best.pt").is_file()
    ]
    if not missing_folds:
        logger.info(f"All {len(folds)} Student warm-start checkpoints already cached at '{weights_root}'.")
        return weights_root

    if not student_cfg.warm_start_auto_download:
        raise FileNotFoundError(
            f"Missing Student warm-start checkpoints for folds {missing_folds} under '{weights_root}' "
            f"and student.warm_start_auto_download=False."
        )

    from huggingface_hub import hf_hub_download

    tmp_dir = weights_root / "_tmp_zips"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        f"Auto-downloading Student warm-start zip '{student_cfg.warm_start_hf_filename}' "
        f"from HF {student_cfg.warm_start_hf_repo_id} @ {student_cfg.warm_start_hf_revision}..."
    )
    zip_path = Path(
        hf_hub_download(
            repo_id=student_cfg.warm_start_hf_repo_id,
            filename=student_cfg.warm_start_hf_filename,
            repo_type=student_cfg.warm_start_hf_repo_type,
            revision=student_cfg.warm_start_hf_revision,
            local_dir=str(tmp_dir),
        )
    )

    target_names = {f"fold_{f:02d}" for f in missing_folds}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            parts = member.replace("\\", "/").split("/")
            matched_fold = next((part for part in parts if part in target_names), None)
            if matched_fold is None:
                continue
            fname = parts[-1]
            if fname not in ("image_best.pt", "summary.csv"):
                continue
            out_dir = weights_root / matched_fold
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / fname
            with zf.open(member, "r") as src, out_path.open("wb") as dst:
                dst.write(src.read())
            logger.info(f"Extracted Student warm-start file -> {out_path}")

    if student_cfg.warm_start_cleanup_zip and zip_path.is_file():
        try:
            zip_path.unlink()
        except OSError as exc:
            logger.warning(f"Could not delete temporary Student zip '{zip_path}': {exc}")

    still_missing = [
        f for f in sorted(set(folds)) if not (weights_root / f"fold_{f:02d}" / "image_best.pt").is_file()
    ]
    if still_missing:
        raise FileNotFoundError(
            f"Failed to obtain Student warm-start checkpoints for folds {still_missing} under '{weights_root}'."
        )

    logger.info(f"All Student warm-start checkpoints verified locally at '{weights_root}'.")
    return weights_root


def load_student_warmstart_weights(
    student: KDModelExtractor,
    student_cfg: StudentConfig,
    fold_index: int,
    kd_root: Path,
) -> Optional[float]:
    """
    Load standalone fold_k Student checkpoint into `student.model` with strict=True.
    Returns expected Val Accuracy from fold_k/summary.csv if available.
    """
    weights_root = _resolve_student_weights_root(student_cfg, kd_root)
    fold_dir = weights_root / f"fold_{fold_index:02d}"
    ckpt_path = fold_dir / "image_best.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Student warm-start checkpoint not found for fold_{fold_index:02d}: '{ckpt_path}'."
        )

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "class_names" in checkpoint:
        if list(checkpoint["class_names"]) != CLASS_NAMES:
            raise RuntimeError(f"Student warm-start class_names mismatch in fold_{fold_index:02d}!")

    raw_sd = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    cleaned_sd = _strip_state_dict_prefix(raw_sd)
    student.model.load_state_dict(cleaned_sd, strict=True)

    expected_val_acc = _read_expected_val_acc(fold_dir)
    logger.info(
        f"Warm-started Student MobileViTXXS fold_{fold_index:02d} (strict=True) from '{ckpt_path}' | "
        f"Standalone Val Acc={f'{expected_val_acc * 100:.2f}%' if expected_val_acc is not None else 'N/A'}"
    )
    return expected_val_acc
