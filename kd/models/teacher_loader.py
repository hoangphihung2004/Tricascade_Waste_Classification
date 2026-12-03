import csv
import logging
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import timm
import torch

from configs.schema import TeacherConfig
from data.splitter import CLASS_NAMES
from models.cosine_head import replace_classifier_with_cosine_head
from models.feature_extractor import KDModelExtractor

logger = logging.getLogger(__name__)

# Verified Hugging Face Teacher zip manifest on hoangphihung442004/Results_Tricascade_Waste @ teacher_ldam
TEACHER_HF_ZIP_MANIFEST: Dict[str, List[int]] = {
    "MambaOutTiny_cv10_folds_00-01_monitor-accuracy_ldam-m0.5-s16_cos-w3_mix0.2-cut1_img384_20261202_232256.zip": [0, 1],
    "MambaOutTiny_cv10_folds_02-03_monitor-accuracy_ldam-m0.5-s16_cos-w3_mix0.2-cut1_img384_20261202_202519.zip": [2, 3],
    "MambaOutTiny_cv10_folds_04-05_monitor-accuracy_ldam-m0.5-s16_cos-w3_mix0.2-cut1_img384_20261202_235538.zip": [4, 5],
    "MambaOutTiny_cv10_fold_06_monitor-accuracy_ldam-m0.5-s16_cos-w3_mix0.2-cut1_img384_20261202_220448.zip": [6],
    "MambaOutTiny_cv10_fold_07_monitor-accuracy_ldam-m0.5-s16_cos-w3_mix0.2-cut1_img384_20261202_225346.zip": [7],
    "MambaOutTiny_cv10_folds_08-09_monitor-accuracy_ldam-m0.5-s16_cos-w3_mix0.2-cut1_img384_20261202_194200.zip": [8, 9],
}


def _resolve_weights_root(teacher_cfg: TeacherConfig, kd_root: Path) -> Path:
    p = Path(teacher_cfg.local_weights_dir)
    if not p.is_absolute():
        p = kd_root / p
    return p.resolve()


def _extract_folds_from_zip(zip_path: Path, weights_root: Path, target_folds: List[int]) -> None:
    target_names = {f"fold_{f:02d}" for f in target_folds}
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
            logger.info(f"Extracted Teacher file -> {out_path}")


def ensure_teacher_weights(
    teacher_cfg: TeacherConfig,
    folds: List[int],
    kd_root: Path,
) -> Path:
    """
    Ensure Teacher checkpoints (`fold_XX/image_best.pt` + `summary.csv`) exist locally
    for all requested folds, downloading from Hugging Face `teacher_ldam` automatically if missing.
    """
    weights_root = _resolve_weights_root(teacher_cfg, kd_root)
    weights_root.mkdir(parents=True, exist_ok=True)

    missing_folds = [
        f for f in sorted(set(folds)) if not (weights_root / f"fold_{f:02d}" / "image_best.pt").is_file()
    ]
    if not missing_folds:
        logger.info(f"All {len(folds)} Teacher fold checkpoints already cached at '{weights_root}'.")
        return weights_root

    if not teacher_cfg.auto_download:
        raise FileNotFoundError(
            f"Missing Teacher checkpoints for folds {missing_folds} under '{weights_root}' "
            f"and teacher.auto_download=False."
        )

    from huggingface_hub import hf_hub_download

    needed_zips: List[Tuple[str, List[int]]] = []
    missing_set = set(missing_folds)
    for zip_name, zip_folds in TEACHER_HF_ZIP_MANIFEST.items():
        overlap = [f for f in zip_folds if f in missing_set]
        if overlap:
            needed_zips.append((zip_name, overlap))

    tmp_zip_dir = weights_root / "_tmp_zips"
    tmp_zip_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        f"Auto-downloading {len(needed_zips)} Teacher zip(s) from HF "
        f"{teacher_cfg.hf_repo_id} @ {teacher_cfg.hf_revision} for folds {missing_folds}..."
    )
    for zip_name, overlap_folds in needed_zips:
        logger.info(f"Downloading '{zip_name}' (folds {overlap_folds})...")
        downloaded = Path(
            hf_hub_download(
                repo_id=teacher_cfg.hf_repo_id,
                filename=zip_name,
                repo_type=teacher_cfg.hf_repo_type,
                revision=teacher_cfg.hf_revision,
                local_dir=str(tmp_zip_dir),
            )
        )
        _extract_folds_from_zip(downloaded, weights_root, overlap_folds)
        if teacher_cfg.cleanup_downloaded_zips and downloaded.is_file():
            try:
                downloaded.unlink()
            except OSError as exc:
                logger.warning(f"Could not delete temporary zip '{downloaded}': {exc}")

    still_missing = [
        f for f in sorted(set(folds)) if not (weights_root / f"fold_{f:02d}" / "image_best.pt").is_file()
    ]
    if still_missing:
        raise FileNotFoundError(
            f"Failed to obtain Teacher checkpoints for folds {still_missing} under '{weights_root}'."
        )

    logger.info(f"All Teacher checkpoints verified locally at '{weights_root}'.")
    return weights_root


def _strip_state_dict_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Strip wrapper prefixes ('backbone.model.', 'model.', 'module.') to match raw timm model."""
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
        logger.warning(f"Could not read Teacher summary.csv at '{summary_csv}': {exc}")
    return None


def load_teacher_extractor(
    teacher_cfg: TeacherConfig,
    fold_index: int,
    kd_root: Path,
    device: torch.device,
) -> Tuple[KDModelExtractor, Optional[float]]:
    """
    Load frozen fold_k Teacher (MambaOutTiny + NormedLinear scale=16.0) with strict=True.
    Returns (teacher_extractor, expected_val_accuracy_from_summary_or_ckpt).
    """
    weights_root = _resolve_weights_root(teacher_cfg, kd_root)
    fold_dir = weights_root / f"fold_{fold_index:02d}"
    ckpt_path = fold_dir / "image_best.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Teacher checkpoint not found for fold_{fold_index:02d}: '{ckpt_path}'. "
            f"Call ensure_teacher_weights() first."
        )

    raw_teacher = timm.create_model(
        "mambaout_tiny",
        pretrained=False,
        num_classes=teacher_cfg.num_classes,
    )
    replaced, desc = replace_classifier_with_cosine_head(
        raw_teacher,
        num_classes=teacher_cfg.num_classes,
        scale=teacher_cfg.cosine_scale,
    )
    if not replaced:
        raise RuntimeError(f"Failed to install Cosine head on Teacher: {desc}")

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "class_names" in checkpoint:
        ckpt_classes = list(checkpoint["class_names"])
        if ckpt_classes != CLASS_NAMES:
            raise RuntimeError(
                f"Teacher class_names mismatch in fold_{fold_index:02d}! "
                f"Cannot distill with mismatched label ordering."
            )

    raw_sd = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    cleaned_sd = _strip_state_dict_prefix(raw_sd)
    raw_teacher.load_state_dict(cleaned_sd, strict=True)

    raw_teacher.to(device)
    raw_teacher.eval()
    for p in raw_teacher.parameters():
        p.requires_grad = False

    expected_val_acc = _read_expected_val_acc(fold_dir)
    if expected_val_acc is None and isinstance(checkpoint, dict) and checkpoint.get("monitor") == "accuracy":
        bm = checkpoint.get("best_metric")
        if bm is not None:
            expected_val_acc = float(bm)

    extractor = KDModelExtractor(
        raw_teacher,
        backbone_type="MambaOutTiny",
        num_classes=teacher_cfg.num_classes,
    )
    extractor.eval()
    logger.info(
        f"Loaded & frozen Teacher MambaOutTiny fold_{fold_index:02d} (strict=True) "
        f"from '{ckpt_path}' | Expected Val Acc="
        f"{f'{expected_val_acc * 100:.2f}%' if expected_val_acc is not None else 'N/A'}"
    )
    return extractor, expected_val_acc
