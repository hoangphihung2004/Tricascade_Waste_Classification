import argparse
import copy
import csv
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

KD_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(KD_ROOT))

from configs.schema import LossConfig, SchedulerConfig
from engine.metrics import measure_student_complexity
from losses.task_loss import WasteLDAMLoss, build_lr_scheduler, build_task_criterion
from models.csda import CSDA_PRESETS, build_csda_mobilevit
from models.freqproto_mobilevit import PRESET_VARIANTS, build_freqproto_mobilevit
from models.lk_hla import LKHLA_PRESETS, build_lkhla_mobilevit
from models.ls_gla import LSGLA_PRESETS, build_lsgla_mobilevit
from utils.seed import seed_everything

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("arch_explore")


def _load_split_csv(csv_path: Path, ds_root: Path) -> Tuple[List[Path], List[int]]:
    paths: List[Path] = []
    labels: List[int] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rel = row.get("relative_path") or row.get("rel_path") or row.get("path") or row.get("filepath") or row.get("image_path")
            p = Path(rel)
            if not p.is_absolute():
                p = ds_root / p
            paths.append(p)
            labels.append(int(row["label"]))
    return paths, labels


def _read_resize_124(path: Path, img_size: int = 124) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.shape[0] != img_size or img.shape[1] != img_size:
        img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    return img


class StudentOnlyRAMDataset(Dataset):
    def __init__(self, images: List[np.ndarray], labels: List[int], is_train: bool, img_size: int = 124) -> None:
        self.images = images
        self.labels = labels
        self.is_train = is_train
        if is_train:
            self.tf = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.ToPILImage(),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.tf(self.images[idx]), self.labels[idx]


def apply_mixup_cutmix(
    x: torch.Tensor,
    y: torch.Tensor,
    mix_prob: float = 0.35,
    mixup_alpha: float = 0.2,
    cutmix_alpha: float = 1.0,
):
    if mix_prob <= 0.0 or np.random.rand() > mix_prob:
        return x, y, None, 1.0

    B, _, H, W = x.shape
    perm = torch.randperm(B, device=x.device)
    y_b = y[perm]

    if np.random.rand() < 0.5:
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        x_mix = lam * x + (1.0 - lam) * x[perm]
        return x_mix, y, y_b, lam
    else:
        lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
        cut_rat = np.sqrt(1.0 - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)
        cx = np.random.randint(W)
        cy = np.random.randint(H)
        x1 = np.clip(cx - cut_w // 2, 0, W)
        y1 = np.clip(cy - cut_h // 2, 0, H)
        x2 = np.clip(cx + cut_w // 2, 0, W)
        y2 = np.clip(cy + cut_h // 2, 0, H)
        x_mix = x.clone()
        x_mix[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
        lam = 1.0 - float((x2 - x1) * (y2 - y1)) / float(W * H)
        return x_mix, y, y_b, lam


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    msd = model.state_dict()
    for k, v in ema_model.state_dict().items():
        if v.dtype.is_floating_point:
            v.mul_(decay).add_(msd[k], alpha=1.0 - decay)
        else:
            v.copy_(msd[k])


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    preds_all: List[int] = []
    targets_all: List[int] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        preds_all.extend(logits.argmax(dim=1).cpu().tolist())
        targets_all.extend(y.tolist())
    acc = float(accuracy_score(targets_all, preds_all)) * 100.0
    prec, rec, f1, _ = precision_recall_fscore_support(
        targets_all, preds_all, average="macro", zero_division=0
    )
    return {
        "acc": acc,
        "prec": float(prec) * 100.0,
        "rec": float(rec) * 100.0,
        "f1": float(f1) * 100.0,
        "gap": acc - float(f1) * 100.0,
    }


def main():
    all_variants = list(PRESET_VARIANTS.keys()) + list(LSGLA_PRESETS.keys()) + list(LKHLA_PRESETS.keys()) + list(CSDA_PRESETS.keys())
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=all_variants)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--mix-prob", type=float, default=0.35)
    p.add_argument("--ema-decay", type=float, default=0.998)
    p.add_argument("--use-drw", action="store_true")
    p.add_argument("--drw-start", type=int, default=75)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dataset-path", default="/marimo/Tricascade_Waste_Dataset")
    p.add_argument("--out-dir", default="/marimo/arch_exp")
    args = p.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_root = Path(args.dataset_path)
    fold_dir = ds_root / "splits" / "cv_10fold" / f"fold_{args.fold:02d}"
    out_dir = Path(args.out_dir) / args.variant
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"=== Starting No-KD Arch Experiment: {args.variant} (fold={args.fold}, ep={args.epochs}, drw={args.use_drw}) ===")

    # 1. Fast Student-Only 124x124 RAM Cache
    t0 = time.time()
    tr_paths, tr_labels = _load_split_csv(fold_dir / "train.csv", ds_root)
    va_paths, va_labels = _load_split_csv(fold_dir / "val.csv", ds_root)
    te_paths, te_labels = _load_split_csv(fold_dir / "test.csv", ds_root)

    with ThreadPoolExecutor(max_workers=16) as ex:
        tr_imgs = list(ex.map(_read_resize_124, tr_paths))
        va_imgs = list(ex.map(_read_resize_124, va_paths))
        te_imgs = list(ex.map(_read_resize_124, te_paths))
    logger.info(
        f"Loaded 124x124 RAM cache in {time.time() - t0:.1f}s "
        f"(train={len(tr_imgs)}, val={len(va_imgs)}, test={len(te_imgs)})"
    )

    tr_ds = StudentOnlyRAMDataset(tr_imgs, tr_labels, is_train=True)
    va_ds = StudentOnlyRAMDataset(va_imgs, va_labels, is_train=False)
    te_ds = StudentOnlyRAMDataset(te_imgs, te_labels, is_train=False)

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    # 2. Build model & measure exact complexity
    if args.variant in CSDA_PRESETS:
        cfg = CSDA_PRESETS[args.variant]
        model = build_csda_mobilevit(cfg, pretrained=True)
        is_pgsa = False
    elif args.variant in LKHLA_PRESETS:
        cfg = LKHLA_PRESETS[args.variant]
        model = build_lkhla_mobilevit(cfg, pretrained=True)
        is_pgsa = False
    elif args.variant in LSGLA_PRESETS:
        cfg = LSGLA_PRESETS[args.variant]
        model = build_lsgla_mobilevit(cfg, pretrained=True)
        is_pgsa = False
    else:
        cfg = PRESET_VARIANTS[args.variant]
        model = build_freqproto_mobilevit(cfg, pretrained=True)
        is_pgsa = bool(cfg.pgsa_head)
    params_m, thop_gflops = measure_student_complexity(copy.deepcopy(model).cpu(), image_size=124)
    logger.info(
        f"[{args.variant}] Params={params_m:.3f}M | thop_GMACs={thop_gflops:.4f} | GFLOPs_2x={2.0*thop_gflops:.4f}"
    )

    model = model.to(device)
    ema_model = copy.deepcopy(model).to(device)
    for param in ema_model.parameters():
        param.requires_grad_(False)

    # 3. Loss, Optimizer, Scheduler
    loss_cfg = LossConfig(
        type="ldam",
        use_cosine_head=True,
        max_m=0.5,
        scale=16.0,
        use_drw=bool(args.use_drw),
        drw_start_epoch=int(args.drw_start),
        drw_beta=0.999,
    )
    criterion = build_task_criterion(loss_cfg, train_labels=tr_labels, num_classes=36, device=device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched_cfg = SchedulerConfig(
        type="onecycle",
        warmup_epochs=3,
        min_lr=1e-6,
        pct_start=0.05,
        div_factor=25.0,
        final_div_factor=20.0,
    )
    scheduler = build_lr_scheduler(
        optimizer, sched_cfg, total_epochs=args.epochs, base_lr=args.lr, steps_per_epoch=len(tr_loader)
    )
    step_per_batch = (sched_cfg.type == "onecycle")

    # 4. Training loop
    best_val_acc = -1.0
    best_src = "raw"
    best_epoch = -1
    best_val_metrics: Dict[str, float] = {}
    history_rows = []
    train_t0 = time.time()

    for epoch in range(args.epochs):
        if isinstance(criterion, WasteLDAMLoss) and loss_cfg.use_drw:
            criterion.set_epoch(epoch)

        model.train()
        running_loss = 0.0
        n_batches = 0
        for x, y in tr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            x_m, y_a, y_b, lam = apply_mixup_cutmix(x, y, mix_prob=args.mix_prob)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x_m)
            if y_b is not None and lam < 1.0:
                loss = lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)
            else:
                loss = criterion(logits, y_a)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            update_ema(ema_model, model, decay=args.ema_decay)
            if step_per_batch and scheduler is not None:
                scheduler.step()

            running_loss += float(loss.item())
            n_batches += 1

        if not step_per_batch and scheduler is not None:
            scheduler.step()

        raw_val = evaluate_model(model, va_loader, device)
        ema_val = evaluate_model(ema_model, va_loader, device)
        lr_now = optimizer.param_groups[0]["lr"]

        if raw_val["acc"] >= ema_val["acc"]:
            cur_acc, cur_src, cur_val, cur_state = raw_val["acc"], "raw", raw_val, model.state_dict()
        else:
            cur_acc, cur_src, cur_val, cur_state = ema_val["acc"], "ema", ema_val, ema_model.state_dict()

        if cur_acc > best_val_acc:
            best_val_acc = cur_acc
            best_src = cur_src
            best_epoch = epoch + 1
            best_val_metrics = dict(cur_val)
            torch.save(cur_state, out_dir / "best_model.pt")

        history_rows.append({
            "epoch": epoch + 1,
            "lr": lr_now,
            "train_loss": running_loss / max(1, n_batches),
            "raw_val_acc": raw_val["acc"],
            "raw_val_f1": raw_val["f1"],
            "ema_val_acc": ema_val["acc"],
            "ema_val_f1": ema_val["f1"],
            "best_val_acc": best_val_acc,
        })
        if (epoch + 1) % 5 == 0 or epoch == 0 or (epoch + 1) == args.epochs:
            logger.info(
                f"Ep {epoch+1:3d}/{args.epochs} | LR={lr_now:.2e} | Loss={running_loss/max(1,n_batches):.4f} | "
                f"RawVal={raw_val['acc']:.2f}/{raw_val['f1']:.2f} | EmaVal={ema_val['acc']:.2f}/{ema_val['f1']:.2f} | "
                f"Best={best_val_acc:.2f} ({best_src}@ep{best_epoch})"
            )

    # 5. Final Test Evaluation on Best Checkpoint
    if args.variant in CSDA_PRESETS:
        best_model = build_csda_mobilevit(cfg, pretrained=False).to(device)
    elif args.variant in LKHLA_PRESETS:
        best_model = build_lkhla_mobilevit(cfg, pretrained=False).to(device)
    elif args.variant in LSGLA_PRESETS:
        best_model = build_lsgla_mobilevit(cfg, pretrained=False).to(device)
    else:
        best_model = build_freqproto_mobilevit(cfg, pretrained=False).to(device)
    best_model.load_state_dict(torch.load(out_dir / "best_model.pt", map_location=device, weights_only=True))
    test_metrics = evaluate_model(best_model, te_loader, device)

    extra_params = {}
    if is_pgsa:
        extra_params["pgsa_alpha"] = float(best_model.head.pgsa_alpha.clamp(0.0, 1.0).item())
        extra_params["pgsa_beta"] = float(best_model.head.beta.clamp(1.0, 20.0).item())
        extra_params["pgsa_tau"] = float(best_model.head.tau.clamp(0.1, 10.0).item())
    elif args.variant in CSDA_PRESETS:
        lam_summary = {}
        for st_idx in (2, 3, 4):
            blk = best_model.stages[st_idx][1]
            if hasattr(blk, "layers"):
                vals = [
                    round(float((0.5 * torch.tanh(l.diff_theta)).abs().mean().item()), 4)
                    for l in blk.layers if l.diff_theta is not None
                ]
                if vals:
                    lam_summary[f"s{st_idx}_abs_lam"] = vals
        extra_params = lam_summary

    result = {
        "variant": args.variant,
        "fold": args.fold,
        "epochs": args.epochs,
        "use_drw": bool(args.use_drw),
        "params_m": round(params_m, 4),
        "thop_gflops": round(thop_gflops, 4),
        "best_epoch": best_epoch,
        "best_src": best_src,
        "val": best_val_metrics,
        "test": test_metrics,
        "extra_params": extra_params,
        "elapsed_sec": round(time.time() - train_t0, 1),
    }

    with (out_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history_rows[0].keys()))
        w.writeheader()
        w.writerows(history_rows)

    (out_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    logger.info(
        f"=== DONE {args.variant} in {result['elapsed_sec']/60:.1f}m | "
        f"Params={params_m:.3f}M | GFLOPs={thop_gflops:.4f} | "
        f"Val={best_val_metrics['acc']:.2f}/{best_val_metrics['f1']:.2f} | "
        f"TEST Acc={test_metrics['acc']:.2f}% | Prec={test_metrics['prec']:.2f}% | "
        f"Rec={test_metrics['rec']:.2f}% | F1={test_metrics['f1']:.2f}% | Gap={test_metrics['gap']:.2f}% ==="
    )


if __name__ == "__main__":
    main()
