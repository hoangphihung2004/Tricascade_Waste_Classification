import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from config.train_config import LossConfig, SchedulerConfig
from models import JOURNAL_TOPK_REGISTRY, ImageModel
from utils import (
    NormedLinear,
    apply_mixup_cutmix,
    build_lr_scheduler,
    build_task_criterion,
    profile_model_complexity,
    replace_classifier_with_cosine_head,
)


def main() -> None:
    loss_cfg = LossConfig(type="ldam", use_cosine_head=True, max_m=0.5, scale=16.0)
    sched_cfg = SchedulerConfig(type="onecycle", pct_start=0.05, div_factor=25.0, final_div_factor=40.0)
    dummy_labels = [i % 36 for i in range(400)]

    for name, cls in JOURNAL_TOPK_REGISTRY.items():
        torch.manual_seed(42)
        bb = cls(classes_num=36, pretrained=False)
        replaced, desc = replace_classifier_with_cosine_head(bb, num_classes=36, scale=16.0)
        assert replaced, f"Cosine head replacement failed for {name}"
        assert isinstance(bb.classifier, NormedLinear), f"Classifier is not NormedLinear for {name}"

        model = ImageModel(bb)
        comp = profile_model_complexity(model, torch.device("cpu"), (1, 3, 124, 124))
        crit = build_task_criterion(loss_cfg, dummy_labels, 36, torch.device("cpu"))
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
        sched = build_lr_scheduler(opt, sched_cfg, total_epochs=80, base_lr=8e-4, steps_per_epoch=10)

        model.train()
        x = torch.randn(4, 3, 124, 124)
        y = torch.tensor([0, 5, 17, 35])
        mx, ya, yb, lam = apply_mixup_cutmix(x, y, 0.2, 1.0, 1.0)
        logits = model(mx)["logits"]
        assert logits.shape == (4, 36)
        loss1 = crit(logits, ya, targets_b=yb, lam=lam)
        opt.zero_grad()
        loss1.backward()
        opt.step()
        sched.step()

        # Step 2: verify EVERY parameter inside fusion_head receives non-zero gradient once gamma != 0
        logits2 = model(x)["logits"]
        loss2 = crit(logits2, y)
        opt.zero_grad()
        loss2.backward()

        zero_grads = []
        if bb.fusion_head is not None:
            for pn, p in bb.fusion_head.named_parameters():
                if p.grad is None or float(p.grad.abs().sum()) == 0.0:
                    zero_grads.append(pn)

        eval_ce = float(crit(logits2.detach(), y, apply_margin=False))
        head_dim = f"{bb.classifier.in_features}->{bb.classifier.out_features}"
        print(
            f"{name:32s} | head={head_dim:8s} | Params={comp['Total Params (M)']:.4f}M | "
            f"GFLOPs(2x)={comp['GFLOPs']:.4f} | train_ldam={float(loss2):.3f} | eval_ce={eval_ce:.3f} | zero_grads={zero_grads}"
        )
        assert len(zero_grads) == 0, f"Zero gradients detected in {name}: {zero_grads}"

    print("\nALL 6 JOURNAL END-STAGE TOP-K MODELS PASSED 100% VERIFICATION!")


if __name__ == "__main__":
    main()
