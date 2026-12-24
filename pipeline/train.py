#!/usr/bin/env python3
"""步骤 3｜训练（Kaggle GPU 或本机备用），超参照 03 手册，不许自由发挥。

固定项：MobileNetV3-Small + ImageNet 预训练、输入 256、AdamW(wd=1e-4)、
label_smoothing=0.1、阶段一冻结 backbone 训 10 epoch（lr 1e-3）、
阶段二全解冻 20 epoch（lr 1e-4 + cosine）、早停 patience=5、seed=42。

产出（outputs/）：
  best.pt  metrics.json  confusion.png  classes_used.json

`metrics.json` 是「不许编数字」的落点：seed、超参、每 epoch 曲线、
最佳 Top-1/Top-5、11×11 混淆矩阵、每类 P/R/F1 全在里面，谁都能复核。

用法：
  python train.py --data D:/dsh-test/work/plantlens/data --out outputs --epochs-head 10 --epochs-finetune 20
  python train.py --smoke            # 每种 8 张跑 1 epoch，只验证脚本能跑通，指标不作数
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def read_split(path: Path) -> list[tuple[str, int]]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append((r["path"], int(r["label"])))
    return rows


def build(args):
    import torch
    from PIL import Image, ImageOps
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    root = Path(args.data)

    class ImgDataset(Dataset):
        def __init__(self, rows, train: bool, size: int = 256):
            self.rows = rows
            self.train = train
            norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            if train:
                self.tf = transforms.Compose([
                    transforms.RandomResizedCrop(size, scale=(0.65, 1.0), ratio=(0.8, 1.25)),
                    transforms.RandomHorizontalFlip(),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
                    transforms.ToTensor(), norm,
                ])
            else:
                self.tf = transforms.Compose([
                    transforms.Resize(288), transforms.CenterCrop(size),
                    transforms.ToTensor(), norm,
                ])

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            rel, label = self.rows[i]
            p = root.parent / rel if not Path(rel).is_absolute() else Path(rel)
            im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            return self.tf(im), label

    train_rows = read_split(root / "splits" / "train.csv")
    val_rows = read_split(root / "splits" / "val.csv")
    if args.smoke:
        c = Counter(l for _, l in train_rows)
        keep = {l for l, n in c.items() if n >= 8}
        train_rows = [r for r in train_rows if r[1] in keep][:8 * len(keep)]
        val_rows = val_rows[:8 * max(1, len(keep))]
    return (DataLoader(ImgDataset(train_rows, True), batch_size=args.batch, shuffle=True,
                       num_workers=args.workers, drop_last=False),
            DataLoader(ImgDataset(val_rows, False), batch_size=args.batch, shuffle=False,
                       num_workers=args.workers),
            train_rows, val_rows)


def confusion_and_pr(y_true, y_pred, n_cls: int):
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    per_class = {}
    for c in range(n_cls):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[c] = {"support": int(cm[c, :].sum()), "precision": round(prec, 4),
                        "recall": round(rec, 4), "f1": round(f1, 4)}
    return cm.tolist(), per_class


def main() -> int:
    ap = argparse.ArgumentParser(description="PlantLens 训练脚本（MobileNetV3-Small，11 维输出）")
    ap.add_argument("--data", default="data", help="含 splits/ 的数据目录")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--epochs-head", type=int, default=10)
    ap.add_argument("--epochs-finetune", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-finetune", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--smoke", action="store_true", help="小样本冒烟：只验脚本能跑，指标不作数")
    args = ap.parse_args()

    set_seed(args.seed)
    import torch
    import torch.nn as nn
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[环境] device={device} torch={torch.__version__}")

    train_loader, val_loader, train_rows, val_rows = build(args)
    # 类别数从 classes.json 读，避免「改了类别定义忘了改这里」
    spec = json.loads((Path(__file__).resolve().parent.parent / "api" / "classes.json").read_text(encoding="utf-8"))
    n_cls = len(spec["classes"])
    print(f"[数据] 输出维度 = {n_cls}（{spec.get('task', '')}）")
    counts = Counter(l for _, l in train_rows)
    weights = torch.tensor([len(train_rows) / (n_cls * max(1, counts.get(c, 1))) for c in range(n_cls)],
                           dtype=torch.float32, device=device)

    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    in_f = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_f, n_cls)
    model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1, weight=weights)
    history = []
    best = {"top1": 0.0, "epoch": 0, "state": None}

    def run_epoch(phase: str, loader, opt=None):
        training = opt is not None
        model.train(training)
        tot, correct1, correct5, loss_sum = 0, 0, 0, 0.0
        ys, ps = [], []
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                opt.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                logits = model(x)
                loss = criterion(logits, y)
                if training:
                    loss.backward()
                    opt.step()
            loss_sum += float(loss) * y.size(0)
            tot += y.size(0)
            top = logits.topk(5, dim=1).indices
            correct1 += int((top[:, 0] == y).sum())
            correct5 += int((top == y[:, None]).sum())
            ys.extend(y.detach().cpu().tolist())
            ps.extend(top[:, 0].detach().cpu().tolist())
        return {"loss": round(loss_sum / max(1, tot), 4),
                "top1": round(correct1 / max(1, tot), 4),
                "top5": round(correct5 / max(1, tot), 4),
                "y": ys, "pred": ps}

    def save_ckpt(state, path):
        torch.save(state, path)

    # 阶段一：冻结 backbone，只训分类头
    for p in model.features.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr_head, weight_decay=1e-4)
    total_epochs = args.epochs_head + args.epochs_finetune
    epoch_no = 0
    no_improve = 0
    t0 = time.time()

    for phase in ("head", "finetune"):
        if phase == "finetune":
            for p in model.features.parameters():
                p.requires_grad = True
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr_finetune, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs_finetune)
        n_ep = args.epochs_head if phase == "head" else args.epochs_finetune
        if args.smoke:
            n_ep = 1
        for _ in range(n_ep):
            epoch_no += 1
            tr = run_epoch("train", train_loader, opt)
            va = run_epoch("val", val_loader)
            rec = {"epoch": epoch_no, "phase": phase,
                   "lr": round(float(opt.param_groups[0]["lr"]), 6),
                   "train": {k: tr[k] for k in ("loss", "top1", "top5")},
                   "val": {k: va[k] for k in ("loss", "top1", "top5")},
                   "elapsed_s": round(time.time() - t0, 1)}
            history.append(rec)
            print(f"[{epoch_no:>2}/{total_epochs}] {phase:<8} train_loss={tr['loss']:.4f} "
                  f"val_top1={va['top1']:.4f} val_top5={va['top5']:.4f}", flush=True)
            save_ckpt({"epoch": epoch_no, "model": model.state_dict(), "val_top1": va["top1"]}, out / "last.pt")
            if va["top1"] > best["top1"]:
                best.update({"top1": va["top1"], "epoch": epoch_no, "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                             "val_top5": va["top5"], "y": va["y"], "pred": va["pred"]})
                no_improve = 0
                save_ckpt({"epoch": epoch_no, "model": model.state_dict(), "val_top1": va["top1"]}, out / "best.pt")
            else:
                no_improve += 1
                if phase == "finetune" and no_improve >= args.patience:
                    print(f"[早停] 验证 Top-1 连续 {args.patience} epoch 未提升，停在第 {epoch_no} epoch")
                    break
            if phase == "finetune":
                sched.step()
        if no_improve >= args.patience and phase == "finetune":
            break

    cm, per_class = confusion_and_pr(best.get("y", []), best.get("pred", []), n_cls)
    classes = json.loads((Path(__file__).resolve().parent.parent / "api" / "classes.json").read_text(encoding="utf-8"))
    metrics = {
        "schema": "plantlens.metrics/1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "smoke": bool(args.smoke),
        "note": "smoke=true 时指标不作数，仅验证脚本可运行" if args.smoke else "正式训练结果",
        "seed": args.seed,
        "device": device,
        "input_size": 256,
        "num_classes": n_cls,
        "dataset": {"train": len(train_rows), "val": len(val_rows),
                    "per_class_train": dict(sorted(counts.items()))},
        "hyperparams": {
            "model": "mobilenet_v3_small (ImageNet IMAGENET1K_V1)",
            "batch": args.batch, "optimizer": "AdamW", "weight_decay": 1e-4,
            "label_smoothing": 0.1, "class_weight": "inverse-frequency",
            "stage1": {"frozen_backbone": True, "lr": args.lr_head, "epochs": args.epochs_head},
            "stage2": {"frozen_backbone": False, "lr": args.lr_finetune, "scheduler": "cosine", "epochs": args.epochs_finetune},
            "early_stop_patience": args.patience,
        },
        "best": {"epoch": best.get("epoch"), "val_top1": round(float(best.get("top1", 0)), 4),
                 "val_top5": round(float(best.get("val_top5", 0)), 4)},
        "per_epoch": history,
        "confusion_matrix": cm,
        "per_class": per_class,
        "class_names": [c["zh"] for c in classes["classes"]],
    }
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "classes_used.json").write_text(json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8")

    # 混淆矩阵图：有 matplotlib 就画，没有就写文本矩阵（不额外装包）
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 5), dpi=140)
        im = ax.imshow(np.asarray(cm), cmap="Blues")
        ax.set_xticks(range(n_cls), [c["zh"] for c in classes["classes"]], rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(n_cls), [c["zh"] for c in classes["classes"]], fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(out / "confusion.png")
        print(f"[输出] {out/'confusion.png'}")
    except Exception as exc:  # noqa: BLE001
        (out / "confusion.txt").write_text(
            f"matplotlib 不可用（{exc}），混淆矩阵文本版：\n" + json.dumps(cm, ensure_ascii=False), encoding="utf-8")

    print(f"[输出] {out/'metrics.json'}  best val_top1={metrics['best']['val_top1']} val_top5={metrics['best']['val_top5']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
