#!/usr/bin/env python3
"""用与线上模型一致的 EfficientNet-B0 训练并导出动态类别数模型。

训练输入是仓库根目录下的 ``data/splits/{train,val,test}.csv``，CSV 的
``label`` 必须与 ``api/classes.json`` 的数组下标一致。脚本会把旧 checkpoint
中形状匹配的权重加载进来，分类头形状变化时自动跳过旧分类头。
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .class_registry import load_registry
except ImportError:  # 直接执行 python pipeline/train_efficientnet.py
    from class_registry import load_registry


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def read_rows(csv_path: Path, root: Path) -> list[tuple[Path, int]]:
    import csv

    out: list[tuple[Path, int]] = []
    with csv_path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            p = Path(row["path"])
            if not p.is_absolute():
                p = root / p
            if not p.exists():
                raise FileNotFoundError(f"数据文件不存在：{p}")
            out.append((p, int(row["label"])))
    if not out:
        raise ValueError(f"划分文件为空：{csv_path}")
    return out


def build_model(num_classes: int):
    import torch.nn as nn
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def load_matching_checkpoint(model, checkpoint: Path | None, device: str) -> int:
    if checkpoint is None:
        return 0
    import torch

    payload = torch.load(checkpoint, map_location=device)
    state = payload.get("model", payload.get("state_dict", payload))
    current = model.state_dict()
    matched = {k: v for k, v in state.items() if k in current and tuple(v.shape) == tuple(current[k].shape)}
    current.update(matched)
    model.load_state_dict(current)
    return len(matched)


def _metrics(y_true: list[int], y_pred: list[int], num_classes: int) -> tuple[list[list[int]], dict[str, dict[str, float]]]:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for y, p in zip(y_true, y_pred):
        if 0 <= y < num_classes and 0 <= p < num_classes:
            cm[y, p] += 1
    per_class: dict[str, dict[str, float]] = {}
    for c in range(num_classes):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[str(c)] = {"support": int(cm[c, :].sum()), "precision": round(precision, 4),
                             "recall": round(recall, 4), "f1": round(f1, 4)}
    return cm.tolist(), per_class


def main() -> int:
    ap = argparse.ArgumentParser(description="PlantLens EfficientNet-B0 自动重训")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--classes", default="api/classes.json")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--out", default="artifacts/retrain")
    ap.add_argument("--checkpoint", default="", help="可选的旧 PyTorch checkpoint")
    ap.add_argument("--epochs-head", type=int, default=5)
    ap.add_argument("--epochs-finetune", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    import torch
    import torch.nn as nn
    from PIL import Image, ImageOps
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    root = Path(args.root).resolve()
    classes_path = (root / args.classes).resolve() if not Path(args.classes).is_absolute() else Path(args.classes)
    split_dir = (root / args.splits).resolve() if not Path(args.splits).is_absolute() else Path(args.splits)
    out = (root / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    registry = load_registry(classes_path)
    n_cls = len(registry["classes"])
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 cuda，但当前环境没有可用 GPU")

    train_rows = read_rows(split_dir / "train.csv", root)
    val_rows = read_rows(split_dir / "val.csv", root)
    test_rows = read_rows(split_dir / "test.csv", root)

    class ImgDataset(Dataset):
        def __init__(self, rows, train: bool):
            self.rows = rows
            norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            self.tf = transforms.Compose([
                transforms.RandomResizedCrop(256, scale=(0.65, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
                transforms.ToTensor(), norm,
            ]) if train else transforms.Compose([
                transforms.Resize(288), transforms.CenterCrop(256), transforms.ToTensor(), norm,
            ])

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, idx):
            path, label = self.rows[idx]
            with Image.open(path) as im:
                image = ImageOps.exif_transpose(im).convert("RGB")
            return self.tf(image), label

    if args.smoke:
        counts = Counter(y for _, y in train_rows)
        keep = {c for c, n in counts.items() if n >= 2}
        train_rows = [r for r in train_rows if r[1] in keep][: 2 * max(1, len(keep))]
        val_rows = val_rows[: max(2, len(keep))]
        test_rows = test_rows[: max(2, len(keep))]

    train_loader = DataLoader(ImgDataset(train_rows, True), batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, pin_memory=device == "cuda")
    val_loader = DataLoader(ImgDataset(val_rows, False), batch_size=args.batch, shuffle=False,
                            num_workers=args.workers, pin_memory=device == "cuda")
    test_loader = DataLoader(ImgDataset(test_rows, False), batch_size=args.batch, shuffle=False,
                             num_workers=args.workers, pin_memory=device == "cuda")

    model = build_model(n_cls).to(device)
    checkpoint = Path(args.checkpoint) if args.checkpoint else None
    matched = load_matching_checkpoint(model, checkpoint, device) if checkpoint else 0
    counts = Counter(y for _, y in train_rows)
    weights = torch.tensor([len(train_rows) / (n_cls * max(1, counts.get(c, 1))) for c in range(n_cls)],
                           dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1, weight=weights)

    def run_epoch(loader, optimizer=None):
        training = optimizer is not None
        model.train(training)
        total = correct1 = correct5 = 0
        loss_sum = 0.0
        ys: list[int] = []
        ps: list[int] = []
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                logits = model(x)
                loss = criterion(logits, y)
                if training:
                    loss.backward()
                    optimizer.step()
            total += y.size(0)
            loss_sum += float(loss) * y.size(0)
            top = logits.topk(min(5, n_cls), dim=1).indices
            correct1 += int((top[:, 0] == y).sum())
            correct5 += int((top == y[:, None]).sum())
            ys.extend(y.detach().cpu().tolist())
            ps.extend(top[:, 0].detach().cpu().tolist())
        return {"loss": round(loss_sum / max(1, total), 4), "top1": round(correct1 / max(1, total), 4),
                "top5": round(correct5 / max(1, total), 4), "y": ys, "pred": ps}

    history: list[dict[str, Any]] = []
    best: dict[str, Any] = {"top1": -1.0, "state": None}
    phases = [("head", max(1, args.epochs_head)), ("finetune", max(1, args.epochs_finetune))]
    started = time.time()
    epoch_no = 0
    for phase, epochs in phases:
        for p in model.features.parameters():
            p.requires_grad = phase == "finetune"
        if phase == "head":
            optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        for _ in range(1 if args.smoke else epochs):
            epoch_no += 1
            tr = run_epoch(train_loader, optimizer)
            va = run_epoch(val_loader)
            rec = {"epoch": epoch_no, "phase": phase, "train": {k: tr[k] for k in ("loss", "top1", "top5")},
                   "val": {k: va[k] for k in ("loss", "top1", "top5")}, "elapsed_s": round(time.time() - started, 1)}
            history.append(rec)
            if va["top1"] > best["top1"]:
                best = {"top1": va["top1"], "top5": va["top5"], "epoch": epoch_no,
                        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "y": va["y"], "pred": va["pred"]}
                torch.save({"arch": "efficientnet_b0", "num_classes": n_cls, "model": best["state"],
                            "val_top1": va["top1"]}, out / "best.pt")

    model.load_state_dict(best["state"])
    test = run_epoch(test_loader)
    cm, per_class = _metrics(test["y"], test["pred"], n_cls)
    metrics = {
        "schema": "plantlens.metrics/3",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "arch": "efficientnet_b0", "num_classes": n_cls, "device": device,
        "dataset": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows),
                    "per_class_train": dict(sorted(counts.items()))},
        "checkpoint": str(checkpoint) if checkpoint else None, "matched_checkpoint_tensors": matched,
        "best": {"epoch": best["epoch"], "val_top1": best["top1"], "val_top5": best["top5"],
                 "test_top1": test["top1"], "test_top5": test["top5"]},
        "per_epoch": history, "confusion_matrix": cm, "per_class": per_class,
        "class_names": [c["zh"] for c in registry["classes"]],
    }
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "classes.json").write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")

    model.eval().cpu()
    dummy = torch.randn(1, 3, 256, 256)
    fp32 = out / "efficientnet_b0_fp32.onnx"
    torch.onnx.export(model, dummy, str(fp32), input_names=["input"], output_names=["logits"],
                      opset_version=13, dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                      dynamo=False)
    try:
        import onnx
        from onnxconverter_common import float16

        fp16 = out / "efficientnet_b0_fp16.onnx"
        onnx.save(float16.convert_float_to_float16(onnx.load(str(fp32)), keep_io_types=True), str(fp16))
    except ImportError as exc:
        raise RuntimeError("导出 fp16 需要安装 onnx 和 onnxconverter-common") from exc
    print(json.dumps({"out": str(out), "num_classes": n_cls, "test_top1": test["top1"],
                      "test_top5": test["top5"], "fp32": str(fp32), "fp16": str(out / "efficientnet_b0_fp16.onnx")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
