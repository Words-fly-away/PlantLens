#!/usr/bin/env python3
"""把已验证的训练产物原子发布到 API 和静态前端，并保留回滚副本。"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

try:
    from .class_registry import atomic_write_json, load_registry
    from .validate_bundle import validate
except ImportError:  # 直接执行 python pipeline/promote_bundle.py
    from class_registry import atomic_write_json, load_registry
    from validate_bundle import validate


def _replace_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.pending")
    shutil.copy2(source, tmp)
    tmp.replace(target)


def promote(bundle: Path, root: Path) -> dict:
    model_fp16 = bundle / "efficientnet_b0_fp16.onnx"
    model_fp32 = bundle / "efficientnet_b0_fp32.onnx"
    classes = bundle / "classes.json"
    metrics = bundle / "metrics.json"
    for p in (model_fp16, model_fp32, classes, metrics):
        if not p.exists() or p.stat().st_size == 0:
            raise FileNotFoundError(f"发布包缺少文件：{p}")
    validate(model_fp16, classes, metrics)
    validate(model_fp32, classes, metrics)
    registry = load_registry(classes)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    rollback = root / "artifacts" / "rollback" / stamp
    rollback.mkdir(parents=True, exist_ok=True)
    targets = {
        root / "api" / "model" / "efficientnet_b0_fp16.onnx": model_fp16,
        root / "docs" / "models" / "efficientnet_b0_fp32.onnx": model_fp32,
    }
    for target in targets:
        if target.exists():
            shutil.copy2(target, rollback / target.name)
    for target in (root / "api" / "classes.json", root / "docs" / "data" / "encyclopedia.json"):
        if target.exists():
            shutil.copy2(target, rollback / target.name)
    active_checkpoint = root / "artifacts" / "active_checkpoint.pt"
    if active_checkpoint.exists():
        shutil.copy2(active_checkpoint, rollback / active_checkpoint.name)

    for target, source in targets.items():
        _replace_file(source, target)
    if (bundle / "best.pt").exists():
        _replace_file(bundle / "best.pt", root / "artifacts" / "active_checkpoint.pt")
    atomic_write_json(root / "api" / "classes.json", registry)
    atomic_write_json(root / "docs" / "data" / "encyclopedia.json", registry)
    manifest = {"promoted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "num_classes": len(registry["classes"]),
                "bundle": str(bundle), "rollback": str(rollback),
                "metrics": json.loads(metrics.read_text(encoding="utf-8"))}
    (root / "artifacts" / "active_release.json").parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(root / "artifacts" / "active_release.json", manifest)
    return {"num_classes": len(registry["classes"]), "rollback": str(rollback)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    args = ap.parse_args()
    print(json.dumps(promote(Path(args.bundle), Path(args.root).resolve()), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
