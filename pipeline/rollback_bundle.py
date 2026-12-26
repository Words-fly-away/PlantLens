#!/usr/bin/env python3
"""恢复 promote_bundle.py 保存的上一版模型和类别表。"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

try:
    from .class_registry import atomic_write_json, load_registry
    from .validate_bundle import validate
except ImportError:  # 直接执行 python pipeline/rollback_bundle.py
    from class_registry import atomic_write_json, load_registry
    from validate_bundle import validate


def rollback(root: Path, release_dir: Path) -> None:
    required = [release_dir / "efficientnet_b0_fp16.onnx", release_dir / "efficientnet_b0_fp32.onnx",
                release_dir / "classes.json"]
    if not all(p.exists() for p in required):
        raise FileNotFoundError(f"回滚目录缺少完整备份：{release_dir}")
    registry = load_registry(release_dir / "classes.json")
    for model_name, target in (("efficientnet_b0_fp16.onnx", root / "api" / "model" / "efficientnet_b0_fp16.onnx"),
                               ("efficientnet_b0_fp32.onnx", root / "docs" / "models" / "efficientnet_b0_fp32.onnx")):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(release_dir / model_name, target.with_name(f".{target.name}.rollback"))
        target.with_name(f".{target.name}.rollback").replace(target)
    atomic_write_json(root / "api" / "classes.json", registry)
    atomic_write_json(root / "docs" / "data" / "encyclopedia.json", registry)
    checkpoint = release_dir / "active_checkpoint.pt"
    if checkpoint.exists():
        target_checkpoint = root / "artifacts" / "active_checkpoint.pt"
        target_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(checkpoint, target_checkpoint.with_name(".active_checkpoint.pt.rollback"))
        target_checkpoint.with_name(".active_checkpoint.pt.rollback").replace(target_checkpoint)
    validate(root / "api" / "model" / "efficientnet_b0_fp16.onnx", root / "api" / "classes.json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--release", default="", help="回滚目录，省略时使用 artifacts/rollback 中最新目录")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    release = Path(args.release) if args.release else max((root / "artifacts" / "rollback").glob("*"), key=lambda p: p.name)
    rollback(root, release)
    print(f"已回滚到 {release}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
