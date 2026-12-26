#!/usr/bin/env python3
"""发布前验证模型、类别表和训练指标是否互相匹配。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from .class_registry import load_registry
except ImportError:  # 直接执行 python pipeline/validate_bundle.py
    from class_registry import load_registry


def validate(model_path: Path, classes_path: Path, metrics_path: Path | None = None) -> dict:
    registry = load_registry(classes_path)
    n_cls = len(registry["classes"])
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("发布验证需要 numpy 和 onnxruntime") from exc

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise ValueError(f"模型必须只有一个输入，实际 {len(inputs)} 个")
    input_shape = inputs[0].shape
    if len(input_shape) != 4 or input_shape[1:] != [3, 256, 256]:
        raise ValueError(f"模型输入必须是 [batch,3,256,256]，实际 {input_shape}")
    output = session.run(None, {inputs[0].name: np.zeros((1, 3, 256, 256), dtype=np.float32)})
    if not output or output[0].ndim != 2 or output[0].shape[1] != n_cls:
        shape = getattr(output[0], "shape", None) if output else None
        raise ValueError(f"模型输出维度与 classes.json 不一致：输出={shape}，类别数={n_cls}")
    if not np.isfinite(output[0]).all():
        raise ValueError("模型冒烟推理产生 NaN 或 Inf")

    report = {"model": str(model_path), "classes": str(classes_path), "num_classes": n_cls,
              "input_shape": input_shape, "output_shape": list(output[0].shape), "ok": True}
    if metrics_path and metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if int(metrics.get("num_classes", -1)) != n_cls:
            raise ValueError("metrics.json 的类别数与 classes.json 不一致")
        report["metrics_best"] = metrics.get("best", {})
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--metrics", default="")
    args = ap.parse_args()
    result = validate(Path(args.model), Path(args.classes), Path(args.metrics) if args.metrics else None)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
