#!/usr/bin/env python3
"""生成一个「形状对、权重随机」的 ONNX 模型，用来冒烟推理服务。

**它不是模型**：权重是随机的，输出没有语义。它只用来证明
「服务能加载 onnx → /predict 能返回 Top-5 → 本地脚本与线上结果一致 →
模型缺失时返回可读错误 → 压测脚本能统计」这条链路是通的。
等 Kaggle 训完真的 best.pt，用 pipeline/quantize.py 覆盖 api/model/ 即可。

用法：
  python pipeline/make_smoke_model.py --out logs/_smoke_dummy.onnx
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build(n_cls: int = 11, size: int = 256) -> onnx.ModelProto:
    rng = np.random.default_rng(42)
    w1 = numpy_helper.from_array(rng.normal(0, 0.05, (32, 3, 3, 3)).astype(np.float32), "w1")
    b1 = numpy_helper.from_array(np.zeros(32, dtype=np.float32), "b1")
    w2 = numpy_helper.from_array(rng.normal(0, 0.02, (n_cls, 32)).astype(np.float32), "w2")
    b2 = numpy_helper.from_array(np.zeros(n_cls, dtype=np.float32), "b2")

    inits = [w1, b1, w2, b2]
    nodes = [
        helper.make_node("Conv", ["input", "w1", "b1"], ["c1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[2, 2]),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("GlobalAveragePool", ["r1"], ["g1"]),
        helper.make_node("Flatten", ["g1"], ["f1"]),
        helper.make_node("Gemm", ["f1", "w2", "b2"], ["logits"], transB=1),
    ]
    graph = helper.make_graph(
        nodes, "plantlens_smoke",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 3, size, size])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", n_cls])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="plantlens-smoke")
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def main() -> int:
    ap = argparse.ArgumentParser(description="生成冒烟用随机权重 ONNX（不是模型）")
    ap.add_argument("--out", default="logs/_smoke_dummy.onnx")
    ap.add_argument("--classes", type=int, default=11)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model = build(n_cls=args.classes)
    onnx.save(model, str(out))
    print(f"写出 {out}（{out.stat().st_size} B）—— 权重随机，仅用于冒烟，不得作为交付模型")
    return 0


if __name__ == "__main__":
    sys.exit(main())
