#!/usr/bin/env python3
"""步骤 4｜导出 ONNX + 动态 int8 量化 + 量化报告。

为什么是动态量化：手册写死 `quantize_dynamic(weight_type=QInt8)`。服务端只有 CPU，
动态量化只量化权重、激活在运行时量化，不需要校准集，副作用最小。

产出：
  api/model/mobilenetv3_fp32.onnx
  api/model/mobilenetv3_int8.onnx
  outputs/quant_report.json     # 体积、fp32/int8 的 Top-1、掉点、20 张 Top-5 一致性

验收线（自检标准 2）：掉点 ≤2 个点、int8 体积 ≤5 MB、20 张 Top-5 一致。

用法：
  python pipeline/quantize.py --ckpt outputs/best.pt
  python pipeline/quantize.py --check          # 不重新导出，只按现有 onnx 重算报告
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
API = ROOT / "api"
sys.path.insert(0, str(API))          # 预处理只认 api/preprocess.py 这一份
from preprocess import preprocess_many  # noqa: E402

OPSET = 13


def export_fp32(ckpt: Path, out: Path, n_cls: int | None = None, size: int = 256) -> Path:
    import torch
    from torchvision.models import mobilenet_v3_small

    if n_cls is None:                     # 类别数从 classes.json 读，避免把 11 写死
        import json as _json
        _spec = _json.loads((API / "classes.json").read_text(encoding="utf-8"))
        n_cls = len(_spec["classes"])

    model = mobilenet_v3_small(weights=None)
    import torch.nn as nn
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, n_cls)
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state["model"] if "model" in state else state)
    model.eval()
    dummy = torch.randn(1, 3, size, size)
    out.parent.mkdir(parents=True, exist_ok=True)
    # torch 2.9+ 默认走 dynamo 导出器，它需要额外装 onnxscript；这里显式用 TorchScript 导出器
    # （dynamo=False），只要 onnx 就能跑。老版本 torch 不认这个参数，就退回普通调用。
    try:
        torch.onnx.export(model, dummy, str(out), input_names=["input"], output_names=["logits"],
                          opset_version=OPSET, dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                          dynamo=False)
    except TypeError:
        torch.onnx.export(model, dummy, str(out), input_names=["input"], output_names=["logits"],
                          opset_version=OPSET, dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    return out


def _usable(path: Path) -> tuple[bool, str]:
    import numpy as np
    import onnxruntime as ort
    try:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
        sess.run(None, {sess.get_inputs()[0].name: np.zeros((1, 3, 256, 256), dtype=np.float32)})
        return True, ""
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {str(exc)[:200]}"


def quantize_static_int8(fp32: Path, int8: Path, calib_rows: list[tuple[Path, int]],
                         calib_n: int = 200, report_hint: dict | None = None) -> Path:
    """静态 QDQ 量化（带校准集）。

    为什么不用手册里的动态量化：实测 MobileNetV3-Small 动态量化后
    · QInt8 → CPU EP 直接加载失败（ConvInteger(10) NOT_IMPLEMENTED）
    · QUInt8 → 能加载，但 Top-1 从 85% 掉到 9%（等于乱猜）
    原因是 MobileNetV3 的 hard-swish 与 depthwise 卷积对动态量化的激活范围很敏感。
    静态 QDQ + 每通道 + 校准集是这类网络的标准做法。
    """
    import numpy as np
    import onnxruntime as ort
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                          quantize_static)

    class _Reader(CalibrationDataReader):
        def __init__(self, rows, n):
            self.rows = rows[:n]
            self.i = 0
            self.iname = None

        def get_next(self):
            if self.i >= len(self.rows):
                return None
            p = self.rows[self.i][0]
            self.i += 1
            try:
                return {"input": preprocess_many([p])}
            except Exception:  # noqa: BLE001 - 坏图跳过，别让校准中断
                return self.get_next()

    quantize_static(
        str(fp32), str(int8), _Reader(calib_rows, calib_n),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    ok, err = _usable(int8)
    if not ok:
        raise RuntimeError(f"静态量化后仍无法加载：{err}")
    if report_hint is not None:
        report_hint["weight_type"] = "QUInt8 activation / QInt8 weight (QDQ, per-channel)"
        report_hint["calib_images"] = min(calib_n, len(calib_rows))
        report_hint["dynamic_note"] = (
            "手册的 quantize_dynamic(QInt8) 实测不可用：QInt8 无法加载、QUInt8 掉到 9%，已改静态 QDQ")
    return int8


def quantize(fp32: Path, int8: Path, report_hint: dict | None = None) -> Path:
    """动态量化（仅作对照/兜底）。见 quantize_static_int8 的说明。"""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    ok, err = _usable(int8)
    chosen = "QInt8"
    if not ok:
        print(f"[量化] QInt8 版本无法在 CPU 上加载（{err}），改用 QUInt8 重新量化")
        quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QUInt8)
        ok2, err2 = _usable(int8)
        chosen = "QUInt8"
        if not ok2:
            raise RuntimeError(f"QUInt8 也加载失败：{err2}")
    if report_hint is not None:
        report_hint["weight_type"] = chosen
        report_hint["qint8_note"] = "手册指定 QInt8，但 CPU EP 不支持 ConvInteger(10)，已退回 QUInt8" if chosen != "QInt8" else ""
    return int8


def _read_rows(csv_path: Path, data_root: Path) -> list[tuple[Path, int]]:
    """读 split CSV。CSV 里路径常写成 data/clean/...；解包后目录可能已拍平，
    所以先按 data_root/path 找，找不到再试去掉开头的 data/。"""
    rows: list[tuple[Path, int]] = []
    with Path(csv_path).open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            p = Path(r["path"])
            cand = p if p.is_absolute() else data_root / p
            if not cand.exists() and not p.is_absolute() and p.parts and p.parts[0] == "data":
                alt = data_root.joinpath(*p.parts[1:])
                if alt.exists():
                    cand = alt
            rows.append((cand, int(r["label"])))
    return rows


def eval_onnx(

model_path: Path, rows: list[tuple[str, int]], batch: int = 8) -> dict:
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    top1 = top5 = n = 0
    preds = []
    t0 = time.perf_counter()
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        x = preprocess_many([r[0] for r in chunk])
        logits = sess.run(None, {iname: x})[0]
        idx = np.argsort(-logits, axis=1)[:, :5]
        for k, (_, y) in enumerate(chunk):
            n += 1
            top1 += int(idx[k, 0] == y)
            top5 += int(y in idx[k])
            preds.append(idx[k].tolist())
    dt = time.perf_counter() - t0
    return {"n": n, "top1": round(top1 / max(1, n), 4), "top5": round(top5 / max(1, n), 4),
            "ms_per_image": round(dt * 1000 / max(1, n), 2), "preds": preds}


def main() -> int:
    ap = argparse.ArgumentParser(description="导出 ONNX、int8 量化、写量化报告")
    ap.add_argument("--ckpt", default=str(ROOT / "outputs" / "best.pt"))
    ap.add_argument("--out", default=str(API / "model"))
    ap.add_argument("--test-csv", default=str(ROOT / "data" / "splits" / "test.csv"))
    ap.add_argument("--data-root", default=str(ROOT),
                    help="CSV 里的相对路径相对谁解析（Kaggle 上数据不在代码目录，必须显式给）")
    ap.add_argument("--report", default=str(ROOT / "outputs" / "quant_report.json"))
    ap.add_argument("--consistency-n", type=int, default=20)
    ap.add_argument("--check", action="store_true", help="跳过导出/量化，只重算报告")
    ap.add_argument("--quant-mode", choices=["static", "dynamic"], default="static",
                    help="static=QDQ 校准量化（默认，精度可用）；dynamic=手册原方案（实测不可用）")
    ap.add_argument("--calib", type=int, default=200, help="静态量化的校准图数量（从 train.csv 抽）")
    args = ap.parse_args()

    out = Path(args.out)
    fp32 = out / "mobilenetv3_fp32.onnx"
    int8 = out / "mobilenetv3_int8.onnx"
    hint: dict = {}

    if not args.check:
        if not Path(args.ckpt).exists():
            print(f"[错误] 找不到 checkpoint {args.ckpt}；训练还没跑完就先别导出")
            return 2
        print("[1/3] 导出 fp32 ...")
        export_fp32(Path(args.ckpt), fp32)
        print(f"[2/3] 量化 int8（{args.quant_mode}）...")
        if args.quant_mode == "static":
            calib_rows = _read_rows(Path(args.data_root) / "data" / "splits" / "train.csv", Path(args.data_root))
            quantize_static_int8(fp32, int8, calib_rows, args.calib, hint)
        else:
            quantize(fp32, int8, hint)
    else:
        for p in (fp32, int8):
            if not p.exists():
                print(f"[错误] 缺少 {p}")
                return 2

    rows = _read_rows(Path(args.test_csv), Path(args.data_root))
    print(f"[3/3] 在测试集（{len(rows)} 张）上评估 fp32 / int8 ...")
    ev_fp32 = eval_onnx(fp32, rows)
    ev_int8 = eval_onnx(int8, rows)

    n = min(args.consistency_n, len(ev_fp32["preds"]))
    exact = sum(1 for a, b in zip(ev_fp32["preds"][:n], ev_int8["preds"][:n]) if a == b)
    set_match = sum(1 for a, b in zip(ev_fp32["preds"][:n], ev_int8["preds"][:n]) if set(a) == set(b))

    sizes = {p.name: round(p.stat().st_size / (1024 * 1024), 3) for p in (fp32, int8)}
    drop_pp = round((ev_fp32["top1"] - ev_int8["top1"]) * 100, 2)
    report = {
        "schema": "plantlens.quant_report/1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "opset": OPSET,
        "quantization": hint.get("weight_type", "static QDQ int8"),
        "sizes_mb": sizes,
        "test_set": {"n": ev_fp32["n"], "csv": str(args.test_csv)},
        "fp32": {"top1": ev_fp32["top1"], "top5": ev_fp32["top5"], "ms_per_image": ev_fp32["ms_per_image"]},
        "int8": {"top1": ev_int8["top1"], "top5": ev_int8["top5"], "ms_per_image": ev_int8["ms_per_image"]},
        "quantization_detail": hint,
        "top1_drop_pp": drop_pp,
        "acceptance": {
            "drop_le_2pp": drop_pp <= 2.0,
            "int8_le_5mb": sizes[int8.name] <= 5.0,
            "top5_exact_on_n": {"n": n, "exact": exact, "same_set": set_match},
        },
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("sizes_mb", "fp32", "int8", "top1_drop_pp", "acceptance")},
                     ensure_ascii=False, indent=2))
    print(f"[输出] {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
