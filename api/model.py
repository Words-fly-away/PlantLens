"""ONNX 推理单例（支持动态类别数的 EfficientNet-B0 / MobileNetV3 热切换）。"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "model"

DEFAULT_CANDIDATES = [
    "model/efficientnet_b0_fp16.onnx",
    "model/efficientnet_b0_fp32.onnx",
    "model/mobilenetv3_fp16.onnx",
    "model/mobilenetv3_fp32.onnx",
]


def resolve_model_path(explicit: str | Path | None) -> Path:
    if explicit:
        return Path(explicit)
    for rel in DEFAULT_CANDIDATES:
        cand = HERE / rel
        if cand.exists() and cand.stat().st_size > 1024:
            return cand
    return HERE / DEFAULT_CANDIDATES[0]


def list_available_models() -> list[dict]:
    if not MODEL_DIR.exists():
        return []
    out = []
    for p in sorted(MODEL_DIR.glob("*.onnx")):
        out.append({"name": p.name, "size_mb": round(p.stat().st_size / (1024 * 1024), 2), "bytes": p.stat().st_size})
    return out


class ModelError(RuntimeError):
    """模型不可用（缺失/损坏/维度不符），带可读原因。"""


class Predictor:
    def __init__(self, model_path: str | Path, classes_path: str | Path, threads: int = 2):
        self.model_path = Path(model_path)
        self.classes_path = Path(classes_path)
        self.threads = threads
        self.session: ort.InferenceSession | None = None
        self.classes: list[dict] = []
        self.input_name = "input"
        self.error: str | None = None
        self.loaded_at: float | None = None
        self._lock = threading.Lock()
        self._load()

    def _create_session(self, path: Path) -> tuple[ort.InferenceSession, str, tuple[int, int], int | None]:
        so = ort.SessionOptions()
        so.intra_op_num_threads = self.threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
        iname = sess.get_inputs()[0].name
        shape = sess.get_inputs()[0].shape
        hw = int(shape[2]), int(shape[3])
        output_shape = sess.get_outputs()[0].shape if sess.get_outputs() else []
        output_classes = output_shape[-1] if output_shape and isinstance(output_shape[-1], int) else None
        return sess, iname, hw, output_classes

    def _load(self) -> None:
        try:
            self.classes = json.loads(self.classes_path.read_text(encoding="utf-8"))["classes"]
        except Exception as exc:  # noqa: BLE001
            self.error = f"classes.json 读取失败：{type(exc).__name__}: {exc}"
            self._on_fail()
            return
        if not self.model_path.exists():
            self.error = f"模型文件不存在：{self.model_path}"
            self._on_fail()
            return
        if self.model_path.stat().st_size < 1024:
            self.error = f"模型文件过小疑似截断：{self.model_path}"
            self._on_fail()
            return
        try:
            sess, iname, hw, output_classes = self._create_session(self.model_path)
            if output_classes is not None and output_classes != len(self.classes):
                raise ModelError(f"模型输出维度 {output_classes} 与 classes.json 的 {len(self.classes)} 类不一致")
            self.session = sess
            self.input_name = iname
            self.input_hw = hw
            self.loaded_at = time.time()
            self.error = None
        except Exception as exc:  # noqa: BLE001
            self.error = f"模型加载失败：{type(exc).__name__}: {exc}"
            self.session = None
            self._on_fail()

    def switch_model(self, model_filename: str) -> dict:
        """线程安全热切换模型；若新模型加载失败，保持原模型不变。"""
        safe_name = Path(model_filename).name
        if not safe_name.endswith(".onnx"):
            raise ModelError("仅允许切换到 .onnx 模型文件")
        target = MODEL_DIR / safe_name
        if not target.exists():
            raise ModelError(f"模型文件不存在：{safe_name}")
        t0 = time.perf_counter()
        sess, iname, hw, output_classes = self._create_session(target)
        if output_classes is not None and output_classes != len(self.classes):
            raise ModelError(f"模型输出维度 {output_classes} 与 classes.json 的 {len(self.classes)} 类不一致")
        # 冒烟校验一次，确保输入输出正常
        sess.run(None, {iname: np.zeros((1, 3, hw[0], hw[1]), dtype=np.float32)})
        with self._lock:
            old_name = self.model_path.name
            self.model_path = target
            self.session = sess
            self.input_name = iname
            self.input_hw = hw
            self.loaded_at = time.time()
            self.error = None
        return {
            "previous": old_name,
            "current": safe_name,
            "load_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def reload_bundle(self, model_path: str | Path, classes_path: str | Path | None = None) -> dict:
        """原子加载一套新的模型和类别表，失败时保留当前会话。"""
        target_model = Path(model_path)
        target_classes = Path(classes_path) if classes_path else self.classes_path
        try:
            new_classes = json.loads(target_classes.read_text(encoding="utf-8"))["classes"]
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"类别表读取失败：{exc}") from exc
        if not target_model.exists() or target_model.stat().st_size < 1024:
            raise ModelError(f"模型文件不存在或过小：{target_model}")
        t0 = time.perf_counter()
        sess, iname, hw, output_classes = self._create_session(target_model)
        if output_classes is not None and output_classes != len(new_classes):
            raise ModelError(f"模型输出维度 {output_classes} 与新类别表的 {len(new_classes)} 类不一致")
        sess.run(None, {iname: np.zeros((1, 3, hw[0], hw[1]), dtype=np.float32)})
        with self._lock:
            previous = self.model_path.name
            self.model_path = target_model
            self.classes_path = target_classes
            self.classes = new_classes
            self.session = sess
            self.input_name = iname
            self.input_hw = hw
            self.loaded_at = time.time()
            self.error = None
        return {"previous": previous, "current": target_model.name,
                "num_classes": len(new_classes), "load_ms": round((time.perf_counter() - t0) * 1000, 1)}

    def _on_fail(self) -> None:
        if os.environ.get("PLANTLENS_FAIL_FAST", "0") == "1":
            raise ModelError(self.error or "模型不可用")

    @property
    def ready(self) -> bool:
        return self.session is not None

    def predict(self, batch: np.ndarray) -> np.ndarray:
        with self._lock:
            sess = self.session
            iname = self.input_name
            err = self.error
        if sess is None:
            raise ModelError(err or "模型未加载")
        logits = sess.run(None, {iname: batch.astype(np.float32)})[0]
        return _softmax(logits)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)
