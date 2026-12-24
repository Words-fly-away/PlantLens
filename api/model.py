"""ONNX 推理单例（支持 EfficientNet-B0 / MobileNetV3，20 类植物 + 2 负类）。"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent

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

    def _load(self) -> None:
        try:
            self.classes = json.loads(self.classes_path.read_text(encoding="utf-8"))["classes"]
        except Exception as exc:  # noqa: BLE001
            self.error = f"classes.json 读取失败：{type(exc).__name__}: {exc}"
            self._on_fail()
            return
        if not self.model_path.exists():
            self.error = f"模型文件不存在：{self.model_path}（请将 ONNX 模型放到 api/model/）"
            self._on_fail()
            return
        size = self.model_path.stat().st_size
        if size < 1024:
            self.error = f"模型文件只有 {size} B，疑似截断：{self.model_path}"
            self._on_fail()
            return
        try:
            so = ort.SessionOptions()
            so.intra_op_num_threads = self.threads
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(str(self.model_path), sess_options=so, providers=["CPUExecutionProvider"])
            self.input_name = self.session.get_inputs()[0].name
            shape = self.session.get_inputs()[0].shape
            self.input_hw = int(shape[2]), int(shape[3])
            self.loaded_at = time.time()
            self.error = None
        except Exception as exc:  # noqa: BLE001
            self.error = f"模型加载失败：{type(exc).__name__}: {exc}"
            self.session = None
            self._on_fail()

    def _on_fail(self) -> None:
        if os.environ.get("PLANTLENS_FAIL_FAST", "0") == "1":
            raise ModelError(self.error or "模型不可用")

    @property
    def ready(self) -> bool:
        return self.session is not None

    def predict(self, batch: np.ndarray) -> np.ndarray:
        if self.session is None:
            raise ModelError(self.error or "模型未加载")
        logits = self.session.run(None, {self.input_name: batch.astype(np.float32)})[0]
        return _softmax(logits)

    def topk(self, probs: np.ndarray, k: int = 5) -> list[dict]:
        idx = np.argsort(-probs)[:k]
        out = []
        for i in idx:
            cls = self.classes[int(i)] if int(i) < len(self.classes) else {"id": int(i), "zh": f"cls{i}", "sci": ""}
            out.append({"id": int(i), "zh": cls.get("zh"), "sci": cls.get("sci"), "prob": round(float(probs[int(i)]), 4)})
        return out


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)
