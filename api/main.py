"""PlantLens 全栈推理服务（FastAPI + ONNX Runtime CPU + 静态前端托管）。

| 方法 | 路径       | 说明 |
|------|------------|------|
| GET  | /          | Web 前端界面（托管 ../docs） |
| GET  | /health    | 服务/模型状态、类别数、已运行秒数 |
| GET  | /classes   | 返回 20 类植物百科与分类定义 |
| POST | /predict   | multipart `file` → Top-5 + 置信度 + 百科 + 拒识判定 |
| POST | /feedback  | 写入人工复核候选池（不直接进训练集） |
"""
from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from decision import decide as decide_output
from model import ModelError, Predictor, resolve_model_path
from preprocess import preprocess

HERE = Path(__file__).resolve().parent
DOCS_DIR = HERE.parent / "docs"
MODEL_PATH = resolve_model_path(os.environ.get("PLANTLENS_MODEL"))
CLASSES_PATH = Path(os.environ.get("PLANTLENS_CLASSES", HERE / "classes.json"))
FEEDBACK_DIR = Path(os.environ.get("PLANTLENS_FEEDBACK", HERE / "feedback"))
THRESHOLD = float(os.environ.get("PLANTLENS_THRESHOLD", "0.6"))
QUEUE_LIMIT = int(os.environ.get("PLANTLENS_QUEUE", "4"))
QUEUE_WAIT_S = float(os.environ.get("PLANTLENS_QUEUE_WAIT", "3"))
MAX_BYTES = 10 * 1024 * 1024

app = FastAPI(title="PlantLens API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = Predictor(MODEL_PATH, CLASSES_PATH, threads=int(os.environ.get("PLANTLENS_THREADS", "2")))
sem = asyncio.Semaphore(QUEUE_LIMIT)
STARTED = time.time()

SPEC = json.loads(CLASSES_PATH.read_text(encoding="utf-8")) if CLASSES_PATH.exists() else {"classes": []}
CLASSES = {c["id"]: c for c in SPEC.get("classes", [])}


@app.get("/health")
def health():
    body = {
        "status": "ok" if predictor.ready else "degraded",
        "version": "2.0.0",
        "model": {
            "name": MODEL_PATH.name,
            "loaded": predictor.ready,
            "error": predictor.error,
            "bytes": MODEL_PATH.stat().st_size if MODEL_PATH.exists() else 0,
        },
        "classes": len(CLASSES),
        "plant_classes": sum(1 for c in CLASSES.values() if not str(c.get("sci", "")).startswith("__")),
        "threshold": THRESHOLD,
        "uptime": round(time.time() - STARTED, 1),
    }
    return JSONResponse(status_code=200 if predictor.ready else 503, content=body)


@app.get("/classes")
def get_classes():
    return SPEC


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not predictor.ready:
        return JSONResponse(status_code=503, content={
            "error": "model_unavailable",
            "message": predictor.error or "模型未加载，请检查 api/model/ 下的 ONNX 文件",
        })

    data = await file.read()
    if not data:
        return JSONResponse(status_code=400, content={"error": "empty_file", "message": "上传内容为空，请重新选择图片"})
    if len(data) > MAX_BYTES:
        return JSONResponse(status_code=413, content={
            "error": "file_too_large", "message": f"图片 {len(data)//1024} KB 超过 10 MB 上限，请压缩后重试"})

    acquired = False
    try:
        try:
            tensor = await asyncio.wait_for(asyncio.to_thread(preprocess, data), timeout=10)
        except asyncio.TimeoutError:
            return JSONResponse(status_code=400, content={"error": "decode_timeout", "message": "图片解码超时，可能已损坏"})
        except Exception as exc:  # noqa: BLE001
            return JSONResponse(status_code=400, content={
                "error": "decode_failed",
                "message": f"无法解码图片（{type(exc).__name__}），请上传 jpg/png/webp 格式"})

        try:
            await asyncio.wait_for(sem.acquire(), timeout=QUEUE_WAIT_S)
            acquired = True
        except asyncio.TimeoutError:
            return JSONResponse(status_code=429, content={
                "error": "busy", "message": f"当前排队超过 {QUEUE_WAIT_S:.0f} s，请稍后重试"})

        t0 = time.perf_counter()
        try:
            probs = await asyncio.to_thread(predictor.predict, tensor)
        except ModelError as exc:
            return JSONResponse(status_code=503, content={"error": "model_unavailable", "message": str(exc)})
        except Exception as exc:  # noqa: BLE001
            return JSONResponse(status_code=503, content={
                "error": "inference_failed", "message": f"推理失败（{type(exc).__name__}: {exc}）"})
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    finally:
        if acquired:
            sem.release()

    result = decide_output(probs[0], list(CLASSES.values()), THRESHOLD)
    result["elapsed_ms"] = elapsed_ms
    result["engine"] = "fastapi-onnx-cpu"
    if not result.get("is_other") and result.get("label") in CLASSES:
        result["encyclopedia"] = CLASSES[result["label"]]
    return result


@app.post("/feedback")
async def feedback(image_id: str = Form(...), label: str = Form(...)):
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    rec = {
        "id": str(uuid.uuid4()),
        "image_id": image_id,
        "label": label,
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "candidate_pool",
    }
    with (FEEDBACK_DIR / "candidates.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {"queued": True, "id": rec["id"], "note": "已进入候选池，需人工复核后才可能进入训练集"}


if DOCS_DIR.exists():
    app.mount("/", StaticFiles(directory=str(DOCS_DIR), html=True), name="frontend")
