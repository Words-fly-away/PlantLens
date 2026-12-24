"""PlantLens 全栈推理服务（FastAPI + ONNX Runtime CPU + SQLite 持久化 + 静态前端托管）。

| 方法   | 路径          | 说明 |
|--------|---------------|------|
| GET    | /             | Web 前端界面（托管 ../docs） |
| GET    | /health       | 服务/模型状态、类别数、已运行秒数 |
| GET    | /classes      | 返回 20 类植物百科与分类定义 |
| POST   | /predict      | multipart `file` → Top-5 + 置信度 + 百科 + 拒识判定（自动落库） |
| GET    | /history      | 分页检索识别历史（支持物种、关键词、起止日期筛选） |
| DELETE | /history/{id} | 删除单条识别历史 |
| POST   | /feedback     | 写入人工复核候选池（SQLite + JSONL，绝不自动进训练集） |
| GET    | /stats        | 识别量、采纳/拒识率、平均耗时与日级趋势统计 |
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from db import PlantLensDB
from decision import decide as decide_output
from model import ModelError, Predictor, resolve_model_path
from preprocess import preprocess

HERE = Path(__file__).resolve().parent
DOCS_DIR = HERE.parent / "docs"
MODEL_PATH = resolve_model_path(os.environ.get("PLANTLENS_MODEL"))
CLASSES_PATH = Path(os.environ.get("PLANTLENS_CLASSES", HERE / "classes.json"))
FEEDBACK_DIR = Path(os.environ.get("PLANTLENS_FEEDBACK", HERE / "feedback"))
DB_PATH = Path(os.environ.get("PLANTLENS_DB", HERE / "data" / "plantlens.db"))
THRESHOLD = float(os.environ.get("PLANTLENS_THRESHOLD", "0.6"))
QUEUE_LIMIT = int(os.environ.get("PLANTLENS_QUEUE", "4"))
QUEUE_WAIT_S = float(os.environ.get("PLANTLENS_QUEUE_WAIT", "3"))
MAX_BYTES = 10 * 1024 * 1024

app = FastAPI(title="PlantLens API", version="2.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = Predictor(MODEL_PATH, CLASSES_PATH, threads=int(os.environ.get("PLANTLENS_THREADS", "2")))
db = PlantLensDB(DB_PATH)
sem = asyncio.Semaphore(QUEUE_LIMIT)
STARTED = time.time()

SPEC = json.loads(CLASSES_PATH.read_text(encoding="utf-8")) if CLASSES_PATH.exists() else {"classes": []}
CLASSES = {c["id"]: c for c in SPEC.get("classes", [])}
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _confidence_hint(conf: float, is_other: bool) -> str:
    if is_other:
        return "把握不足或属于非目标图像，已触发拒识保护，建议重新拍摄清晰主体或提交纠错。"
    if conf >= 0.85:
        return "高度匹配：模型对关键形态特征非常有把握。"
    return "较可能匹配：建议结合下方百科的形态特征与易混物种进行人工核对。"


@app.get("/health")
def health():
    body = {
        "status": "ok" if predictor.ready else "degraded",
        "version": "2.1.0",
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
    result["confidence_hint"] = _confidence_hint(float(result.get("confidence", 0.0)), bool(result.get("is_other")))
    if not result.get("is_other") and result.get("label") in CLASSES:
        result["encyclopedia"] = CLASSES[result["label"]]

    safe_name = Path(file.filename or "upload.jpg").name[:120]
    result["prediction_id"] = db.add_prediction(safe_name, result)
    return result


@app.get("/history")
def get_history(
    label: str | None = Query(default=None, description="按中文物种名称筛选"),
    q: str | None = Query(default=None, description="按文件名或物种关键词搜索"),
    start_date: str | None = Query(default=None, description="起始日期 YYYY-MM-DD"),
    end_date: str | None = Query(default=None, description="结束日期 YYYY-MM-DD"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    for dval in (start_date, end_date):
        if dval and not DATE_RE.match(dval):
            return JSONResponse(status_code=400, content={"error": "invalid_date", "message": "日期格式须为 YYYY-MM-DD"})
    return db.list_predictions(label_zh=label, q=q, start_date=start_date, end_date=end_date, limit=limit, offset=offset)


@app.delete("/history/{prediction_id}")
def delete_history(prediction_id: str):
    if not re.match(r"^[a-zA-Z0-9_-]{8,64}$", prediction_id):
        return JSONResponse(status_code=400, content={"error": "invalid_id", "message": "非法的记录 ID"})
    deleted = db.delete_prediction(prediction_id)
    if not deleted:
        return JSONResponse(status_code=404, content={"error": "not_found", "message": "未找到对应的历史记录"})
    return {"deleted": True, "id": prediction_id}


@app.post("/feedback")
async def feedback(
    image_id: str = Form(...),
    label: str = Form(...),
    prediction_id: str | None = Form(default=None),
    note: str | None = Form(default=None),
):
    clean_label = label.strip()[:60]
    clean_img = image_id.strip()[:120]
    clean_note = (note or "").strip()[:300] or None
    if not clean_label or not clean_img:
        return JSONResponse(status_code=400, content={"error": "invalid_input", "message": "image_id 与 label 不能为空"})

    rec = db.add_feedback(clean_img, clean_label, prediction_id=prediction_id, note=clean_note)
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    with (FEEDBACK_DIR / "candidates.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {"queued": True, "id": rec["id"], "status": "candidate_pool", "note": "已进入人工复核候选池，审核通过后才可能用于后续迭代"}


@app.get("/stats")
def get_stats(days: int = Query(default=14, ge=1, le=90)):
    return db.stats(days=days)


if DOCS_DIR.exists():
    app.mount("/", StaticFiles(directory=str(DOCS_DIR), html=True), name="frontend")
