"""PlantLens 全栈推理服务 v2.2（FastAPI + ONNX Runtime + SQLite + 邀请制 JWT 鉴权 + 人工审核管理后台）。"""
from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import re
import time
import zipfile
from pathlib import Path

# MSYS2 Python on Windows can hang while creating the default Proactor loop
# (its self-pipe accept never completes). PlantLens uses regular asyncio
# tasks and thread offloading, so the selector loop is sufficient and keeps
# CLI/unit-test invocations of asyncio.run reliable.
if os.name == "nt":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from fastapi import Body, FastAPI, File, Form, Header, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from auth import create_token, decode_token, verify_password
from autolearn import AutoLearnManager
from db import PlantLensDB
from decision import decide as decide_output
from memory import extract_embedding, match_memory, strip_exif_jpeg
from model import ModelError, Predictor, list_available_models, resolve_model_path
from preprocess import preprocess

HERE = Path(__file__).resolve().parent
DOCS_DIR = HERE.parent / "docs"
MODEL_PATH = resolve_model_path(os.environ.get("PLANTLENS_MODEL"))
CLASSES_PATH = Path(os.environ.get("PLANTLENS_CLASSES", HERE / "classes.json"))
FRONTEND_ENCYC_PATH = DOCS_DIR / "data" / "encyclopedia.json"
FEEDBACK_DIR = Path(os.environ.get("PLANTLENS_FEEDBACK", HERE / "feedback"))
DB_PATH = Path(os.environ.get("PLANTLENS_DB", HERE / "data" / "plantlens.db"))
THRESHOLD = float(os.environ.get("PLANTLENS_THRESHOLD", "0.6"))
QUEUE_LIMIT = int(os.environ.get("PLANTLENS_QUEUE", "4"))
QUEUE_WAIT_S = float(os.environ.get("PLANTLENS_QUEUE_WAIT", "3"))
MAX_BYTES = 10 * 1024 * 1024

app = FastAPI(title="PlantLens API", version="2.6.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = Predictor(MODEL_PATH, CLASSES_PATH, threads=int(os.environ.get("PLANTLENS_THREADS", "2")))
db = PlantLensDB(DB_PATH)
db.seed_default_users()
sem = asyncio.Semaphore(QUEUE_LIMIT)
STARTED = time.time()

SPEC = json.loads(CLASSES_PATH.read_text(encoding="utf-8")) if CLASSES_PATH.exists() else {"classes": []}
CLASSES = {c["id"]: c for c in SPEC.get("classes", [])}
autolearn_mgr = AutoLearnManager(
    db=db,
    predictor=predictor,
    classes_dict=CLASSES,
    feedback_img_dir=FEEDBACK_DIR / "images",
    species_store_path=DB_PATH.parent / "autolearn_species.json",
)
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
UGC_BLOCKED_WORDS = ("剧毒可食", "包治百病", "赌博", "色情", "暴力袭击", "私下交易", "代考", "诈骗")


def _check_ugc_text(text: str) -> str | None:
    for w in UGC_BLOCKED_WORDS:
        if w in text:
            return f"内容触发合规审核（包含敏感词「{w}」），请修改后发布"
    return None


def _confidence_hint(conf: float, is_other: bool) -> str:
    if is_other:
        return "把握不足或属于非目标图像，已触发拒识保护，建议重新拍摄清晰主体或提交纠错。"
    if conf >= 0.85:
        return "高度匹配：模型对关键形态特征非常有把握。"
    return "较可能匹配：建议结合下方百科的形态特征与易混物种进行人工核对。"


def _parse_auth(authorization: str | None) -> tuple[dict | None, JSONResponse | None]:
    if not authorization or not authorization.startswith("Bearer "):
        return None, JSONResponse(status_code=401, content={"error": "unauthorized", "message": "请先登录（缺少 Bearer Token）"})
    payload = decode_token(authorization[7:].strip())
    if not payload:
        return None, JSONResponse(status_code=401, content={"error": "invalid_token", "message": "登录令牌无效或已过期，请重新登录"})
    return payload, None


def _require_admin(authorization: str | None) -> tuple[dict | None, JSONResponse | None]:
    payload, err = _parse_auth(authorization)
    if err is not None:
        return None, err
    if payload.get("role") != "admin":
        return None, JSONResponse(status_code=403, content={"error": "forbidden", "message": "权限不足：仅管理员可访问此接口"})
    return payload, None


# ==================== 公共接口 ====================
@app.get("/health")
def health():
    body = {
        "status": "ok" if predictor.ready else "degraded",
        "version": "2.4.0",
        "memory_entries": len(db.list_approved_memories()),
        "model": {
            "name": predictor.model_path.name,
            "loaded": predictor.ready,
            "error": predictor.error,
            "bytes": predictor.model_path.stat().st_size if predictor.model_path.exists() else 0,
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


@app.post("/auth/login")
def login(payload: dict = Body(...)):
    username = str(payload.get("username", "")).strip()
    password = str(payload.get("password", ""))
    if not username or not password:
        return JSONResponse(status_code=400, content={"error": "invalid_input", "message": "用户名和密码不能为空"})
    user = db.get_user(username)
    if not user or not verify_password(password, user["password_hash"]):
        return JSONResponse(status_code=401, content={"error": "bad_credentials", "message": "账号或密码错误"})
    token = create_token(user["username"], user["role"])
    db.add_audit_log(user["username"], "login", "auth", f"role={user['role']}")
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": 7200,
        "user": {"username": user["username"], "role": user["role"], "display_name": user["display_name"]},
    }


@app.get("/auth/me")
def auth_me(authorization: str | None = Header(default=None)):
    payload, err = _parse_auth(authorization)
    if err is not None:
        return err
    return {"username": payload["sub"], "role": payload["role"], "exp": payload["exp"]}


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
    result["memory_hit"] = False
    result["confidence_hint"] = _confidence_hint(float(result.get("confidence", 0.0)), bool(result.get("is_other")))
    if not result.get("is_other") and result.get("label") in CLASSES:
        result["encyclopedia"] = CLASSES[result["label"]]

    # 视觉记忆库检索：若命中已人工审核通过的高相似样本，立即应用人工修正结论
    approved_mem = db.list_approved_memories()
    if approved_mem:
        try:
            q_emb = extract_embedding(data, probs[0])
            hit = match_memory(q_emb, approved_mem, threshold=float(os.environ.get("PLANTLENS_MEMORY_THRESH", "0.88")))
            if hit:
                lbl = hit["label"]
                sim = hit["similarity"]
                result["memory_hit"] = True
                result["memory_match"] = hit
                neg_keywords = ("截图", "非目标", "非植物", "未知")
                matched_cls = next((c for c in CLASSES.values() if c.get("zh") == lbl and not str(c.get("sci", "")).startswith("__")), None)
                if matched_cls:
                    result["label"] = matched_cls["id"]
                    result["label_zh"] = matched_cls["zh"]
                    result["is_other"] = False
                    result["confidence"] = round(max(float(result.get("confidence", 0.0)), sim), 4)
                    result["encyclopedia"] = matched_cls
                    result["reason"] = None
                    result["confidence_hint"] = f"🧠 命中人工审核视觉记忆库（相似度 {sim*100:.1f}%）：已自动应用管理员复核结论！"
                elif any(k in lbl for k in neg_keywords):
                    result["label"] = -1
                    result["label_zh"] = "暂未识别"
                    result["is_other"] = True
                    result["confidence"] = sim
                    result["reason"] = f"命中人工审核记忆库（相似度 {sim*100:.1f}%）：管理员已标注为「{lbl}」"
                    result["confidence_hint"] = "🧠 命中人工审核记忆库：该类图像已被管理员标记为非目标类别。"
                else:
                    result["label"] = -2
                    result["label_zh"] = lbl
                    result["is_other"] = False
                    result["confidence"] = sim
                    result["reason"] = None
                    learned_encyc = next((x for x in autolearn_mgr.list_learned_species() if x.get("zh") == lbl), None)
                    if learned_encyc:
                        result["encyclopedia"] = learned_encyc
                    result["confidence_hint"] = f"🧠 命中自动学习/人工审核视觉记忆库（相似度 {sim*100:.1f}%）：由 {hit.get('reviewer') or 'admin'} 入库！"
        except Exception:  # noqa: BLE001
            pass

    safe_name = Path(file.filename or "upload.jpg").name[:120]
    result["prediction_id"] = db.add_prediction(safe_name, result)
    return result


@app.get("/history")
def get_history(
    label: str | None = Query(default=None),
    q: str | None = Query(default=None),
    start_date: str | None = Query(default=None),
    end_date: str | None = Query(default=None),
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
    file: UploadFile | None = File(default=None),
):
    clean_label = label.strip()[:60]
    clean_img = image_id.strip()[:120]
    clean_note = (note or "").strip()[:300] or None
    if not clean_label or not clean_img:
        return JSONResponse(status_code=400, content={"error": "invalid_input", "message": "image_id 与 label 不能为空"})

    rec = db.add_feedback(clean_img, clean_label, prediction_id=prediction_id, note=clean_note)
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)

    has_image = False
    if file is not None and hasattr(file, "read"):
        raw = await file.read()
        if raw and len(raw) <= MAX_BYTES:
            try:
                clean_jpg = strip_exif_jpeg(raw)
                img_dir = FEEDBACK_DIR / "images"
                img_dir.mkdir(parents=True, exist_ok=True)
                img_file = img_dir / f"{rec['id']}.jpg"
                img_file.write_bytes(clean_jpg)
                db.set_feedback_image(rec["id"], str(img_file))
                rec["image_path"] = str(img_file)
                has_image = True
            except Exception:  # noqa: BLE001
                pass

    with (FEEDBACK_DIR / "candidates.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {
        "queued": True,
        "id": rec["id"],
        "has_image": has_image,
        "status": "candidate_pool",
        "note": "已带原图进入人工复核候选池，管理员审核通过后将立即生效并支持导出微调" if has_image else "已进入人工复核候选池",
    }


@app.get("/feedback-image/{feedback_id}")
def get_feedback_image(feedback_id: str):
    if not re.match(r"^[a-zA-Z0-9_-]{8,64}$", feedback_id):
        return JSONResponse(status_code=400, content={"error": "invalid_id"})
    fb = db.get_feedback(feedback_id)
    if not fb or not fb.get("image_path"):
        return JSONResponse(status_code=404, content={"error": "not_found"})
    p = Path(fb["image_path"])
    if not p.exists():
        p = FEEDBACK_DIR / fb["image_path"]
    if not p.exists():
        return JSONResponse(status_code=404, content={"error": "file_missing"})
    return FileResponse(str(p), media_type="image/jpeg")


@app.get("/stats")
def get_stats(days: int = Query(default=14, ge=1, le=90)):
    return db.stats(days=days)


# ==================== 轻社交（F10 公开观察 / F11 标签交流 / UGC 举报） ====================
@app.get("/observations")
def list_observations(
    species: str | None = Query(default=None),
    city: str | None = Query(default=None),
    season: str | None = Query(default=None),
    limit: int = Query(default=60, ge=1, le=200),
):
    return {"items": db.list_observations(species=species, city=city, season=season, limit=limit)}


@app.post("/observations")
def create_observation(payload: dict = Body(...)):
    author = str(payload.get("author", "植物同好")).strip()[:30] or "植物同好"
    species = str(payload.get("species", "")).strip()[:40]
    city = str(payload.get("city", "校园")).strip()[:30] or "校园"
    season = str(payload.get("season", "春季")).strip()[:16] or "春季"
    note = str(payload.get("note", "")).strip()[:400]
    if not species or not note:
        return JSONResponse(status_code=400, content={"error": "invalid_input", "message": "物种名称与观察笔记不能为空"})
    err = _check_ugc_text(f"{author} {species} {city} {note}")
    if err:
        return JSONResponse(status_code=400, content={"error": "ugc_blocked", "message": err})
    item = db.add_observation(author, species, city, season, note)
    return {"ok": True, "item": item}


@app.get("/chat/messages")
def list_chat(room_tag: str | None = Query(default=None), limit: int = Query(default=80, ge=1, le=200)):
    return {"items": db.list_chat_messages(room_tag=room_tag, limit=limit)}


@app.post("/chat/messages")
def post_chat(payload: dict = Body(...)):
    room_tag = str(payload.get("room_tag", "#全部交流")).strip()[:30] or "#全部交流"
    if not room_tag.startswith("#"):
        room_tag = "#" + room_tag
    author = str(payload.get("author", "植物同好")).strip()[:30] or "植物同好"
    content = str(payload.get("content", "")).strip()[:300]
    if not content:
        return JSONResponse(status_code=400, content={"error": "invalid_input", "message": "消息内容不能为空"})
    err = _check_ugc_text(f"{author} {content}")
    if err:
        return JSONResponse(status_code=400, content={"error": "ugc_blocked", "message": err})
    item = db.add_chat_message(room_tag, author, content)
    return {"ok": True, "item": item}


@app.post("/ugc/report")
def report_ugc(payload: dict = Body(...)):
    target_type = str(payload.get("target_type", "")).strip()
    target_id = str(payload.get("target_id", "")).strip()[:64]
    reporter = str(payload.get("reporter", "匿名用户")).strip()[:30] or "匿名用户"
    reason = str(payload.get("reason", "不当内容")).strip()[:200] or "不当内容"
    if target_type not in ("observation", "message") or not target_id:
        return JSONResponse(status_code=400, content={"error": "invalid_input", "message": "举报目标参数不合法"})
    item = db.add_report(target_type, target_id, reporter, reason)
    return {"ok": True, "item": item, "note": "举报已提交，管理员将在后台审核处理"}


# ==================== 管理员后台接口（RBAC 保护） ====================
@app.get("/admin/feedbacks")
def admin_list_feedbacks(
    status: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
):
    _, err = _require_admin(authorization)
    if err is not None:
        return err
    return {"items": db.list_feedbacks(status=status)}


@app.get("/admin/feedbacks/export")
def admin_export_approved_zip(authorization: str | None = Header(default=None)):
    admin, err = _require_admin(authorization)
    if err is not None:
        return err
    approved = db.list_feedbacks(status="approved", limit=200)
    buf = io.BytesIO()
    count = 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        csv_buf = io.StringIO()
        writer = csv.writer(csv_buf)
        writer.writerow(["feedback_id", "image_relpath", "label_zh", "reviewer", "reviewed_at", "note"])
        for it in approved:
            ip = it.get("image_path")
            if ip and Path(ip).exists():
                rel = f"images/{it['id']}.jpg"
                zf.write(ip, arcname=rel)
                writer.writerow([it["id"], rel, it["suggested_label"], it.get("reviewer") or "", it.get("reviewed_at") or "", it.get("note") or ""])
                count += 1
        zf.writestr("approved_train.csv", csv_buf.getvalue().encode("utf-8-sig"))
        zf.writestr(
            "README_COLAB.txt",
            "PlantLens 人工审核增量微调包\n"
            f"包含已审核带原图样本数: {count}\n"
            "用法：上传至 Google Drive PlantLens/ 目录，在 Colab L4 Notebook 中合并 approved_train.csv 跑 5-10 轮微调后导出新版 ONNX，再在后台热切换即可。\n",
        )
    db.add_audit_log(admin["sub"], "export_incremental_zip", f"samples={count}")
    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=plantlens_approved_incremental.zip"},
    )


@app.post("/admin/feedbacks/{feedback_id}/review")
def admin_review_feedback(
    feedback_id: str,
    payload: dict = Body(...),
    authorization: str | None = Header(default=None),
):
    admin, err = _require_admin(authorization)
    if err is not None:
        return err
    decision = str(payload.get("decision", "")).strip()
    comment = str(payload.get("comment", "")).strip()[:300] or None
    if decision not in ("approved", "rejected"):
        return JSONResponse(status_code=400, content={"error": "invalid_decision", "message": "decision 必须是 approved 或 rejected"})

    emb = None
    if decision == "approved":
        fb = db.get_feedback(feedback_id)
        if fb and fb.get("image_path"):
            p = Path(fb["image_path"])
            if not p.exists():
                p = FEEDBACK_DIR / fb["image_path"]
            if p.exists():
                try:
                    raw = p.read_bytes()
                    probs = predictor.predict(preprocess(raw))[0] if predictor.ready else None
                    emb = extract_embedding(raw, probs)
                except Exception:  # noqa: BLE001
                    emb = None

    updated = db.review_feedback(feedback_id, decision=decision, reviewer=admin["sub"], comment=comment, embedding=emb)
    if not updated:
        return JSONResponse(status_code=404, content={"error": "not_found", "message": "未找到该反馈记录"})

    # 陌生类别审核通过后自动触发自主学习（联网爬百科 + Pl@ntNet 采图 + 特征训练）
    autolearn_job = None
    if decision == "approved" and os.environ.get("PLANTLENS_AUTOLEARN_ON_REVIEW", "1") == "1":
        lbl = str(updated.get("suggested_label") or "").strip()
        known_zh = {str(c.get("zh", "")).strip() for c in CLASSES.values()}
        neg_keywords = ("截图", "非目标", "非植物", "未知", "无关", "动物", "猫", "狗")
        already_learned = any(x.get("zh") == lbl for x in autolearn_mgr.list_learned_species())
        already_running = any(
            j.get("status") == "running" and lbl in (j.get("queries") or [])
            for j in autolearn_mgr.list_jobs()
        )
        if lbl and lbl not in known_zh and not any(k in lbl for k in neg_keywords) and not already_learned and not already_running:
            try:
                autolearn_job = autolearn_mgr.start_job(
                    queries=[lbl],
                    samples_per_species=int(os.environ.get("PLANTLENS_AUTOLEARN_SAMPLES", "10")),
                    actor=admin["sub"],
                )
            except Exception:  # noqa: BLE001
                autolearn_job = None

    detail = f"{updated.get('suggested_label')} | memory={'on' if emb else 'off'}"
    if autolearn_job:
        detail += f" | autolearn_job={autolearn_job['id']}"
    db.add_audit_log(admin["sub"], f"review_{decision}", feedback_id, detail)
    return {
        "ok": True,
        "memory_indexed": bool(emb),
        "autolearn_triggered": autolearn_job is not None,
        "autolearn_job_id": autolearn_job["id"] if autolearn_job else None,
        "item": updated,
    }


@app.put("/admin/classes/{class_id}")
def admin_update_class(
    class_id: int,
    payload: dict = Body(...),
    authorization: str | None = Header(default=None),
):
    admin, err = _require_admin(authorization)
    if err is not None:
        return err
    if class_id not in CLASSES:
        return JSONResponse(status_code=404, content={"error": "not_found", "message": f"未找到类别 ID={class_id}"})
    entry = CLASSES[class_id]
    editable = ("family", "bloom", "features", "similar", "habitat")
    changed = []
    for k in editable:
        if k in payload and isinstance(payload[k], str):
            val = payload[k].strip()[:400]
            if val:
                entry[k] = val
                changed.append(k)
    if not changed:
        return JSONResponse(status_code=400, content={"error": "no_changes", "message": "未提供有效可编辑字段"})
    text = json.dumps(SPEC, ensure_ascii=False, indent=2)
    CLASSES_PATH.write_text(text, encoding="utf-8")
    if FRONTEND_ENCYC_PATH.parent.exists():
        FRONTEND_ENCYC_PATH.write_text(text, encoding="utf-8")
    db.add_audit_log(admin["sub"], "update_encyclopedia", f"class:{class_id}:{entry['zh']}", ",".join(changed))
    return {"ok": True, "class": entry}


@app.get("/admin/models")
def admin_list_models(authorization: str | None = Header(default=None)):
    _, err = _require_admin(authorization)
    if err is not None:
        return err
    return {"current": predictor.model_path.name, "available": list_available_models()}


@app.post("/admin/models/switch")
def admin_switch_model(
    payload: dict = Body(...),
    authorization: str | None = Header(default=None),
):
    admin, err = _require_admin(authorization)
    if err is not None:
        return err
    name = str(payload.get("name", "")).strip()
    if not name:
        return JSONResponse(status_code=400, content={"error": "invalid_input", "message": "请提供模型文件名"})
    try:
        res = predictor.switch_model(name)
    except ModelError as exc:
        return JSONResponse(status_code=400, content={"error": "switch_failed", "message": str(exc)})
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(status_code=500, content={"error": "switch_failed", "message": f"切换失败：{exc}"})
    db.add_audit_log(admin["sub"], "switch_model", res["current"], f"from={res['previous']} ({res['load_ms']}ms)")
    return {"ok": True, **res}


@app.post("/admin/models/reload")
def admin_reload_bundle(authorization: str | None = Header(default=None)):
    """重新读取磁盘上的当前模型和类别表，供发布脚本在不停机时调用。"""
    admin, err = _require_admin(authorization)
    if err is not None:
        return err
    try:
        res = predictor.reload_bundle(predictor.model_path, CLASSES_PATH)
        global SPEC, CLASSES
        SPEC = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
        CLASSES = {c["id"]: c for c in SPEC.get("classes", [])}
        autolearn_mgr.classes_dict = CLASSES
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(status_code=500, content={"error": "reload_failed", "message": str(exc)})
    db.add_audit_log(admin["sub"], "reload_bundle", res["current"], f"classes={res['num_classes']}")
    return {"ok": True, **res}


@app.post("/internal/reload")
def internal_reload_bundle(x_plantlens_reload_token: str | None = Header(default=None)):
    """给本机自动发布器使用的受保护热加载接口。"""
    expected = os.environ.get("PLANTLENS_RELOAD_TOKEN", "").strip()
    if not expected or x_plantlens_reload_token != expected:
        return JSONResponse(status_code=404, content={"error": "not_found"})
    try:
        res = predictor.reload_bundle(predictor.model_path, CLASSES_PATH)
        global SPEC, CLASSES
        SPEC = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
        CLASSES = {c["id"]: c for c in SPEC.get("classes", [])}
        autolearn_mgr.classes_dict = CLASSES
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(status_code=500, content={"error": "reload_failed", "message": str(exc)})
    db.add_audit_log("autoretrain", "reload_bundle", res["current"], f"classes={res['num_classes']}")
    return {"ok": True, **res}


@app.get("/admin/audit")
def admin_audit(limit: int = Query(default=100, ge=1, le=300), authorization: str | None = Header(default=None)):
    _, err = _require_admin(authorization)
    if err is not None:
        return err
    return {"items": db.list_audit_logs(limit=limit)}


@app.get("/admin/users")
def admin_users(authorization: str | None = Header(default=None)):
    _, err = _require_admin(authorization)
    if err is not None:
        return err
    return {"items": db.list_users()}


@app.get("/admin/reports")
def admin_reports(status: str | None = Query(default=None), authorization: str | None = Header(default=None)):
    _, err = _require_admin(authorization)
    if err is not None:
        return err
    return {"items": db.list_reports(status=status)}


@app.post("/admin/reports/{report_id}/handle")
def admin_handle_report(
    report_id: str,
    payload: dict = Body(...),
    authorization: str | None = Header(default=None),
):
    admin, err = _require_admin(authorization)
    if err is not None:
        return err
    action = str(payload.get("action", "")).strip()
    if action not in ("hide", "dismiss"):
        return JSONResponse(status_code=400, content={"error": "invalid_action", "message": "action 必须是 hide 或 dismiss"})
    updated = db.handle_report(report_id, action=action, handler=admin["sub"])
    if not updated:
        return JSONResponse(status_code=404, content={"error": "not_found", "message": "未找到该举报记录"})
    db.add_audit_log(admin["sub"], f"ugc_report_{action}", f"{updated['target_type']}:{updated['target_id']}", updated["reason"])
    return {"ok": True, "item": updated}


# ─── Auto-Learn Engine (联网爬取百科 + Pl@ntNet 采图 + 自动特征训练) ───
@app.post("/admin/autolearn/start")
def admin_autolearn_start(payload: dict = Body(...), authorization: str | None = Header(default=None)):
    admin, err = _require_admin(authorization)
    if err is not None:
        return err
    raw_queries = payload.get("queries")
    if isinstance(raw_queries, str):
        queries = [x.strip() for x in re.split(r"[,，;\n]+", raw_queries) if x.strip()]
    elif isinstance(raw_queries, list):
        queries = [str(x).strip() for x in raw_queries if str(x).strip()]
    else:
        queries = []
    if not queries:
        return JSONResponse(status_code=400, content={"error": "empty_queries", "message": "请输入至少一个植物名称或拉丁学名"})
    if len(queries) > 10:
        return JSONResponse(status_code=400, content={"error": "too_many_queries", "message": "单次最多批量学习 10 个物种"})
    n_samples = int(payload.get("samples_per_species", 10))
    job = autolearn_mgr.start_job(queries=queries, samples_per_species=n_samples, actor=admin["sub"])
    return {"ok": True, "job": job}


@app.get("/admin/autolearn/jobs")
def admin_autolearn_jobs(authorization: str | None = Header(default=None)):
    _, err = _require_admin(authorization)
    if err is not None:
        return err
    return {"items": autolearn_mgr.list_jobs()}


@app.get("/admin/autolearn/jobs/{job_id}")
def admin_autolearn_job_detail(job_id: str, authorization: str | None = Header(default=None)):
    _, err = _require_admin(authorization)
    if err is not None:
        return err
    job = autolearn_mgr.get_job(job_id)
    if not job:
        return JSONResponse(status_code=404, content={"error": "not_found", "message": "未找到该自动学习任务"})
    return {"job": job}


@app.get("/admin/autolearn/species")
def admin_autolearn_species(authorization: str | None = Header(default=None)):
    _, err = _require_admin(authorization)
    if err is not None:
        return err
    return {"items": autolearn_mgr.list_learned_species()}


if DOCS_DIR.exists():
    app.mount("/", StaticFiles(directory=str(DOCS_DIR), html=True), name="frontend")
