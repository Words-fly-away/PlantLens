"""PlantLens 轻量级 SQLite 持久化层（零外部依赖，支持历史查询、反馈候选池与统计聚合）。"""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class PlantLensDB:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    label INTEGER NOT NULL,
                    label_zh TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    is_other INTEGER NOT NULL,
                    reason TEXT,
                    elapsed_ms REAL NOT NULL,
                    top5_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_pred_created ON predictions(created_at);
                CREATE INDEX IF NOT EXISTS idx_pred_label ON predictions(label_zh);

                CREATE TABLE IF NOT EXISTS feedbacks (
                    id TEXT PRIMARY KEY,
                    prediction_id TEXT,
                    image_id TEXT NOT NULL,
                    suggested_label TEXT NOT NULL,
                    note TEXT,
                    status TEXT NOT NULL DEFAULT 'candidate_pool',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_fb_created ON feedbacks(created_at);
                """
            )

    def add_prediction(self, filename: str, result: dict[str, Any]) -> str:
        pid = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                """
                INSERT INTO predictions
                  (id, filename, label, label_zh, confidence, is_other, reason, elapsed_ms, top5_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    filename or "upload.jpg",
                    int(result.get("label", -1)),
                    str(result.get("label_zh", "暂未识别")),
                    float(result.get("confidence", 0.0)),
                    1 if result.get("is_other") else 0,
                    result.get("reason"),
                    float(result.get("elapsed_ms", 0.0)),
                    json.dumps(result.get("top5", []), ensure_ascii=False),
                    now,
                ),
            )
        return pid

    def list_predictions(
        self,
        label_zh: str | None = None,
        q: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []
        if label_zh:
            clauses.append("label_zh = ?")
            params.append(label_zh)
        if q:
            clauses.append("(filename LIKE ? OR label_zh LIKE ?)")
            like = f"%{q}%"
            params.extend([like, like])
        if start_date:
            clauses.append("substr(created_at, 1, 10) >= ?")
            params.append(start_date[:10])
        if end_date:
            clauses.append("substr(created_at, 1, 10) <= ?")
            params.append(end_date[:10])

        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        limit = max(1, min(200, int(limit)))
        offset = max(0, int(offset))

        with self._lock, closing(self._connect()) as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM predictions{where}", params).fetchone()[0]
            rows = conn.execute(
                f"""
                SELECT id, filename, label, label_zh, confidence, is_other, reason, elapsed_ms, top5_json, created_at
                FROM predictions{where}
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()

        items = []
        for r in rows:
            items.append(
                {
                    "id": r["id"],
                    "filename": r["filename"],
                    "label": r["label"],
                    "label_zh": r["label_zh"],
                    "confidence": r["confidence"],
                    "is_other": bool(r["is_other"]),
                    "reason": r["reason"],
                    "elapsed_ms": r["elapsed_ms"],
                    "top5": json.loads(r["top5_json"]),
                    "created_at": r["created_at"],
                }
            )
        return {"total": total, "limit": limit, "offset": offset, "items": items}

    def delete_prediction(self, pid: str) -> bool:
        with self._lock, closing(self._connect()) as conn:
            with conn:
                cur = conn.execute("DELETE FROM predictions WHERE id = ?", (pid,))
                return cur.rowcount > 0

    def clear_predictions(self) -> int:
        with self._lock, closing(self._connect()) as conn:
            with conn:
                cur = conn.execute("DELETE FROM predictions")
                return cur.rowcount

    def add_feedback(
        self, image_id: str, suggested_label: str, prediction_id: str | None = None, note: str | None = None
    ) -> dict[str, Any]:
        fid = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                """
                INSERT INTO feedbacks (id, prediction_id, image_id, suggested_label, note, status, created_at)
                VALUES (?, ?, ?, ?, ?, 'candidate_pool', ?)
                """,
                (fid, prediction_id, image_id, suggested_label, note, now),
            )
        return {
            "id": fid,
            "prediction_id": prediction_id,
            "image_id": image_id,
            "label": suggested_label,
            "note": note,
            "status": "candidate_pool",
            "at": now,
        }

    def stats(self, days: int = 14) -> dict[str, Any]:
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN is_other = 0 THEN 1 ELSE 0 END) AS recognized,
                    SUM(CASE WHEN is_other = 1 THEN 1 ELSE 0 END) AS rejected,
                    AVG(confidence) AS avg_conf,
                    AVG(elapsed_ms) AS avg_ms
                FROM predictions
                """
            ).fetchone()
            fb_total = conn.execute("SELECT COUNT(*) FROM feedbacks").fetchone()[0]
            by_species = conn.execute(
                """
                SELECT label_zh, COUNT(*) AS cnt, AVG(confidence) AS avg_conf
                FROM predictions
                GROUP BY label_zh
                ORDER BY cnt DESC
                LIMIT 22
                """
            ).fetchall()
            daily = conn.execute(
                """
                SELECT substr(created_at, 1, 10) AS day,
                       COUNT(*) AS total,
                       SUM(CASE WHEN is_other = 0 THEN 1 ELSE 0 END) AS recognized
                FROM predictions
                GROUP BY day
                ORDER BY day DESC
                LIMIT ?
                """,
                (max(1, min(90, int(days))),),
            ).fetchall()

        total = int(row["total"] or 0)
        recognized = int(row["recognized"] or 0)
        rejected = int(row["rejected"] or 0)
        return {
            "total_predictions": total,
            "recognized_count": recognized,
            "rejected_count": rejected,
            "recognition_rate": round(recognized / total, 4) if total else 0.0,
            "avg_confidence": round(float(row["avg_conf"] or 0.0), 4),
            "avg_elapsed_ms": round(float(row["avg_ms"] or 0.0), 1),
            "feedback_count": int(fb_total or 0),
            "by_species": [
                {"label_zh": r["label_zh"], "count": int(r["cnt"]), "avg_confidence": round(float(r["avg_conf"] or 0.0), 4)}
                for r in by_species
            ],
            "daily": [
                {"day": r["day"], "total": int(r["total"]), "recognized": int(r["recognized"])}
                for r in reversed(daily)
            ],
        }
