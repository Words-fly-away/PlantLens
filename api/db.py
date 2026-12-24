"""PlantLens SQLite 持久化层（历史记录、反馈审核候选池、邀请制账号与操作审计日志）。"""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from auth import hash_password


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
                        reviewer TEXT,
                        review_comment TEXT,
                        reviewed_at TEXT,
                        created_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_fb_created ON feedbacks(created_at);

                    CREATE TABLE IF NOT EXISTS users (
                        username TEXT PRIMARY KEY,
                        password_hash TEXT NOT NULL,
                        role TEXT NOT NULL DEFAULT 'user',
                        display_name TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS audit_logs (
                        id TEXT PRIMARY KEY,
                        actor TEXT NOT NULL,
                        action TEXT NOT NULL,
                        target TEXT NOT NULL,
                        detail TEXT,
                        created_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_logs(created_at);

                    CREATE TABLE IF NOT EXISTS observations (
                        id TEXT PRIMARY KEY,
                        author TEXT NOT NULL,
                        species TEXT NOT NULL,
                        city TEXT NOT NULL,
                        season TEXT NOT NULL,
                        note TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'visible',
                        created_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_obs_created ON observations(created_at);

                    CREATE TABLE IF NOT EXISTS chat_messages (
                        id TEXT PRIMARY KEY,
                        room_tag TEXT NOT NULL,
                        author TEXT NOT NULL,
                        content TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'visible',
                        created_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_chat_room ON chat_messages(room_tag, created_at);

                    CREATE TABLE IF NOT EXISTS ugc_reports (
                        id TEXT PRIMARY KEY,
                        target_type TEXT NOT NULL,
                        target_id TEXT NOT NULL,
                        reporter TEXT NOT NULL,
                        reason TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'pending',
                        handler TEXT,
                        handled_at TEXT,
                        created_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_rep_created ON ugc_reports(created_at);
                    """
                )
                # 兼容旧库迁移：若缺少审核/原图/特征列则自动补齐
                cols = {r["name"] for r in conn.execute("PRAGMA table_info(feedbacks)").fetchall()}
                for col, ctype in [
                    ("reviewer", "TEXT"),
                    ("review_comment", "TEXT"),
                    ("reviewed_at", "TEXT"),
                    ("image_path", "TEXT"),
                    ("embedding_json", "TEXT"),
                ]:
                    if col not in cols:
                        conn.execute(f"ALTER TABLE feedbacks ADD COLUMN {col} {ctype}")

    def seed_default_users(self, admin_password: str = "PlantLens2026!", tester_password: str = "Invite2026!") -> None:
        """初始化 1 个管理员账号 + 20 个邀请制内测账号（已存在则跳过）。"""
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock, closing(self._connect()) as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            if cnt > 0:
                return
            admin_hash = hash_password(admin_password)
            tester_hash = hash_password(tester_password)
            rows = [("admin", admin_hash, "admin", "系统管理员", now)]
            for i in range(1, 21):
                rows.append((f"tester{i:02d}", tester_hash, "user", f"内测用户 {i:02d}", now))
            with conn:
                conn.executemany(
                    "INSERT OR IGNORE INTO users (username, password_hash, role, display_name, created_at) VALUES (?, ?, ?, ?, ?)",
                    rows,
                )
            # 预置 2 条示例公开观察与 2 条同好交流欢迎消息，开箱即有内容可演示
            if conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 0:
                with conn:
                    conn.executemany(
                        "INSERT INTO observations (id, author, species, city, season, note, status, created_at) VALUES (?, ?, ?, ?, ?, ?, 'visible', ?)",
                        [
                            (str(uuid.uuid4()), "tester01", "银杏", "南昌", "秋季", "校园图书馆南侧银杏大道已经全黄，叶片扇形特征很清晰。", now),
                            (str(uuid.uuid4()), "tester02", "荷花", "南昌", "夏季", "蛟桥园湖面荷花盛开，注意与浮水叶的睡莲区分。", now),
                        ],
                    )
            if conn.execute("SELECT COUNT(*) FROM chat_messages").fetchone()[0] == 0:
                with conn:
                    conn.executemany(
                        "INSERT INTO chat_messages (id, room_tag, author, content, status, created_at) VALUES (?, ?, ?, ?, 'visible', ?)",
                        [
                            (str(uuid.uuid4()), "#全部交流", "tester01", "欢迎来到 PlantLens 植物同好交流频道！按标签可匹配共同兴趣同好。", now),
                            (str(uuid.uuid4()), "#银杏", "tester02", "秋天拍银杏逆光效果最好，大家可以分享各校区的打卡点～", now),
                        ],
                    )

    # ---------------- Users ----------------
    def get_user(self, username: str) -> dict[str, Any] | None:
        with self._lock, closing(self._connect()) as conn:
            r = conn.execute(
                "SELECT username, password_hash, role, display_name, created_at FROM users WHERE username = ?",
                (username,),
            ).fetchone()
        return dict(r) if r else None

    def list_users(self) -> list[dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT username, role, display_name, created_at FROM users ORDER BY role ASC, username ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    # ---------------- Predictions ----------------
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

        items = [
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
            for r in rows
        ]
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

    # ---------------- Feedbacks & Review ----------------
    def add_feedback(
        self,
        image_id: str,
        suggested_label: str,
        prediction_id: str | None = None,
        note: str | None = None,
        image_path: str | None = None,
    ) -> dict[str, Any]:
        fid = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO feedbacks (id, prediction_id, image_id, suggested_label, note, image_path, status, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, 'candidate_pool', ?)
                    """,
                    (fid, prediction_id, image_id, suggested_label, note, image_path, now),
                )
        return {
            "id": fid,
            "prediction_id": prediction_id,
            "image_id": image_id,
            "label": suggested_label,
            "note": note,
            "image_path": image_path,
            "status": "candidate_pool",
            "at": now,
        }

    def get_feedback(self, fid: str) -> dict[str, Any] | None:
        with self._lock, closing(self._connect()) as conn:
            r = conn.execute("SELECT * FROM feedbacks WHERE id = ?", (fid,)).fetchone()
        return dict(r) if r else None

    def set_feedback_image(self, fid: str, image_path: str) -> None:
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute("UPDATE feedbacks SET image_path = ? WHERE id = ?", (image_path, fid))

    def list_approved_memories(self) -> list[dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT id, suggested_label, reviewer, embedding_json
                FROM feedbacks
                WHERE status = 'approved' AND embedding_json IS NOT NULL
                ORDER BY reviewed_at DESC
                """
            ).fetchall()
        out = []
        for r in rows:
            try:
                emb = json.loads(r["embedding_json"])
            except Exception:  # noqa: BLE001
                continue
            out.append({
                "id": r["id"],
                "suggested_label": r["suggested_label"],
                "reviewer": r["reviewer"],
                "embedding": emb,
            })
        return out

    def list_feedbacks(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        limit = max(1, min(200, int(limit)))
        with self._lock, closing(self._connect()) as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM feedbacks WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM feedbacks ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def review_feedback(
        self,
        fid: str,
        decision: str,
        reviewer: str,
        comment: str | None = None,
        embedding: list[float] | None = None,
    ) -> dict[str, Any] | None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        emb_str = json.dumps(embedding) if (decision == "approved" and embedding) else None
        with self._lock, closing(self._connect()) as conn:
            with conn:
                cur = conn.execute(
                    """
                    UPDATE feedbacks
                    SET status = ?, reviewer = ?, review_comment = ?, reviewed_at = ?, embedding_json = ?
                    WHERE id = ?
                    """,
                    (decision, reviewer, comment, now, emb_str, fid),
                )
                if cur.rowcount == 0:
                    return None
            r = conn.execute("SELECT * FROM feedbacks WHERE id = ?", (fid,)).fetchone()
        return dict(r) if r else None

    # ---------------- Audit Logs ----------------
    def add_audit_log(self, actor: str, action: str, target: str, detail: str | None = None) -> str:
        aid = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    "INSERT INTO audit_logs (id, actor, action, target, detail, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (aid, actor, action, target, detail, now),
                )
        return aid

    def list_audit_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM audit_logs ORDER BY created_at DESC LIMIT ?",
                (max(1, min(300, int(limit))),),
            ).fetchall()
        return [dict(r) for r in rows]

    # ---------------- F10 Observations ----------------
    def add_observation(self, author: str, species: str, city: str, season: str, note: str) -> dict[str, Any]:
        oid = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    "INSERT INTO observations (id, author, species, city, season, note, status, created_at) VALUES (?, ?, ?, ?, ?, ?, 'visible', ?)",
                    (oid, author, species, city, season, note, now),
                )
        return {"id": oid, "author": author, "species": species, "city": city, "season": season, "note": note, "status": "visible", "created_at": now}

    def list_observations(
        self, species: str | None = None, city: str | None = None, season: str | None = None, limit: int = 60
    ) -> list[dict[str, Any]]:
        clauses = ["status = 'visible'"]
        params: list[Any] = []
        if species:
            clauses.append("species = ?")
            params.append(species)
        if city:
            clauses.append("city LIKE ?")
            params.append(f"%{city}%")
        if season:
            clauses.append("season = ?")
            params.append(season)
        where = " WHERE " + " AND ".join(clauses)
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT * FROM observations{where} ORDER BY created_at DESC LIMIT ?",
                [*params, max(1, min(200, int(limit)))],
            ).fetchall()
        return [dict(r) for r in rows]

    # ---------------- F11 Tag Chat ----------------
    def add_chat_message(self, room_tag: str, author: str, content: str) -> dict[str, Any]:
        mid = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    "INSERT INTO chat_messages (id, room_tag, author, content, status, created_at) VALUES (?, ?, ?, ?, 'visible', ?)",
                    (mid, room_tag, author, content, now),
                )
        return {"id": mid, "room_tag": room_tag, "author": author, "content": content, "status": "visible", "created_at": now}

    def list_chat_messages(self, room_tag: str | None = None, limit: int = 80) -> list[dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            if room_tag and room_tag != "#全部交流":
                rows = conn.execute(
                    "SELECT * FROM chat_messages WHERE status = 'visible' AND room_tag = ? ORDER BY created_at DESC LIMIT ?",
                    (room_tag, max(1, min(200, int(limit)))),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM chat_messages WHERE status = 'visible' ORDER BY created_at DESC LIMIT ?",
                    (max(1, min(200, int(limit))),),
                ).fetchall()
        return [dict(r) for r in reversed(rows)]

    # ---------------- UGC Reports ----------------
    def add_report(self, target_type: str, target_id: str, reporter: str, reason: str) -> dict[str, Any]:
        rid = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    "INSERT INTO ugc_reports (id, target_type, target_id, reporter, reason, status, created_at) VALUES (?, ?, ?, ?, ?, 'pending', ?)",
                    (rid, target_type, target_id, reporter, reason, now),
                )
        return {"id": rid, "target_type": target_type, "target_id": target_id, "reporter": reporter, "reason": reason, "status": "pending", "created_at": now}

    def list_reports(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM ugc_reports WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, max(1, min(200, int(limit)))),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM ugc_reports ORDER BY created_at DESC LIMIT ?",
                    (max(1, min(200, int(limit))),),
                ).fetchall()
        return [dict(r) for r in rows]

    def handle_report(self, report_id: str, action: str, handler: str) -> dict[str, Any] | None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock, closing(self._connect()) as conn:
            r = conn.execute("SELECT * FROM ugc_reports WHERE id = ?", (report_id,)).fetchone()
            if not r:
                return None
            new_status = "hidden_content" if action == "hide" else "dismissed"
            with conn:
                conn.execute(
                    "UPDATE ugc_reports SET status = ?, handler = ?, handled_at = ? WHERE id = ?",
                    (new_status, handler, now, report_id),
                )
                if action == "hide":
                    tbl = "observations" if r["target_type"] == "observation" else "chat_messages"
                    conn.execute(f"UPDATE {tbl} SET status = 'hidden' WHERE id = ?", (r["target_id"],))
            updated = conn.execute("SELECT * FROM ugc_reports WHERE id = ?", (report_id,)).fetchone()
        return dict(updated) if updated else None

    # ---------------- Stats ----------------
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
            fb_pending = conn.execute("SELECT COUNT(*) FROM feedbacks WHERE status = 'candidate_pool'").fetchone()[0]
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
            "feedback_pending": int(fb_pending or 0),
            "by_species": [
                {"label_zh": r["label_zh"], "count": int(r["cnt"]), "avg_confidence": round(float(r["avg_conf"] or 0.0), 4)}
                for r in by_species
            ],
            "daily": [
                {"day": r["day"], "total": int(r["total"]), "recognized": int(r["recognized"])}
                for r in reversed(daily)
            ],
        }
