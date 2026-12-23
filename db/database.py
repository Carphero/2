"""SQLite 持久化存储 — 单图检测历史、人工复核结论与批量任务状态。"""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import config


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


class Database:
    """线程安全 SQLite 存储封装（开启 WAL 模式支撑并发批量任务）。"""

    def __init__(self, db_path: Path = config.DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._write_lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS detections (
                    id TEXT PRIMARY KEY,
                    batch_id TEXT,
                    filename TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    image_url TEXT NOT NULL,
                    thumbnail_url TEXT NOT NULL,
                    image_path TEXT NOT NULL,
                    thumbnail_path TEXT NOT NULL,
                    artifact_dir TEXT NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    file_size INTEGER NOT NULL,
                    mime_type TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    risk_level TEXT NOT NULL,
                    risk_label TEXT NOT NULL,
                    has_watermark INTEGER NOT NULL DEFAULT 0,
                    has_c2pa INTEGER NOT NULL DEFAULT 0,
                    has_aigc_metadata INTEGER NOT NULL DEFAULT 0,
                    watermark_summary TEXT DEFAULT '',
                    review_status TEXT NOT NULL DEFAULT 'pending',
                    review_note TEXT DEFAULT '',
                    elapsed_ms REAL NOT NULL DEFAULT 0,
                    engine_scores_json TEXT NOT NULL,
                    full_report_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_detections_created_at ON detections(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_detections_risk_level ON detections(risk_level);
                CREATE INDEX IF NOT EXISTS idx_detections_review_status ON detections(review_status);
                CREATE INDEX IF NOT EXISTS idx_detections_batch_id ON detections(batch_id);

                CREATE TABLE IF NOT EXISTS batch_jobs (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    total_count INTEGER NOT NULL,
                    completed_count INTEGER NOT NULL DEFAULT 0,
                    failed_count INTEGER NOT NULL DEFAULT 0,
                    high_risk_count INTEGER NOT NULL DEFAULT 0,
                    medium_risk_count INTEGER NOT NULL DEFAULT 0,
                    low_risk_count INTEGER NOT NULL DEFAULT 0,
                    watermark_count INTEGER NOT NULL DEFAULT 0,
                    items_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_batch_jobs_created_at ON batch_jobs(created_at DESC);
                """
            )

    # ------------------------------------------------------------------
    # Detections CRUD
    # ------------------------------------------------------------------
    def insert_detection(self, record: Dict[str, Any]) -> None:
        now = utc_now_iso()
        with self._write_lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO detections (
                    id, batch_id, filename, file_hash,
                    image_url, thumbnail_url, image_path, thumbnail_path, artifact_dir,
                    width, height, file_size, mime_type,
                    risk_score, risk_level, risk_label,
                    has_watermark, has_c2pa, has_aigc_metadata, watermark_summary,
                    review_status, review_note, elapsed_ms,
                    engine_scores_json, full_report_json, created_at, updated_at
                ) VALUES (
                    ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?
                )
                """,
                (
                    record["id"],
                    record.get("batch_id"),
                    record["filename"],
                    record["file_hash"],
                    record["image_url"],
                    record["thumbnail_url"],
                    record["image_path"],
                    record["thumbnail_path"],
                    record["artifact_dir"],
                    record["width"],
                    record["height"],
                    record["file_size"],
                    record["mime_type"],
                    record["risk_score"],
                    record["risk_level"],
                    record["risk_label"],
                    1 if record.get("has_watermark") else 0,
                    1 if record.get("has_c2pa") else 0,
                    1 if record.get("has_aigc_metadata") else 0,
                    record.get("watermark_summary", ""),
                    record.get("review_status", "pending"),
                    record.get("review_note", ""),
                    record["elapsed_ms"],
                    json.dumps(record["engine_scores"], ensure_ascii=False),
                    json.dumps(record["full_report"], ensure_ascii=False),
                    record.get("created_at", now),
                    now,
                ),
            )

    def _row_to_summary(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "batch_id": row["batch_id"],
            "filename": row["filename"],
            "file_hash": row["file_hash"],
            "image_url": row["image_url"],
            "thumbnail_url": row["thumbnail_url"],
            "width": row["width"],
            "height": row["height"],
            "file_size": row["file_size"],
            "mime_type": row["mime_type"],
            "risk_score": row["risk_score"],
            "risk_level": row["risk_level"],
            "risk_label": row["risk_label"],
            "has_watermark": bool(row["has_watermark"]),
            "has_c2pa": bool(row["has_c2pa"]),
            "has_aigc_metadata": bool(row["has_aigc_metadata"]),
            "has_any_provenance": bool(row["has_watermark"] or row["has_c2pa"] or row["has_aigc_metadata"]),
            "watermark_summary": row["watermark_summary"],
            "review_status": row["review_status"],
            "review_note": row["review_note"],
            "elapsed_ms": row["elapsed_ms"],
            "engine_scores": json.loads(row["engine_scores_json"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_detections(
        self,
        risk_level: Optional[str] = None,
        has_watermark: Optional[bool] = None,
        review_status: Optional[str] = None,
        search: Optional[str] = None,
        batch_id: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[List[Dict[str, Any]], int]:
        clauses: List[str] = []
        params: List[Any] = []

        if risk_level and risk_level != "all":
            clauses.append("risk_level = ?")
            params.append(risk_level)
        if has_watermark is True:
            clauses.append("(has_watermark = 1 OR has_c2pa = 1 OR has_aigc_metadata = 1)")
        elif has_watermark is False:
            clauses.append("(has_watermark = 0 AND has_c2pa = 0 AND has_aigc_metadata = 0)")
        if review_status and review_status != "all":
            clauses.append("review_status = ?")
            params.append(review_status)
        if search and search.strip():
            clauses.append("filename LIKE ?")
            params.append(f"%{search.strip()}%")
        if batch_id:
            clauses.append("batch_id = ?")
            params.append(batch_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._connect() as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM detections {where_sql}", params).fetchone()[0]
            rows = conn.execute(
                f"""
                SELECT * FROM detections
                {where_sql}
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                [*params, int(limit), int(offset)],
            ).fetchall()

        return [self._row_to_summary(r) for r in rows], int(total)

    def get_detection(self, record_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM detections WHERE id = ?", (record_id,)).fetchone()
        if row is None:
            return None
        report = json.loads(row["full_report_json"])
        report["review_status"] = row["review_status"]
        report["review_note"] = row["review_note"]
        report["updated_at"] = row["updated_at"]
        return report

    def update_review(
        self, record_id: str, review_status: str, review_note: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        now = utc_now_iso()
        with self._write_lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM detections WHERE id = ?", (record_id,)).fetchone()
            if row is None:
                return None
            note_val = row["review_note"] if review_note is None else review_note
            conn.execute(
                "UPDATE detections SET review_status = ?, review_note = ?, updated_at = ? WHERE id = ?",
                (review_status, note_val, now, record_id),
            )
        return self.get_detection(record_id)

    def delete_detection(self, record_id: str) -> bool:
        with self._write_lock, self._connect() as conn:
            row = conn.execute(
                "SELECT image_path, thumbnail_path, artifact_dir FROM detections WHERE id = ?",
                (record_id,),
            ).fetchone()
            if row is None:
                return False
            conn.execute("DELETE FROM detections WHERE id = ?", (record_id,))

        # 清理磁盘关联文件
        for p_str in (row["image_path"], row["thumbnail_path"]):
            try:
                p = Path(p_str)
                if p.exists() and p.is_file():
                    p.unlink()
            except Exception:
                pass
        try:
            adir = Path(row["artifact_dir"])
            if adir.exists() and adir.is_dir():
                shutil.rmtree(adir, ignore_errors=True)
        except Exception:
            pass
        return True

    def get_stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN risk_level = 'high' THEN 1 ELSE 0 END) AS high_risk,
                    SUM(CASE WHEN risk_level = 'medium' THEN 1 ELSE 0 END) AS medium_risk,
                    SUM(CASE WHEN risk_level = 'low' THEN 1 ELSE 0 END) AS low_risk,
                    SUM(CASE WHEN has_watermark = 1 OR has_c2pa = 1 OR has_aigc_metadata = 1 THEN 1 ELSE 0 END) AS with_provenance,
                    SUM(CASE WHEN review_status = 'pending' THEN 1 ELSE 0 END) AS pending_review,
                    SUM(CASE WHEN review_status = 'confirmed_fake' THEN 1 ELSE 0 END) AS confirmed_fake,
                    SUM(CASE WHEN review_status = 'confirmed_real' THEN 1 ELSE 0 END) AS confirmed_real,
                    SUM(CASE WHEN review_status = 'false_positive' THEN 1 ELSE 0 END) AS false_positive,
                    AVG(elapsed_ms) AS avg_elapsed_ms
                FROM detections
                """
            ).fetchone()
        return {
            "total": int(row["total"] or 0),
            "high_risk": int(row["high_risk"] or 0),
            "medium_risk": int(row["medium_risk"] or 0),
            "low_risk": int(row["low_risk"] or 0),
            "with_provenance": int(row["with_provenance"] or 0),
            "pending_review": int(row["pending_review"] or 0),
            "confirmed_fake": int(row["confirmed_fake"] or 0),
            "confirmed_real": int(row["confirmed_real"] or 0),
            "false_positive": int(row["false_positive"] or 0),
            "avg_elapsed_ms": round(float(row["avg_elapsed_ms"] or 0.0), 1),
        }

    # ------------------------------------------------------------------
    # Batch Jobs CRUD
    # ------------------------------------------------------------------
    def upsert_batch_job(self, job: Dict[str, Any]) -> None:
        now = utc_now_iso()
        with self._write_lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO batch_jobs (
                    id, status, total_count, completed_count, failed_count,
                    high_risk_count, medium_risk_count, low_risk_count, watermark_count,
                    items_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    status = excluded.status,
                    completed_count = excluded.completed_count,
                    failed_count = excluded.failed_count,
                    high_risk_count = excluded.high_risk_count,
                    medium_risk_count = excluded.medium_risk_count,
                    low_risk_count = excluded.low_risk_count,
                    watermark_count = excluded.watermark_count,
                    items_json = excluded.items_json,
                    updated_at = excluded.updated_at
                """,
                (
                    job["id"],
                    job["status"],
                    job["total_count"],
                    job["completed_count"],
                    job["failed_count"],
                    job["high_risk_count"],
                    job["medium_risk_count"],
                    job["low_risk_count"],
                    job["watermark_count"],
                    json.dumps(job["items"], ensure_ascii=False),
                    job.get("created_at", now),
                    now,
                ),
            )

    def get_batch_job(self, batch_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM batch_jobs WHERE id = ?", (batch_id,)).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "status": row["status"],
            "total_count": row["total_count"],
            "completed_count": row["completed_count"],
            "failed_count": row["failed_count"],
            "high_risk_count": row["high_risk_count"],
            "medium_risk_count": row["medium_risk_count"],
            "low_risk_count": row["low_risk_count"],
            "watermark_count": row["watermark_count"],
            "items": json.loads(row["items_json"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_batch_jobs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM batch_jobs ORDER BY created_at DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [
            {
                "id": r["id"],
                "status": r["status"],
                "total_count": r["total_count"],
                "completed_count": r["completed_count"],
                "failed_count": r["failed_count"],
                "high_risk_count": r["high_risk_count"],
                "medium_risk_count": r["medium_risk_count"],
                "low_risk_count": r["low_risk_count"],
                "watermark_count": r["watermark_count"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]
