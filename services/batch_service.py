"""批量上传异步检测队列服务 — 兼顾并发调度与 GPU 锁防显存 OOM，支持 CSV / JSON 导出。"""

from __future__ import annotations

import csv
import io
import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import config
from db.database import Database, utc_now_iso
from services.detection_service import DetectionService

logger = logging.getLogger(__name__)


class BatchQueueService:
    """管理异步批量检测任务与实时进度更新。"""

    def __init__(self, detection_service: DetectionService, db: Database) -> None:
        self.detection_service = detection_service
        self.db = db
        self._executor = ThreadPoolExecutor(
            max_workers=config.BATCH_MAX_WORKERS,
            thread_name_prefix="verisight-batch",
        )
        self._jobs_lock = threading.Lock()
        self._active_jobs: Dict[str, Dict[str, Any]] = {}

    def submit_batch(
        self,
        files: List[Tuple[str, bytes]],
        enabled_engines: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        batch_id = f"batch_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()

        items = [
            {
                "index": idx,
                "filename": fname,
                "status": "queued",
                "record_id": None,
                "thumbnail_url": None,
                "risk_score": None,
                "risk_level": None,
                "risk_label": None,
                "has_watermark": False,
                "has_c2pa": False,
                "has_aigc_metadata": False,
                "watermark_summary": "",
                "elapsed_ms": None,
                "error": None,
            }
            for idx, (fname, _) in enumerate(files)
        ]

        job = {
            "id": batch_id,
            "status": "processing" if files else "completed",
            "total_count": len(files),
            "completed_count": 0,
            "failed_count": 0,
            "high_risk_count": 0,
            "medium_risk_count": 0,
            "low_risk_count": 0,
            "watermark_count": 0,
            "items": items,
            "created_at": now,
            "updated_at": now,
        }

        with self._jobs_lock:
            self._active_jobs[batch_id] = job
        self.db.upsert_batch_job(job)

        for idx, (fname, raw_bytes) in enumerate(files):
            self._executor.submit(
                self._process_one_item,
                batch_id,
                idx,
                fname,
                raw_bytes,
                enabled_engines,
            )

        return self.get_batch(batch_id) or job

    def _process_one_item(
        self,
        batch_id: str,
        idx: int,
        filename: str,
        raw_bytes: bytes,
        enabled_engines: Optional[List[str]],
    ) -> None:
        with self._jobs_lock:
            job = self._active_jobs.get(batch_id)
            if job is not None:
                job["items"][idx]["status"] = "processing"
                self.db.upsert_batch_job(job)

        try:
            report = self.detection_service.analyze_image_bytes(
                raw_bytes=raw_bytes,
                filename=filename,
                batch_id=batch_id,
                enabled_engines=enabled_engines,
            )
            with self._jobs_lock:
                job = self._active_jobs[batch_id]
                item = job["items"][idx]
                item.update(
                    {
                        "status": "completed",
                        "record_id": report["id"],
                        "thumbnail_url": report["thumbnail_url"],
                        "risk_score": report["risk_score"],
                        "risk_level": report["risk_level"],
                        "risk_label": report["risk_label"],
                        "has_watermark": report["has_watermark"],
                        "has_c2pa": report["has_c2pa"],
                        "has_aigc_metadata": report["has_aigc_metadata"],
                        "watermark_summary": report["watermark_summary"],
                        "elapsed_ms": report["elapsed_ms"],
                        "error": None,
                    }
                )
                job["completed_count"] += 1
                if report["risk_level"] == "high":
                    job["high_risk_count"] += 1
                elif report["risk_level"] == "medium":
                    job["medium_risk_count"] += 1
                else:
                    job["low_risk_count"] += 1
                if report["has_any_provenance"]:
                    job["watermark_count"] += 1
                self._finalize_if_done_locked(job)
                self.db.upsert_batch_job(job)
        except Exception as exc:
            logger.exception("Batch %s item %s (%s) failed: %s", batch_id, idx, filename, exc)
            with self._jobs_lock:
                job = self._active_jobs[batch_id]
                item = job["items"][idx]
                item.update({"status": "failed", "error": str(exc)})
                job["failed_count"] += 1
                self._finalize_if_done_locked(job)
                self.db.upsert_batch_job(job)

    def _finalize_if_done_locked(self, job: Dict[str, Any]) -> None:
        done = job["completed_count"] + job["failed_count"]
        job["updated_at"] = utc_now_iso()
        if done >= job["total_count"]:
            job["status"] = "failed" if (job["failed_count"] == job["total_count"] and job["total_count"] > 0) else "completed"

    def get_batch(self, batch_id: str) -> Optional[Dict[str, Any]]:
        with self._jobs_lock:
            mem = self._active_jobs.get(batch_id)
            if mem is not None:
                return {
                    **mem,
                    "progress_percent": round(
                        ((mem["completed_count"] + mem["failed_count"]) / max(mem["total_count"], 1)) * 100.0,
                        1,
                    ),
                }
        db_job = self.db.get_batch_job(batch_id)
        if db_job is None:
            return None
        db_job["progress_percent"] = round(
            ((db_job["completed_count"] + db_job["failed_count"]) / max(db_job["total_count"], 1)) * 100.0,
            1,
        )
        return db_job

    def export_batch_csv(self, batch_id: str) -> Optional[str]:
        job = self.get_batch(batch_id)
        if job is None:
            return None

        output = io.StringIO()
        # 写入 UTF-8 BOM 确保 Windows Excel 双击打开中文不乱码
        output.write("\ufeff")
        writer = csv.writer(output)
        writer.writerow(
            [
                "序号",
                "记录ID",
                "文件名",
                "状态",
                "综合风险分(0-100)",
                "风险等级",
                "隐形水印",
                "C2PA凭证",
                "AIGC元数据",
                "水印/凭证摘要",
                "耗时(ms)",
                "错误信息",
            ]
        )
        for item in job["items"]:
            writer.writerow(
                [
                    item["index"] + 1,
                    item.get("record_id") or "",
                    item.get("filename") or "",
                    item.get("status") or "",
                    item.get("risk_score") if item.get("risk_score") is not None else "",
                    item.get("risk_label") or "",
                    "是" if item.get("has_watermark") else "否",
                    "是" if item.get("has_c2pa") else "否",
                    "是" if item.get("has_aigc_metadata") else "否",
                    item.get("watermark_summary") or "",
                    item.get("elapsed_ms") or "",
                    item.get("error") or "",
                ]
            )
        return output.getvalue()
