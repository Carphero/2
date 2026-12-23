"""核心单图检测编排服务 — 图像校验、缩略图生成、多引擎执行、热力图保存与 SQLite 入库。"""

from __future__ import annotations

import hashlib
import io
import logging
import mimetypes
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image, ImageOps

import config
from db.database import Database, utc_now_iso
from engines.base import DetectorResult, EngineStatus
from engines.fusion import RiskFusionEngine
from engines.registry import DetectorRegistry

logger = logging.getLogger(__name__)


class DetectionService:
    """统一编排单图深度检测全链路。"""

    def __init__(self, registry: DetectorRegistry, db: Database) -> None:
        self.registry = registry
        self.db = db
        self.fusion = RiskFusionEngine()

    def _safe_ext(self, filename: str, pil_format: Optional[str]) -> str:
        ext = Path(filename).suffix.lower()
        if ext in config.ALLOWED_EXTENSIONS:
            return ext
        fmt_map = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp", "TIFF": ".tif"}
        return fmt_map.get((pil_format or "").upper(), ".png")

    def analyze_image_bytes(
        self,
        raw_bytes: bytes,
        filename: str,
        batch_id: Optional[str] = None,
        enabled_engines: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if not raw_bytes:
            raise ValueError("上传文件为空")
        if len(raw_bytes) > config.MAX_UPLOAD_SIZE_MB * 1024 * 1024:
            raise ValueError(f"文件大小超过上限（最大 {config.MAX_UPLOAD_SIZE_MB} MB）")

        try:
            image = Image.open(io.BytesIO(raw_bytes))
            image.load()
        except Exception as exc:
            raise ValueError(f"无法解析图像文件，请确认格式正确: {exc}") from exc

        # 保留原始 info / EXIF，仅在存在 EXIF 旋转标记时规范方向用于视觉模型
        orig_info = dict(image.info or {})
        pil_format = image.format
        oriented_image = ImageOps.exif_transpose(image)
        oriented_image.info = orig_info

        width, height = oriented_image.size
        file_size = len(raw_bytes)
        file_hash = hashlib.sha256(raw_bytes).hexdigest()
        record_id = uuid.uuid4().hex[:16]
        ext = self._safe_ext(filename, pil_format)
        mime_type = mimetypes.guess_type(f"file{ext}")[0] or "image/png"

        # 1. 保存原图与缩略图
        image_path = config.UPLOAD_DIR / f"{record_id}{ext}"
        image_path.write_bytes(raw_bytes)

        thumb_path = config.THUMBNAIL_DIR / f"{record_id}.jpg"
        thumb = oriented_image.convert("RGB")
        thumb.thumbnail((420, 420), Image.Resampling.LANCZOS)
        thumb.save(thumb_path, format="JPEG", quality=86)

        artifact_dir = config.ARTIFACT_DIR / record_id
        artifact_dir.mkdir(parents=True, exist_ok=True)

        image_url = f"/media/uploads/{image_path.name}"
        thumbnail_url = f"/media/thumbnails/{thumb_path.name}"

        # 2. 执行所有已启用的检测引擎
        detectors = self.registry.list_enabled(only_names=enabled_engines)
        context: Dict[str, Any] = {
            "raw_bytes": raw_bytes,
            "filename": filename,
            "file_path": str(image_path),
            "record_id": record_id,
            "width": width,
            "height": height,
        }

        results: List[DetectorResult] = []
        visual_artifacts: Dict[str, Dict[str, Any]] = {}

        for det in detectors:
            try:
                res = det.analyze(oriented_image, context=context)
            except Exception as exc:
                logger.exception("Detector %s failed on %s: %s", det.name, filename, exc)
                res = DetectorResult(
                    engine_name=det.name,
                    display_name=det.display_name,
                    category=det.category,
                    version=det.version,
                    device=det.device,
                    status=EngineStatus.ERROR.value,
                    status_note=f"执行异常: {exc}",
                    score=None,
                    confidence=0.0,
                    weight=det.weight,
                    elapsed_ms=0.0,
                    summary="引擎执行异常，已跳过并重归一化其余引擎。",
                    error=str(exc),
                )

            # 持久化可视化热力图/频谱图产物
            for art in res.artifacts:
                if art.pil_image is not None:
                    out_file = artifact_dir / f"{art.key}.png"
                    art.pil_image.save(out_file, format="PNG")
                    art.url = f"/media/artifacts/{record_id}/{art.key}.png"
                    visual_artifacts[art.key] = {
                        "key": art.key,
                        "label": art.label,
                        "description": art.description,
                        "url": art.url,
                        "overlay_supported": art.overlay_supported,
                    }

            results.append(res)

        # 3. 风险融合评分
        fused = self.fusion.fuse(results)
        total_elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        created_at = utc_now_iso()

        # 提取紧凑子分表，便于历史列表与批量列表快速展示
        engine_scores: Dict[str, Any] = {}
        for r in results:
            engine_scores[r.engine_name] = {
                "display_name": r.display_name,
                "category": r.category,
                "score": round(r.score, 2) if r.score is not None else None,
                "status": r.status,
                "device": r.device,
                "effective_weight": fused["effective_weights"].get(r.engine_name, 0.0),
            }

        # 提取水印/凭证结构化卡片数据
        wm_res = next((r for r in results if r.engine_name == "watermark_c2pa_detector"), None)
        provenance_card = wm_res.details if wm_res else {}

        full_report: Dict[str, Any] = {
            "id": record_id,
            "batch_id": batch_id,
            "filename": filename,
            "file_hash": file_hash,
            "image_url": image_url,
            "thumbnail_url": thumbnail_url,
            "width": width,
            "height": height,
            "file_size": file_size,
            "mime_type": mime_type,
            "risk_score": fused["risk_score"],
            "base_weighted_score": fused["base_weighted_score"],
            "risk_level": fused["risk_level"],
            "risk_label": fused["risk_label"],
            "verdict_summary": fused["verdict_summary"],
            "has_watermark": fused["has_watermark"],
            "has_c2pa": fused["has_c2pa"],
            "has_aigc_metadata": fused["has_aigc_metadata"],
            "has_any_provenance": bool(
                fused["has_watermark"] or fused["has_c2pa"] or fused["has_aigc_metadata"]
            ),
            "watermark_summary": fused["watermark_summary"],
            "effective_weights": fused["effective_weights"],
            "fusion_notes": fused["fusion_notes"],
            "evidences": fused["evidences"],
            "engines": [r.to_public_dict() for r in results],
            "provenance": provenance_card,
            "visuals": {
                "original": {
                    "key": "original",
                    "label": "原图",
                    "description": "上传的原始待检图像",
                    "url": image_url,
                    "overlay_supported": False,
                },
                **visual_artifacts,
            },
            "review_status": "pending",
            "review_note": "",
            "elapsed_ms": total_elapsed_ms,
            "created_at": created_at,
        }

        # 4. 持久化写入 SQLite
        self.db.insert_detection(
            {
                "id": record_id,
                "batch_id": batch_id,
                "filename": filename,
                "file_hash": file_hash,
                "image_url": image_url,
                "thumbnail_url": thumbnail_url,
                "image_path": str(image_path),
                "thumbnail_path": str(thumb_path),
                "artifact_dir": str(artifact_dir),
                "width": width,
                "height": height,
                "file_size": file_size,
                "mime_type": mime_type,
                "risk_score": fused["risk_score"],
                "risk_level": fused["risk_level"],
                "risk_label": fused["risk_label"],
                "has_watermark": fused["has_watermark"],
                "has_c2pa": fused["has_c2pa"],
                "has_aigc_metadata": fused["has_aigc_metadata"],
                "watermark_summary": fused["watermark_summary"],
                "review_status": "pending",
                "review_note": "",
                "elapsed_ms": total_elapsed_ms,
                "engine_scores": engine_scores,
                "full_report": full_report,
                "created_at": created_at,
            }
        )

        return full_report
