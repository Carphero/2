"""标准 REST API 路由（单图同步检测、批量异步队列、引擎开关状态、历史复核 CRUD、系统健康）。"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import torch
from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

import config
from services.hf_network import get_hf_network_status

router = APIRouter(prefix="/api/v1", tags=["AI 图像伪造检测平台 API"])


class EnginePatchRequest(BaseModel):
    enabled: Optional[bool] = Field(default=None, description="开启或关闭该检测引擎")
    weight: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="更新融合权重（0~1）")
    reload: Optional[bool] = Field(default=False, description="是否重新加载该引擎权重")


class ReviewUpdateRequest(BaseModel):
    review_status: str = Field(
        ...,
        pattern="^(pending|confirmed_fake|confirmed_real|false_positive)$",
        description="复核结论：pending | confirmed_fake | confirmed_real | false_positive",
    )
    review_note: Optional[str] = Field(default=None, max_length=500, description="人工复核备注")


def _get_services(request: Request):
    return (
        request.app.state.registry,
        request.app.state.db,
        request.app.state.detection_service,
        request.app.state.batch_service,
    )


@router.get("/health", summary="系统运行状态与 GPU 遥测")
async def health_check(request: Request) -> Dict[str, Any]:
    registry, db, _, _ = _get_services(request)
    gpu_info: Dict[str, Any] = {"available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        allocated_mb = torch.cuda.memory_allocated(0) / (1024 * 1024)
        reserved_mb = torch.cuda.memory_reserved(0) / (1024 * 1024)
        total_mb = props.total_memory / (1024 * 1024)
        gpu_info.update(
            {
                "name": props.name,
                "vram_total_mb": round(total_mb, 1),
                "vram_allocated_mb": round(allocated_mb, 1),
                "vram_reserved_mb": round(reserved_mb, 1),
                "fp16_enabled": config.USE_FP16,
            }
        )

    return {
        "status": "ok",
        "app": config.APP_TITLE,
        "version": config.APP_VERSION,
        "gpu": gpu_info,
        "hf_network": get_hf_network_status(),
        "engines_count": len(registry.list_all()),
        "stats": db.get_stats(),
    }


@router.get("/stats", summary="检测总览统计")
async def get_stats(request: Request) -> Dict[str, Any]:
    _, db, _, _ = _get_services(request)
    return db.get_stats()


# ------------------------------------------------------------------
# 检测引擎状态与按需开关
# ------------------------------------------------------------------
@router.get("/engines", summary="获取全部检测引擎状态（GPU/CPU/降级/未加载/开关）")
async def list_engines(request: Request) -> Dict[str, Any]:
    registry, _, _, _ = _get_services(request)
    return {
        "engines": registry.get_status_snapshot(),
        "hf_network": get_hf_network_status(),
    }


@router.patch("/engines/{engine_name}", summary="开关指定检测引擎、调整权重或重新加载")
async def update_engine(
    engine_name: str, body: EnginePatchRequest, request: Request
) -> Dict[str, Any]:
    registry, _, _, _ = _get_services(request)
    if registry.get(engine_name) is None:
        raise HTTPException(status_code=404, detail=f"未找到检测引擎: {engine_name}")

    info = None
    if body.enabled is not None:
        info = registry.set_enabled(engine_name, body.enabled)
    if body.weight is not None:
        info = registry.set_weight(engine_name, body.weight)
    if body.reload:
        info = registry.reload_detector(engine_name)
    if info is None:
        info = registry.get(engine_name).get_info()
    return {"engine": info}


# ------------------------------------------------------------------
# 单图深度检测（同步）
# ------------------------------------------------------------------
@router.post("/detect", summary="单图深度伪造检测（同步返回完整诊断报告）")
async def detect_single_image(
    request: Request,
    file: UploadFile = File(..., description="待检测图像文件（JPG/PNG/WebP/BMP/TIFF）"),
    engines: Optional[str] = Form(
        default=None,
        description="可选：逗号分隔的引擎名称白名单；留空则使用当前全部已启用引擎",
    ),
) -> Dict[str, Any]:
    _, _, detection_service, _ = _get_services(request)
    raw_bytes = await file.read()
    enabled_list = [e.strip() for e in engines.split(",") if e.strip()] if engines else None

    try:
        import asyncio

        report = await asyncio.to_thread(
            detection_service.analyze_image_bytes,
            raw_bytes,
            file.filename or "upload.png",
            None,
            enabled_list,
        )
        return report
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"检测执行失败: {exc}") from exc


# ------------------------------------------------------------------
# 批量上传检测（异步队列 + 轮询 + 导出）
# ------------------------------------------------------------------
@router.post("/batch", summary="提交批量检测任务（异步队列并发处理）")
async def submit_batch_detection(
    request: Request,
    files: List[UploadFile] = File(..., description="批量上传的多张图像文件"),
    engines: Optional[str] = Form(default=None, description="可选：逗号分隔引擎白名单"),
) -> Dict[str, Any]:
    _, _, _, batch_service = _get_services(request)
    if not files:
        raise HTTPException(status_code=400, detail="请至少上传一张图像")

    payloads: List[tuple[str, bytes]] = []
    for f in files:
        content = await f.read()
        if content:
            payloads.append((f.filename or "image.png", content))

    if not payloads:
        raise HTTPException(status_code=400, detail="所有上传文件均为空")

    enabled_list = [e.strip() for e in engines.split(",") if e.strip()] if engines else None
    return batch_service.submit_batch(payloads, enabled_engines=enabled_list)


@router.get("/batch", summary="获取最近的批量检测任务列表")
async def list_batches(request: Request, limit: int = Query(default=15, ge=1, le=100)) -> Dict[str, Any]:
    _, db, _, _ = _get_services(request)
    return {"batches": db.list_batch_jobs(limit=limit)}


@router.get("/batch/{batch_id}", summary="轮询查询批量检测任务进度与明细")
async def get_batch_status(batch_id: str, request: Request) -> Dict[str, Any]:
    _, _, _, batch_service = _get_services(request)
    job = batch_service.get_batch(batch_id)
    if job is None:
        raise HTTPException(status_code=404, detail="未找到对应批次任务")
    return job


@router.get("/batch/{batch_id}/export", summary="导出批量检测结果（CSV / JSON）")
async def export_batch_results(
    batch_id: str,
    request: Request,
    format: str = Query(default="csv", pattern="^(csv|json)$"),
) -> Response:
    _, _, _, batch_service = _get_services(request)
    job = batch_service.get_batch(batch_id)
    if job is None:
        raise HTTPException(status_code=404, detail="未找到对应批次任务")

    if format == "json":
        content = json.dumps(job, ensure_ascii=False, indent=2)
        return Response(
            content=content,
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{batch_id}.json"'},
        )

    csv_text = batch_service.export_batch_csv(batch_id)
    return Response(
        content=csv_text or "",
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{batch_id}.csv"'},
    )


# ------------------------------------------------------------------
# 历史记录检索、详情与人工复核 CRUD
# ------------------------------------------------------------------
@router.get("/history", summary="分页筛选历史检测记录")
async def list_history(
    request: Request,
    risk_level: Optional[str] = Query(default=None, description="high | medium | low | all"),
    has_watermark: Optional[bool] = Query(default=None, description="是否包含隐形水印/C2PA/AIGC元数据"),
    review_status: Optional[str] = Query(
        default=None, description="pending | confirmed_fake | confirmed_real | false_positive | all"
    ),
    search: Optional[str] = Query(default=None, description="按文件名关键词模糊搜索"),
    batch_id: Optional[str] = Query(default=None, description="按批次 ID 筛选"),
    limit: int = Query(default=30, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Dict[str, Any]:
    _, db, _, _ = _get_services(request)
    items, total = db.list_detections(
        risk_level=risk_level,
        has_watermark=has_watermark,
        review_status=review_status,
        search=search,
        batch_id=batch_id,
        limit=limit,
        offset=offset,
    )
    return {
        "items": items,
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.get("/history/{record_id}", summary="获取单条检测记录的完整诊断报告")
async def get_history_detail(record_id: str, request: Request) -> Dict[str, Any]:
    _, db, _, _ = _get_services(request)
    report = db.get_detection(record_id)
    if report is None:
        raise HTTPException(status_code=404, detail="未找到对应检测记录")
    return report


@router.patch("/history/{record_id}/review", summary="人工标记复核结论与备注")
async def update_history_review(
    record_id: str, body: ReviewUpdateRequest, request: Request
) -> Dict[str, Any]:
    _, db, _, _ = _get_services(request)
    updated = db.update_review(record_id, body.review_status, body.review_note)
    if updated is None:
        raise HTTPException(status_code=404, detail="未找到对应检测记录")
    return updated


@router.delete("/history/{record_id}", summary="删除单条历史记录及其缩略图/热力图文件")
async def delete_history_record(record_id: str, request: Request) -> Dict[str, Any]:
    _, db, _, _ = _get_services(request)
    ok = db.delete_detection(record_id)
    if not ok:
        raise HTTPException(status_code=404, detail="未找到对应检测记录")
    return {"deleted": True, "id": record_id}
