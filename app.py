"""VeriSight AI · 图像伪造检测平台 (v1) FastAPI 启动入口。"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import config
from api.routes import router as api_router
from db.database import Database
from engines.fft_detector import FFTFrequencyDetector
from engines.hf_aigc_detector import HFAIGCDetector
from engines.registry import DetectorRegistry
from engines.tamper_heatmap_detector import TamperHeatmapDetector
from engines.univfd_detector import UnivFDDetector
from engines.watermark_c2pa_detector import WatermarkC2PADetector
from services.batch_service import BatchQueueService
from services.detection_service import DetectionService
from services.hf_network import configure_hf_endpoint

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("verisight")


def create_registry() -> DetectorRegistry:
    """装配 v1 全部开源检测引擎插件（v2 新模型在此注册即可零侵入生效）。"""
    registry = DetectorRegistry()
    registry.register(HFAIGCDetector(weight=0.36))
    registry.register(UnivFDDetector(weight=0.34))
    registry.register(TamperHeatmapDetector(weight=0.14))
    registry.register(FFTFrequencyDetector(weight=0.08))
    registry.register(WatermarkC2PADetector(weight=0.08))
    return registry


@asynccontextmanager
async def lifespan(app: FastAPI):
    net = configure_hf_endpoint()
    logger.info("HF endpoint configured: %s (mode=%s)", net["endpoint"], net["mode"])

    registry = create_registry()
    db = Database(config.DB_PATH)
    detection_service = DetectionService(registry=registry, db=db)
    batch_service = BatchQueueService(detection_service=detection_service, db=db)

    app.state.registry = registry
    app.state.db = db
    app.state.detection_service = detection_service
    app.state.batch_service = batch_service

    # 启动时立即初始化 CPU 引擎，并在后台线程预热 GPU 深度学习模型，不阻塞 Web 服务启动
    registry.prewarm_all(async_background=config.PREWARM_MODELS)
    logger.info("%s v%s started on http://%s:%s", config.APP_TITLE, config.APP_VERSION, config.HOST, config.PORT)
    yield
    logger.info("Shutting down %s...", config.APP_TITLE)


def create_app() -> FastAPI:
    app = FastAPI(
        title=config.APP_TITLE,
        version=config.APP_VERSION,
        description=(
            "面向内部团队的开源 AI 图像伪造检测平台（v1 基础版）。"
            "集成 HuggingFace AIGC 检测模型、UnivFD (CLIP ViT-L/14)、2D FFT 频域取证、"
            "invisible-watermark / C2PA / 隐式元数据 / LSB 卡方隐写、ELA & 噪声残差篡改热力图与风险融合引擎。"
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)

    # 挂载媒体产物与前端静态资源
    app.mount("/media/uploads", StaticFiles(directory=str(config.UPLOAD_DIR)), name="uploads")
    app.mount("/media/thumbnails", StaticFiles(directory=str(config.THUMBNAIL_DIR)), name="thumbnails")
    app.mount("/media/artifacts", StaticFiles(directory=str(config.ARTIFACT_DIR)), name="artifacts")

    config.STATIC_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_index():
        return FileResponse(str(config.STATIC_DIR / "index.html"))

    return app


app = create_app()


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host=config.HOST,
        port=config.PORT,
        reload=False,
        log_level="info",
    )
