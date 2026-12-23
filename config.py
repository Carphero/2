"""全局配置模块 — 支持环境变量覆盖、GPU/FP16 自动检测与 HuggingFace 镜像加速。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List


BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
UPLOAD_DIR: Path = DATA_DIR / "uploads"
THUMBNAIL_DIR: Path = DATA_DIR / "thumbnails"
ARTIFACT_DIR: Path = DATA_DIR / "artifacts"
WEIGHTS_DIR: Path = BASE_DIR / "weights"
UNIVFD_WEIGHTS_DIR: Path = WEIGHTS_DIR / "univfd"
STATIC_DIR: Path = BASE_DIR / "static"
DB_PATH: Path = DATA_DIR / "verisight.db"

for _d in (DATA_DIR, UPLOAD_DIR, THUMBNAIL_DIR, ARTIFACT_DIR, WEIGHTS_DIR, UNIVFD_WEIGHTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# 模型配置（可通过环境变量灵活切换）
HF_AIGC_MODEL_ID: str = os.environ.get("HF_AIGC_MODEL_ID", "Ateeqq/ai-vs-human-image-detector")
HF_AIGC_FALLBACK_MODEL_ID: str = os.environ.get("HF_AIGC_FALLBACK_MODEL_ID", "Organika/sdxl-detector")
HF_AIGC_CANDIDATE_MODELS: List[str] = [
    "Ateeqq/ai-vs-human-image-detector",
    "Organika/sdxl-detector",
]

CLIP_MODEL_ID: str = os.environ.get("CLIP_MODEL_ID", "openai/clip-vit-large-patch14")
UNIVFD_FC_WEIGHTS_PATH: Path = Path(
    os.environ.get("UNIVFD_FC_WEIGHTS_PATH", str(UNIVFD_WEIGHTS_DIR / "fc_weights.pth"))
)

# 推理与性能配置
USE_FP16: bool = os.environ.get("USE_FP16", "true").lower() in ("1", "true", "yes")
PREWARM_MODELS: bool = os.environ.get("PREWARM_MODELS", "true").lower() in ("1", "true", "yes")
MAX_UPLOAD_SIZE_MB: int = int(os.environ.get("MAX_UPLOAD_SIZE_MB", "30"))
MAX_IMAGE_EDGE: int = int(os.environ.get("MAX_IMAGE_EDGE", "2048"))
BATCH_MAX_WORKERS: int = int(os.environ.get("BATCH_MAX_WORKERS", "2"))

# 风险阈值配置
RISK_HIGH_THRESHOLD: float = float(os.environ.get("RISK_HIGH_THRESHOLD", "68.0"))
RISK_MEDIUM_THRESHOLD: float = float(os.environ.get("RISK_MEDIUM_THRESHOLD", "38.0"))

# 服务配置
APP_TITLE: str = "VeriSight AI · 图像伪造检测平台"
APP_VERSION: str = "1.0.0"
HOST: str = os.environ.get("HOST", "0.0.0.0")
PORT: int = int(os.environ.get("PORT", "8000"))

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}
