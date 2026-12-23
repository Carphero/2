"""检测引擎插件化框架。"""

from engines.base import (
    BaseDetector,
    DetectorResult,
    EngineStatus,
    EvidenceItem,
    GPU_INFERENCE_LOCK,
    VisualArtifact,
)
from engines.registry import DetectorRegistry

__all__ = [
    "BaseDetector",
    "DetectorResult",
    "DetectorRegistry",
    "EngineStatus",
    "EvidenceItem",
    "GPU_INFERENCE_LOCK",
    "VisualArtifact",
]
