"""检测引擎核心抽象基类（BaseDetector）与统一结果数据结构。"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from PIL import Image


# 全局 GPU 推理互斥锁，确保高并发单图/批量任务下显存安全、防止 OOM
GPU_INFERENCE_LOCK = threading.Lock()


class EngineStatus(str, Enum):
    READY = "ready"          # 已加载且运行正常
    DEGRADED = "degraded"    # 降级运行（例如缺少额外权重，回退至兜底策略）
    LOADING = "loading"      # 正在后台加载模型权重
    UNLOADED = "unloaded"    # 尚未加载或初始化失败后离线
    DISABLED = "disabled"    # 用户在前端手动关闭
    ERROR = "error"          # 运行时异常


@dataclass
class EvidenceItem:
    """单条可解释中文证据条目。"""

    title: str
    detail: str
    severity: str = "info"  # info | low | medium | high | positive
    engine: str = ""
    score_impact: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "detail": self.detail,
            "severity": self.severity,
            "engine": self.engine,
            "score_impact": self.score_impact,
        }


@dataclass
class VisualArtifact:
    """检测引擎输出的可视化图像产物（热力图、频谱图等）。"""

    key: str                 # ela_heatmap | noise_residual | fft_spectrum
    label: str               # 前端展示名称
    description: str = ""
    pil_image: Optional[Image.Image] = None
    url: Optional[str] = None
    overlay_supported: bool = False


@dataclass
class DetectorResult:
    """所有检测引擎统一返回的标准结果对象。"""

    engine_name: str
    display_name: str
    category: str
    version: str
    device: str
    status: str
    score: Optional[float]                     # 0.0 - 100.0 风险分（None 表示跳过/未参与打分）
    confidence: float = 0.0                    # 0.0 - 1.0 置信度
    weight: float = 0.0
    elapsed_ms: float = 0.0
    status_note: str = ""
    summary: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    evidences: List[EvidenceItem] = field(default_factory=list)
    artifacts: List[VisualArtifact] = field(default_factory=list)
    error: Optional[str] = None

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "engine_name": self.engine_name,
            "display_name": self.display_name,
            "category": self.category,
            "version": self.version,
            "device": self.device,
            "status": self.status,
            "status_note": self.status_note,
            "score": round(self.score, 2) if self.score is not None else None,
            "confidence": round(self.confidence, 4),
            "weight": round(self.weight, 4),
            "elapsed_ms": round(self.elapsed_ms, 1),
            "summary": self.summary,
            "details": self.details,
            "evidences": [e.to_dict() for e in self.evidences],
            "artifacts": [
                {
                    "key": a.key,
                    "label": a.label,
                    "description": a.description,
                    "url": a.url,
                    "overlay_supported": a.overlay_supported,
                }
                for a in self.artifacts
                if a.url
            ],
            "error": self.error,
        }


class BaseDetector(ABC):
    """
    所有 AI 图像伪造检测引擎插件的统一抽象基类。

    核心必填属性：
    - name: 全局唯一引擎标识（如 'hf_aigc_detector'）
    - category: 检测类别（'ai_generation' | 'frequency_forensics' | 'watermark_provenance' | 'tamper_localization'）
    - version: 引擎版本号
    - device: 当前运行设备（如 'cuda:0 (FP16)' / 'cpu' / 'unloaded'）
    - weight: 融合评分默认权重

    扩展 v2 新模型只需继承 BaseDetector、实现 analyze() 并注册到 DetectorRegistry 即可。
    """

    name: str = "base_detector"
    display_name: str = "基础检测器"
    category: str = "ai_generation"
    version: str = "1.0.0"
    description: str = ""
    device: str = "cpu"
    weight: float = 0.2
    requires_gpu: bool = False

    def __init__(self, weight: Optional[float] = None, enabled: bool = True) -> None:
        if weight is not None:
            self.weight = float(weight)
        self.enabled: bool = enabled
        self.status: EngineStatus = EngineStatus.UNLOADED
        self.status_note: str = "尚未初始化"
        self.model_info: Dict[str, Any] = {}
        self._load_lock = threading.Lock()

    def load(self) -> None:
        """可选：加载模型权重或初始化资源。"""
        self.status = EngineStatus.READY
        self.status_note = "已就绪"

    def unload(self) -> None:
        """可选：释放模型占用的显存/内存。"""
        self.status = EngineStatus.UNLOADED
        self.status_note = "已卸载"

    def ensure_loaded(self) -> None:
        """线程安全地确保引擎已加载。"""
        if self.status in (EngineStatus.READY, EngineStatus.DEGRADED):
            return
        with self._load_lock:
            if self.status in (EngineStatus.READY, EngineStatus.DEGRADED):
                return
            self.status = EngineStatus.LOADING
            self.status_note = "正在加载模型权重..."
            self.load()

    @abstractmethod
    def analyze(
        self,
        image: Image.Image,
        context: Optional[Dict[str, Any]] = None,
    ) -> DetectorResult:
        """
        执行单图检测并返回统一 DetectorResult。
        context 中可包含 raw_bytes、filename、file_path 等原始文件元信息。
        """
        raise NotImplementedError

    def get_info(self) -> Dict[str, Any]:
        """返回用于前端状态看板与 /api/v1/engines 接口的引擎元信息。"""
        effective_status = EngineStatus.DISABLED.value if not self.enabled else self.status.value
        return {
            "name": self.name,
            "display_name": self.display_name,
            "category": self.category,
            "version": self.version,
            "description": self.description,
            "device": self.device,
            "weight": round(self.weight, 4),
            "enabled": self.enabled,
            "status": effective_status,
            "runtime_status": self.status.value,
            "status_note": "已手动关闭" if not self.enabled else self.status_note,
            "requires_gpu": self.requires_gpu,
            "model_info": self.model_info,
        }
