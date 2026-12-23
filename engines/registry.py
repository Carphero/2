"""检测引擎注册中心（DetectorRegistry）— 管理插件注册、开关、权重与后台预热。"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional

from engines.base import BaseDetector, EngineStatus

logger = logging.getLogger(__name__)


class DetectorRegistry:
    """集中管理所有检测引擎插件实例。"""

    def __init__(self) -> None:
        self._detectors: "OrderedDict[str, BaseDetector]" = OrderedDict()
        self._lock = threading.RLock()

    def register(self, detector: BaseDetector) -> None:
        with self._lock:
            self._detectors[detector.name] = detector
            logger.info(
                "Registered detector: %s (%s, weight=%.2f)",
                detector.name,
                detector.category,
                detector.weight,
            )

    def unregister(self, name: str) -> None:
        with self._lock:
            self._detectors.pop(name, None)

    def get(self, name: str) -> Optional[BaseDetector]:
        with self._lock:
            return self._detectors.get(name)

    def list_all(self) -> List[BaseDetector]:
        with self._lock:
            return list(self._detectors.values())

    def list_enabled(self, only_names: Optional[List[str]] = None) -> List[BaseDetector]:
        with self._lock:
            detectors = [d for d in self._detectors.values() if d.enabled]
            if only_names:
                allowed = set(only_names)
                detectors = [d for d in detectors if d.name in allowed]
            return detectors

    def set_enabled(self, name: str, enabled: bool) -> Dict[str, Any]:
        with self._lock:
            det = self._detectors.get(name)
            if det is None:
                raise KeyError(f"Unknown detector: {name}")
            det.enabled = bool(enabled)
            if det.enabled and det.status == EngineStatus.UNLOADED:
                threading.Thread(
                    target=self._safe_load_one,
                    args=(det,),
                    daemon=True,
                    name=f"load-{det.name}",
                ).start()
            return det.get_info()

    def set_weight(self, name: str, weight: float) -> Dict[str, Any]:
        with self._lock:
            det = self._detectors.get(name)
            if det is None:
                raise KeyError(f"Unknown detector: {name}")
            det.weight = max(0.0, min(1.0, float(weight)))
            return det.get_info()

    def reload_detector(self, name: str) -> Dict[str, Any]:
        with self._lock:
            det = self._detectors.get(name)
            if det is None:
                raise KeyError(f"Unknown detector: {name}")
        det.unload()
        self._safe_load_one(det)
        return det.get_info()

    def _safe_load_one(self, detector: BaseDetector) -> None:
        try:
            detector.ensure_loaded()
        except Exception as exc:
            logger.exception("Failed to load detector %s: %s", detector.name, exc)
            detector.status = EngineStatus.ERROR
            detector.status_note = f"加载失败: {exc}"

    def prewarm_all(self, async_background: bool = True) -> None:
        """初始化所有已启用的检测引擎（CPU 轻引擎立即加载，GPU 深度模型可后台顺序预热）。"""
        detectors = self.list_enabled()
        light_detectors = [d for d in detectors if not d.requires_gpu]
        gpu_detectors = [d for d in detectors if d.requires_gpu]

        for det in light_detectors:
            self._safe_load_one(det)

        def _load_gpu_models() -> None:
            for det in gpu_detectors:
                if det.enabled:
                    self._safe_load_one(det)

        if async_background:
            threading.Thread(
                target=_load_gpu_models,
                daemon=True,
                name="gpu-engine-prewarm",
            ).start()
        else:
            _load_gpu_models()

    def get_status_snapshot(self) -> List[Dict[str, Any]]:
        return [d.get_info() for d in self.list_all()]
