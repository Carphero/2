"""HuggingFace 网络连通性自动检测与 hf-mirror 镜像加速配置。"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict

import requests

logger = logging.getLogger(__name__)

HF_OFFICIAL_ENDPOINT = "https://huggingface.co"
HF_MIRROR_ENDPOINT = "https://hf-mirror.com"

_network_status: Dict[str, Any] = {
    "endpoint": os.environ.get("HF_ENDPOINT", HF_OFFICIAL_ENDPOINT),
    "mode": "uninitialized",
    "direct_reachable": None,
    "mirror_used": False,
    "checked_at": None,
}


def _probe_url(url: str, timeout: float = 2.8) -> bool:
    try:
        resp = requests.head(url, timeout=timeout, allow_redirects=True)
        return resp.status_code < 500
    except Exception:
        return False


def configure_hf_endpoint(force_recheck: bool = False) -> Dict[str, Any]:
    """
    自动检测 HuggingFace 官方源连通性：
    1. 若用户已手动配置 HF_ENDPOINT 环境变量，则尊重用户设置；
    2. 否则探测 https://huggingface.co，不可达时自动切换至 https://hf-mirror.com；
    3. 同步更新 huggingface_hub 运行时常量（如已导入）。
    """
    global _network_status
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if _network_status["checked_at"] is not None and not force_recheck:
        return dict(_network_status)

    user_endpoint = os.environ.get("HF_ENDPOINT", "").strip()
    if user_endpoint:
        endpoint = user_endpoint.rstrip("/")
        mirror_used = "hf-mirror" in endpoint or endpoint != HF_OFFICIAL_ENDPOINT
        _network_status = {
            "endpoint": endpoint,
            "mode": "env_configured",
            "direct_reachable": not mirror_used,
            "mirror_used": mirror_used,
            "checked_at": time.time(),
        }
        logger.info("Using user-configured HF_ENDPOINT: %s", endpoint)
    else:
        direct_ok = _probe_url(f"{HF_OFFICIAL_ENDPOINT}/api/models?limit=1", timeout=2.8)
        if direct_ok:
            endpoint = HF_OFFICIAL_ENDPOINT
            os.environ["HF_ENDPOINT"] = endpoint
            _network_status = {
                "endpoint": endpoint,
                "mode": "direct",
                "direct_reachable": True,
                "mirror_used": False,
                "checked_at": time.time(),
            }
            logger.info("HuggingFace direct connection OK: %s", endpoint)
        else:
            endpoint = HF_MIRROR_ENDPOINT
            os.environ["HF_ENDPOINT"] = endpoint
            _network_status = {
                "endpoint": endpoint,
                "mode": "auto_mirror",
                "direct_reachable": False,
                "mirror_used": True,
                "checked_at": time.time(),
            }
            logger.info(
                "HuggingFace direct connection unavailable; switched automatically to mirror: %s",
                endpoint,
            )

    # 同步刷新 huggingface_hub 内部端点配置
    try:
        import huggingface_hub.constants as hf_constants

        hf_constants.ENDPOINT = _network_status["endpoint"]
    except Exception:
        pass

    return dict(_network_status)


def get_hf_network_status() -> Dict[str, Any]:
    if _network_status["checked_at"] is None:
        return configure_hf_endpoint()
    return dict(_network_status)
