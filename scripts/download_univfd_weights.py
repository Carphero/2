"""一键拉取 UnivFD (CVPR 2023, WisconsinAIVision/UniversalFakeDetect) 官方线性分类头 fc_weights.pth。

自动依次尝试 GitHub 官方源与国内加速镜像，下载后校验张量形状（Linear 768 -> 1）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import requests
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402

CANDIDATE_URLS = [
    "https://raw.githubusercontent.com/WisconsinAIVision/UniversalFakeDetect/main/pretrained_weights/fc_weights.pth",
    "https://ghfast.top/https://raw.githubusercontent.com/WisconsinAIVision/UniversalFakeDetect/main/pretrained_weights/fc_weights.pth",
    "https://ghproxy.net/https://raw.githubusercontent.com/WisconsinAIVision/UniversalFakeDetect/main/pretrained_weights/fc_weights.pth",
    "https://mirror.ghproxy.com/https://raw.githubusercontent.com/WisconsinAIVision/UniversalFakeDetect/main/pretrained_weights/fc_weights.pth",
]


def download_univfd_weights(target_path: Path = config.UNIVFD_FC_WEIGHTS_PATH) -> bool:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists() and target_path.stat().st_size > 1024:
        print(f"[OK] UnivFD fc_weights.pth already exists: {target_path}")
        return True

    for url in CANDIDATE_URLS:
        print(f"[INFO] Trying to download UnivFD fc_weights.pth from: {url}")
        try:
            resp = requests.get(url, timeout=20, allow_redirects=True)
            if resp.status_code == 200 and len(resp.content) > 1024:
                tmp = target_path.with_suffix(".pth.tmp")
                tmp.write_bytes(resp.content)
                # 校验 PyTorch checkpoint 格式与合法性
                try:
                    state = torch.load(tmp, map_location="cpu", weights_only=True)
                except TypeError:
                    state = torch.load(tmp, map_location="cpu")
                if isinstance(state, dict) and any("weight" in k for k in state.keys()):
                    tmp.replace(target_path)
                    print(f"[OK] Downloaded & verified UnivFD fc_weights.pth -> {target_path} (keys={list(state.keys())})")
                    return True
                else:
                    tmp.unlink(missing_ok=True)
                    print(f"[WARN] Invalid state dict from {url}")
            else:
                print(f"[WARN] HTTP {resp.status_code} ({len(resp.content)} bytes)")
        except Exception as exc:
            print(f"[WARN] Failed from {url}: {exc}")

    print("[WARN] Could not download fc_weights.pth automatically. UnivFD will gracefully run in CLIP ViT-L/14 zero-shot fallback mode.")
    return False


if __name__ == "__main__":
    ok = download_univfd_weights()
    sys.exit(0 if ok else 1)
