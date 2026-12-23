"""端到端真实验证脚本 — 自动构造 3 类典型测试样本，验证 GPU 推理、水印解码、元数据、热力图、批量队列与历史复核 API。"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import cv2
import httpx
import numpy as np
from fastapi.testclient import TestClient
from imwatermark import WatermarkEncoder
from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import app  # noqa: E402


def make_clean_natural_sample() -> bytes:
    """样本 1：模拟自然低频渐变+细腻自然传感器颗粒的普通照片（无水印、无 AIGC 元数据、无拼接）。"""
    rng = np.random.default_rng(42)
    h, w = 512, 512
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(0, 1, w)[None, :]
    r = (110 + 70 * np.sin(2.5 * x) + 40 * (1 - y))
    g = (125 + 55 * np.cos(2.0 * y) + 30 * x)
    b = (145 + 60 * y - 25 * x)
    img = np.stack([r, g, b], axis=-1)
    # 添加均匀自然的轻微传感器噪点
    img = np.clip(img + rng.normal(0, 2.5, img.shape), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img, mode="RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def make_watermarked_sd_sample() -> bytes:
    """样本 2：嵌入真实 StableDiffusionV1 DWT-DCT 隐形水印 + Stable Diffusion WebUI PNG 参数元数据。"""
    rng = np.random.default_rng(7)
    h, w = 512, 512
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = np.clip(100 + 80 * np.sin(xx / 45.0) + rng.normal(0, 8, (h, w)), 0, 255)
    img[:, :, 1] = np.clip(90 + 75 * np.cos(yy / 40.0) + rng.normal(0, 8, (h, w)), 0, 255)
    img[:, :, 2] = np.clip(130 + 60 * np.sin((xx + yy) / 55.0) + rng.normal(0, 8, (h, w)), 0, 255)

    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    encoder = WatermarkEncoder()
    encoder.set_watermark("bytes", b"StableDiffusionV1")
    bgr_wm = encoder.encode(bgr, "dwtDct")
    rgb_wm = cv2.cvtColor(bgr_wm, cv2.COLOR_BGR2RGB)

    pil_img = Image.fromarray(rgb_wm, mode="RGB")
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text(
        "parameters",
        "cyberpunk portrait, ultra detailed, volumetric violet lighting\n"
        "Negative prompt: blurry, lowres\n"
        "Steps: 28, Sampler: DPM++ 2M Karras, CFG scale: 7, Seed: 20261221, Size: 512x512, Model hash: 31e35c80fc",
    )
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", pnginfo=pnginfo)
    return buf.getvalue()


def make_spliced_tamper_sample() -> bytes:
    """样本 3：模拟局部拼接篡改图像（低质量背景 + 局部高噪声锐利粘贴区域，测试 ELA 与高频噪声残差定位）。"""
    rng = np.random.default_rng(108)
    h, w = 512, 512
    # 生成平滑自然背景并先做一次较低质量 JPEG 压缩（Q=58）
    y = np.linspace(40, 180, h)[:, None]
    x = np.linspace(30, 190, w)[None, :]
    bg = np.stack(
        [
            np.broadcast_to(y, (h, w)),
            np.broadcast_to((x + y) * 0.5, (h, w)),
            np.broadcast_to(220 - x * 0.5, (h, w)),
        ],
        axis=-1,
    )
    bg = np.clip(bg + rng.normal(0, 1.5, bg.shape), 0, 255).astype(np.uint8)
    tmp = io.BytesIO()
    Image.fromarray(bg, mode="RGB").save(tmp, format="JPEG", quality=58)
    tmp.seek(0)
    spliced = np.asarray(Image.open(tmp).convert("RGB"), dtype=np.uint8).copy()

    # 在中心区域拼接一块高对比、强高频噪声纹理块（模拟异源局部拼接）
    patch_h, patch_w = 140, 160
    y0, x0 = 180, 175
    patch = np.zeros((patch_h, patch_w, 3), dtype=np.float32)
    patch[:, :, 0] = 215
    patch[:, :, 1] = 110
    patch[:, :, 2] = 195
    # 添加显著棋盘+高频颗粒噪声，造成明显 ELA 与噪声底噪断层
    grid = ((np.arange(patch_h)[:, None] + np.arange(patch_w)[None, :]) % 2) * 28.0
    patch += grid[:, :, None] + rng.normal(0, 22.0, patch.shape)
    spliced[y0 : y0 + patch_h, x0 : x0 + patch_w] = np.clip(patch, 0, 255).astype(np.uint8)

    out = io.BytesIO()
    Image.fromarray(spliced, mode="RGB").save(out, format="JPEG", quality=96)
    return out.getvalue()


def _run_suite(client, sample_clean: bytes, sample_wm_sd: bytes, sample_tamper: bytes) -> None:
    # 1. 检查系统健康与 GPU 信息
    health = client.get("/api/v1/health").json()
    print("[1/6] Health & GPU:", json.dumps(health["gpu"], ensure_ascii=False))
    print("      HF Network  :", json.dumps(health["hf_network"], ensure_ascii=False))

    # 2. 单图深度检测（自动等待 GPU 预热完成）
    print("[2/6] Running Single Detection #1: sample_sd_watermark.png (含 DWT-DCT 水印 + SD PNG 元数据)...")
    r1 = client.post(
        "/api/v1/detect",
        files={"file": ("sample_sd_watermark.png", sample_wm_sd, "image/png")},
    )
    assert r1.status_code == 200, f"Single detect #1 failed: {r1.text}"
    rep1 = r1.json()
    print(
        f"      -> risk_score={rep1['risk_score']} ({rep1['risk_label']}), "
        f"has_watermark={rep1['has_watermark']}, has_aigc_metadata={rep1['has_aigc_metadata']}, "
        f"elapsed={rep1['elapsed_ms']}ms"
    )
    for eng in rep1["engines"]:
        print(f"         * {eng['engine_name']:24s} score={str(eng['score']):6s} device={eng['device']:16s} status={eng['status']}")
    assert rep1["has_watermark"] is True, "Expected StableDiffusionV1 DWT-DCT watermark to be decoded!"
    assert rep1["has_aigc_metadata"] is True, "Expected SD WebUI PNG parameters metadata to be detected!"
    assert rep1["risk_level"] == "high", f"Expected high risk for SD watermarked sample, got {rep1['risk_level']}"
    assert "ela_heatmap" in rep1["visuals"] and "noise_residual" in rep1["visuals"] and "fft_spectrum" in rep1["visuals"]

    print("[3/6] Checking all registered engines status after GPU warm-up...")
    engines_resp = client.get("/api/v1/engines").json()["engines"]
    for eng in engines_resp:
        print(f"      - {eng['name']:24s} | status={eng['status']:8s} | device={eng['device']:18s} | {eng['status_note']}")

    print("[4/6] Running Batch Detection (3 diverse samples via async queue)...")
    batch_res = client.post(
        "/api/v1/batch",
        files=[
            ("files", ("batch_clean.jpg", sample_clean, "image/jpeg")),
            ("files", ("batch_sd_wm.png", sample_wm_sd, "image/png")),
            ("files", ("batch_tamper.jpg", sample_tamper, "image/jpeg")),
        ],
    )
    assert batch_res.status_code == 200, f"Batch submit failed: {batch_res.text}"
    batch_id = batch_res.json()["id"]

    poll = {}
    for _ in range(180):
        poll = client.get(f"/api/v1/batch/{batch_id}").json()
        if poll["status"] in ("completed", "failed"):
            break
        time.sleep(0.5)

    assert poll.get("status") == "completed", f"Batch did not complete: {poll}"
    assert poll["completed_count"] == 3 and poll["failed_count"] == 0
    print(
        f"      -> Batch {batch_id} DONE: total={poll['total_count']}, high={poll['high_risk_count']}, "
        f"medium={poll['medium_risk_count']}, low={poll['low_risk_count']}, watermark={poll['watermark_count']}"
    )
    for it in poll["items"]:
        print(f"         * {it['filename']:20s} -> score={it['risk_score']} ({it['risk_label']}), wm={it['has_watermark']}, {it['elapsed_ms']}ms")

    tamper_record_id = next(it["record_id"] for it in poll["items"] if it["filename"] == "batch_tamper.jpg")
    tamper_detail = client.get(f"/api/v1/history/{tamper_record_id}").json()
    tamper_eng = next(e for e in tamper_detail["engines"] if e["engine_name"] == "tamper_heatmap_detector")
    print(
        f"      -> Tamper engine on spliced sample: score={tamper_eng['score']}, "
        f"ela_z={tamper_eng['details']['ela_max_block_zscore']}, noise_z={tamper_eng['details']['noise_max_block_zscore']}"
    )
    assert tamper_eng["score"] >= 40.0, f"Expected elevated tamper heatmap score on spliced image, got {tamper_eng['score']}"

    csv_resp = client.get(f"/api/v1/batch/{batch_id}/export?format=csv")
    assert csv_resp.status_code == 200 and "batch_sd_wm.png" in csv_resp.text
    json_resp = client.get(f"/api/v1/batch/{batch_id}/export?format=json")
    assert json_resp.status_code == 200 and json_resp.json()["id"] == batch_id

    print("[5/6] Testing Engine Toggle & Dynamic Weight Renormalization...")
    toggle_off = client.patch("/api/v1/engines/fft_frequency_detector", json={"enabled": False})
    assert toggle_off.status_code == 200 and toggle_off.json()["engine"]["enabled"] is False
    r_no_fft = client.post(
        "/api/v1/detect",
        files={"file": ("check_renorm.jpg", sample_clean, "image/jpeg")},
    )
    assert r_no_fft.status_code == 200
    eff_weights = r_no_fft.json()["effective_weights"]
    assert "fft_frequency_detector" not in eff_weights
    w_sum = sum(eff_weights.values())
    print(f"      -> Renormalized weights without FFT: {eff_weights} (sum={w_sum:.4f})")
    assert abs(w_sum - 1.0) < 0.01, f"Weights did not sum to 1.0: {w_sum}"
    client.patch("/api/v1/engines/fft_frequency_detector", json={"enabled": True})

    print("[6/6] Testing History Filtering, Human Review Update, and Record Deletion...")
    hist_wm = client.get("/api/v1/history?has_watermark=true").json()
    assert hist_wm["total"] >= 2, f"Expected >=2 watermark records in history, got {hist_wm['total']}"

    rev_res = client.patch(
        f"/api/v1/history/{rep1['id']}/review",
        json={"review_status": "confirmed_fake", "review_note": "E2E 自动验证确认伪造"},
    )
    assert rev_res.status_code == 200 and rev_res.json()["review_status"] == "confirmed_fake"

    del_id = r_no_fft.json()["id"]
    del_res = client.delete(f"/api/v1/history/{del_id}")
    assert del_res.status_code == 200 and del_res.json()["deleted"] is True

    idx_res = client.get("/")
    docs_res = client.get("/docs")
    assert idx_res.status_code == 200 and "VeriSight" in idx_res.text
    assert docs_res.status_code == 200


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="", help="可选：指向已运行的本地服务，如 http://127.0.0.1:8000")
    args = parser.parse_args()

    print("=== VeriSight AI v1 端到端真实验证开始 ===")
    sample_clean = make_clean_natural_sample()
    sample_wm_sd = make_watermarked_sd_sample()
    sample_tamper = make_spliced_tamper_sample()

    sample_dir = ROOT / "data" / "verify_samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    (sample_dir / "sample_clean_photo.jpg").write_bytes(sample_clean)
    (sample_dir / "sample_sd_watermark.png").write_bytes(sample_wm_sd)
    (sample_dir / "sample_spliced_tamper.jpg").write_bytes(sample_tamper)

    if args.base_url:
        with httpx.Client(base_url=args.base_url.rstrip("/"), timeout=600.0, trust_env=False) as client:
            _run_suite(client, sample_clean, sample_wm_sd, sample_tamper)
    else:
        with TestClient(app) as client:
            _run_suite(client, sample_clean, sample_wm_sd, sample_tamper)

    print("=== 全部 E2E 真实验证通过！===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
