"""引擎 C — 2D FFT 频域取证分析（径向频谱能量、高频衰减斜率、周期伪影检测与可视化频谱图）。"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

from engines.base import (
    BaseDetector,
    DetectorResult,
    EngineStatus,
    EvidenceItem,
    VisualArtifact,
)


def _apply_violet_spectrum_colormap(norm_u8: np.ndarray) -> Image.Image:
    """将归一化 0-255 频谱能量映射为黑-深靛-电光紫-亮白的高级暗黑可视化色带。"""
    lut = np.zeros((256, 3), dtype=np.uint8)
    stops = [
        (0, (6, 6, 12)),
        (55, (24, 16, 54)),
        (115, (86, 36, 168)),
        (175, (168, 85, 247)),
        (225, (216, 180, 254)),
        (255, (250, 250, 255)),
    ]
    for i in range(len(stops) - 1):
        p0, c0 = stops[i]
        p1, c1 = stops[i + 1]
        span = max(1, p1 - p0)
        for v in range(p0, p1 + 1):
            t = (v - p0) / span
            lut[v] = (
                int(c0[0] + (c1[0] - c0[0]) * t),
                int(c0[1] + (c1[1] - c0[1]) * t),
                int(c0[2] + (c1[2] - c0[2]) * t),
            )
    colored = lut[norm_u8]
    # 叠加极克制的频段参考同心圆环，方便人工观察中高频异常峰值
    h, w = norm_u8.shape
    cx, cy = w // 2, h // 2
    overlay = colored.copy()
    for frac in (0.25, 0.50, 0.75):
        radius = int(min(cx, cy) * frac)
        cv2.circle(overlay, (cx, cy), radius, (148, 130, 196), 1, cv2.LINE_AA)
    blended = cv2.addWeighted(overlay, 0.28, colored, 0.72, 0)
    return Image.fromarray(blended, mode="RGB")


class FFTFrequencyDetector(BaseDetector):
    """2D FFT 径向频谱能量与周期性上采样伪影取证引擎。"""

    name = "fft_frequency_detector"
    display_name = "2D FFT 频域取证"
    category = "frequency_forensics"
    version = "1.0.0"
    description = "提取 2D 快速傅里叶变换对数频谱、径向功率谱密度（PSD）高频衰减斜率与周期性上采样尖峰特征，并生成可视化频谱图辅助人工复核。"
    weight = 0.12
    requires_gpu = False

    def __init__(self, weight: Optional[float] = None, enabled: bool = True) -> None:
        super().__init__(weight=weight, enabled=enabled)
        self.device = "cpu (NumPy/OpenCV)"
        self.model_info = {
            "algorithm": "2D FFT Azimuthal PSD + Spectral Peak Anomaly",
            "fft_size": 512,
        }

    def load(self) -> None:
        self.status = EngineStatus.READY
        self.status_note = "纯信号处理引擎，已就绪（CPU）"

    def analyze(
        self,
        image: Image.Image,
        context: Optional[Dict[str, Any]] = None,
    ) -> DetectorResult:
        t0 = time.perf_counter()
        self.ensure_loaded()

        gray = np.asarray(image.convert("L"), dtype=np.float32)
        # 先做等比例中心方形裁剪，避免非方形图像拉伸导致水平/垂直频率轴畸变
        gh, gw = gray.shape
        side = min(gh, gw)
        y0 = (gh - side) // 2
        x0 = (gw - side) // 2
        square_gray = gray[y0 : y0 + side, x0 : x0 + side]
        size = 512
        resized = cv2.resize(square_gray, (size, size), interpolation=cv2.INTER_AREA)

        # 使用 2D Hann 窗抑制图像边缘截断引起的十字亮线泄漏
        hann_1d = np.hanning(size).astype(np.float32)
        window = np.outer(hann_1d, hann_1d)
        centered = (resized - float(np.mean(resized))) * window

        f_transform = np.fft.fft2(centered)
        f_shift = np.fft.fftshift(f_transform)
        magnitude = np.abs(f_shift)
        log_mag = np.log1p(magnitude)

        # 径向频谱分布（Azimuthal Average PSD）
        cy, cx = size // 2, size // 2
        y_grid, x_grid = np.ogrid[:size, :size]
        radius_map = np.sqrt((x_grid - cx) ** 2 + (y_grid - cy) ** 2)
        max_r = size // 2
        r_int = np.clip(radius_map.astype(np.int32), 0, max_r - 1)

        radial_sum = np.bincount(r_int.ravel(), weights=log_mag.ravel(), minlength=max_r)
        radial_count = np.bincount(r_int.ravel(), minlength=max_r).clip(min=1)
        radial_profile = radial_sum / radial_count

        # 1. 高频能量占比与高频衰减斜率
        low_band = float(np.mean(radial_profile[4:32]))
        mid_band = float(np.mean(radial_profile[32:128]))
        high_band = float(np.mean(radial_profile[128:max_r]))
        hf_ratio = high_band / max(low_band, 1e-5)

        # 拟合 log-frequency 衰减斜率（自然图像通常平滑衰减，斜率约 -1.2 ~ -2.6）
        freqs = np.arange(10, max_r - 4, dtype=np.float32)
        log_freqs = np.log(freqs)
        vals = radial_profile[10 : max_r - 4]
        slope, intercept = np.polyfit(log_freqs, vals, 1)
        fitted = slope * log_freqs + intercept
        radial_residual_std = float(np.std(vals - fitted))

        # 2. 中高频周期性尖峰检测（识别 GAN/Diffusion 转置卷积或棋盘网格伪影）
        # OpenCV medianBlur 对 float32 仅支持 ksize<=5，使用 5x5 中值滤波后平滑即可
        smooth_mag = cv2.medianBlur(log_mag.astype(np.float32), 5)
        peak_excess = log_mag - smooth_mag
        # 避开中心低频和正交坐标轴（±3px 边缘十字）
        ring_mask = (radius_map >= 36) & (radius_map <= max_r - 8)
        axis_mask = (np.abs(x_grid - cx) > 4) & (np.abs(y_grid - cy) > 4)
        valid_mask = ring_mask & axis_mask

        valid_excess = peak_excess[valid_mask]
        peak_999 = float(np.percentile(valid_excess, 99.9))
        peak_mean = float(np.mean(np.maximum(valid_excess, 0.0)))
        strong_peak_ratio = float(np.mean(valid_excess > 1.45))

        # 3. 综合频域风险评分（0-100，定位为辅助信号，避免单一特征极端误判）
        # - 周期尖峰异常：peak_999 > 1.85 提示周期网格伪影
        peak_component = np.clip((peak_999 - 1.35) / 1.4, 0.0, 1.0) * 48.0
        # - 径向曲线平滑度异常（偏离自然 1/f 幂律）
        residual_component = np.clip((radial_residual_std - 0.18) / 0.45, 0.0, 1.0) * 26.0
        # - 高频过度平滑或过度抬升
        hf_dev = 0.0
        if hf_ratio < 0.24:
            hf_dev = (0.24 - hf_ratio) / 0.18
        elif hf_ratio > 0.62:
            hf_dev = (hf_ratio - 0.62) / 0.25
        hf_component = np.clip(hf_dev, 0.0, 1.0) * 26.0

        score = float(np.clip(peak_component + residual_component + hf_component + 8.0, 4.0, 94.0))
        confidence = float(np.clip(0.35 + (abs(score - 45.0) / 80.0) * 0.45, 0.35, 0.78))

        # 生成暗黑紫调 2D FFT 可视化频谱图
        p2, p998 = np.percentile(log_mag, [2.0, 99.8])
        norm_spec = np.clip((log_mag - p2) / max(p998 - p2, 1e-5), 0.0, 1.0)
        spec_u8 = (np.power(norm_spec, 0.85) * 255.0).astype(np.uint8)
        fft_img = _apply_violet_spectrum_colormap(spec_u8)

        evidences: List[EvidenceItem] = []
        if peak_999 >= 2.0:
            evidences.append(
                EvidenceItem(
                    title="2D FFT 频谱检出中高频周期性尖峰",
                    detail=f"非轴向中高频区域出现局部尖峰能量（99.9% 分位超额 {peak_999:.2f}），常见于生成器上采样、JPEG 多次重压缩或周期性合成网格。",
                    severity="medium" if score < 70 else "high",
                    engine=self.name,
                    score_impact=round(score, 1),
                )
            )
        if hf_ratio < 0.25:
            evidences.append(
                EvidenceItem(
                    title="高频频谱能量衰减偏快",
                    detail=f"高频/低频对数能量比为 {hf_ratio:.3f}（径向斜率 {slope:.2f}），高频细节偏平滑，常见于扩散去噪图或强平滑磨皮。",
                    severity="medium",
                    engine=self.name,
                )
            )
        if not evidences:
            evidences.append(
                EvidenceItem(
                    title="2D FFT 径向频谱分布整体平稳",
                    detail=f"高频/低频对数能量比 {hf_ratio:.3f}，径向衰减斜率 {slope:.2f}，未观察到显著的周期性上采样亮斑。",
                    severity="info",
                    engine=self.name,
                )
            )

        # 下采样 32 个径向剖面点供前端绘制轻量曲线或详情展示
        sampled_indices = np.linspace(1, max_r - 1, 32).astype(int)
        radial_curve = [round(float(radial_profile[i]), 3) for i in sampled_indices]

        elapsed_ms = (time.perf_counter() - t0) * 1000
        return DetectorResult(
            engine_name=self.name,
            display_name=self.display_name,
            category=self.category,
            version=self.version,
            device=self.device,
            status=self.status.value,
            status_note=self.status_note,
            score=score,
            confidence=confidence,
            weight=self.weight,
            elapsed_ms=elapsed_ms,
            summary=f"频域异常分 {score:.1f}（高频比 {hf_ratio:.2f}，周期尖峰 {peak_999:.2f}）",
            details={
                "hf_energy_ratio": round(hf_ratio, 4),
                "low_band_energy": round(low_band, 3),
                "mid_band_energy": round(mid_band, 3),
                "high_band_energy": round(high_band, 3),
                "radial_rolloff_slope": round(float(slope), 4),
                "radial_residual_std": round(radial_residual_std, 4),
                "spectral_peak_p999": round(peak_999, 4),
                "spectral_peak_mean": round(peak_mean, 4),
                "strong_peak_ratio": round(strong_peak_ratio, 5),
                "radial_psd_curve": radial_curve,
            },
            evidences=evidences,
            artifacts=[
                VisualArtifact(
                    key="fft_spectrum",
                    label="FFT 频谱图",
                    description="2D 傅里叶对数幅值频谱图（中心为低频，外圈为高频；异常亮斑/网格点提示周期伪影）",
                    pil_image=fft_img,
                    overlay_supported=False,
                )
            ],
        )
