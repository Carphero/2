"""引擎 E — 局部篡改热力图定位（ELA 误差级别分析 + 高频噪声残差不一致性）。"""

from __future__ import annotations

import io
import time
from typing import Any, Dict, List, Optional, Tuple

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


def _apply_custom_lut(norm_u8: np.ndarray, stops: List[Tuple[int, Tuple[int, int, int]]]) -> Image.Image:
    lut = np.zeros((256, 3), dtype=np.uint8)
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
    return Image.fromarray(lut[norm_u8], mode="RGB")


ELA_COLORMAP_STOPS = [
    (0, (8, 8, 16)),
    (55, (39, 23, 86)),
    (115, (124, 58, 237)),
    (170, (217, 70, 239)),
    (220, (244, 114, 182)),
    (255, (253, 224, 71)),
]

NOISE_COLORMAP_STOPS = [
    (0, (7, 9, 18)),
    (60, (22, 34, 76)),
    (120, (99, 102, 241)),
    (175, (168, 85, 247)),
    (225, (56, 189, 248)),
    (255, (248, 250, 252)),
]


class TamperHeatmapDetector(BaseDetector):
    """
    结合 ELA（Error Level Analysis）与高频噪声残差（Noise Residual）定位局部拼接、
    涂抹修图与局部 AI 局部重绘（Inpainting）区域，并输出可叠加伪彩色热力图。
    """

    name = "tamper_heatmap_detector"
    display_name = "局部篡改热力图 (ELA + 噪声残差)"
    category = "tamper_localization"
    version = "1.0.0"
    description = "通过 JPEG 误差级别分析（ELA）与高频噪声残差方差场，识别局部压缩层级不一致与传感器噪声断层，生成可实时调节透明度叠加的伪彩色篡改热力图。"
    weight = 0.14
    requires_gpu = False

    def __init__(self, weight: Optional[float] = None, enabled: bool = True) -> None:
        super().__init__(weight=weight, enabled=enabled)
        self.device = "cpu (OpenCV/NumPy)"
        self.model_info = {
            "methods": ["ELA (Q=90)", "High-Frequency Noise Residual (Median/SRM)"],
            "heatmap_outputs": ["ela_heatmap", "noise_residual"],
        }

    def load(self) -> None:
        self.status = EngineStatus.READY
        self.status_note = "ELA 与高频噪声残差定位已就绪（CPU）"

    def _compute_ela(self, rgb: Image.Image, quality: int = 90) -> Tuple[Image.Image, Dict[str, float]]:
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        resaved = Image.open(buf).convert("RGB")

        orig_arr = np.asarray(rgb, dtype=np.float32)
        resaved_arr = np.asarray(resaved, dtype=np.float32)
        diff = np.abs(orig_arr - resaved_arr)
        diff_gray = np.mean(diff, axis=2)

        # 计算 16x16 空间分块误差能量，识别是否存在显著局部异常块
        h, w = diff_gray.shape
        gh, gw = max(8, min(20, h // 32)), max(8, min(20, w // 32))
        block_map = cv2.resize(diff_gray, (gw, gh), interpolation=cv2.INTER_AREA)
        b_median = float(np.median(block_map))
        b_mad = float(np.median(np.abs(block_map - b_median))) * 1.4826 + 0.35
        z_map = (block_map - b_median) / b_mad
        max_block_z = float(np.max(z_map))
        outlier_ratio = float(np.mean(z_map > 3.0))
        ela_mean = float(np.mean(diff_gray))
        ela_p99 = float(np.percentile(diff_gray, 99.0))

        # 生成平滑的高对比伪彩色 ELA 热力图
        # 结合像素级残差与局部异常增强，避免纯背景噪声过曝
        p995 = max(float(np.percentile(diff_gray, 99.5)), 8.0)
        pixel_norm = np.clip(diff_gray / p995, 0.0, 1.0)
        smooth_map = cv2.GaussianBlur(pixel_norm, (0, 0), sigmaX=max(1.5, min(h, w) / 260.0))
        enhanced = np.clip(0.65 * pixel_norm + 0.35 * smooth_map, 0.0, 1.0)
        ela_u8 = (np.power(enhanced, 0.78) * 255.0).astype(np.uint8)
        ela_img = _apply_custom_lut(ela_u8, ELA_COLORMAP_STOPS)

        return ela_img, {
            "ela_mean_error": round(ela_mean, 3),
            "ela_p99_error": round(ela_p99, 3),
            "ela_max_block_zscore": round(max_block_z, 3),
            "ela_outlier_block_ratio": round(outlier_ratio, 4),
        }

    def _compute_noise_residual(self, rgb: Image.Image) -> Tuple[Image.Image, Dict[str, float]]:
        arr = np.asarray(rgb, dtype=np.float32)
        h, w = arr.shape[:2]

        # 高频噪声残差提取：原始像素减去 3x3 中值滤波 + 轻度 SRM 3x3 拉普拉斯高频响应
        arr_u8 = arr.astype(np.uint8)
        denoised = cv2.medianBlur(arr_u8, 3).astype(np.float32)
        median_res = np.mean(np.abs(arr - denoised), axis=2)

        # 经典高通残差核（抑制平坦渐变，聚焦传感器噪声层）
        gray = cv2.cvtColor(arr_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
        hp_kernel = np.array(
            [[-1.0, 2.0, -1.0], [2.0, -4.0, 2.0], [-1.0, 2.0, -1.0]], dtype=np.float32
        ) / 4.0
        hp_res = np.abs(cv2.filter2D(gray, cv2.CV_32F, hp_kernel))

        combined_res = 0.55 * median_res + 0.45 * hp_res

        # 计算局部噪声标准差场（识别不同噪声底噪的拼接/局部重绘区域）
        win = max(15, (min(h, w) // 28) | 1)
        local_mean = cv2.boxFilter(combined_res, -1, (win, win))
        local_sq_mean = cv2.boxFilter(combined_res * combined_res, -1, (win, win))
        local_std = np.sqrt(np.maximum(local_sq_mean - local_mean * local_mean, 0.0))

        # 使用相对全局中位噪声水平的偏离度衡量不一致性
        med_noise = float(np.median(local_std)) + 0.25
        mad_noise = float(np.median(np.abs(local_std - med_noise))) * 1.4826 + 0.25
        noise_dev = np.abs(local_std - med_noise) / mad_noise

        gh, gw = max(8, min(20, h // 32)), max(8, min(20, w // 32))
        block_dev = cv2.resize(noise_dev, (gw, gh), interpolation=cv2.INTER_AREA)
        max_noise_z = float(np.max(block_dev))
        inconsistent_ratio = float(np.mean(block_dev > 3.2))
        noise_cv = float(np.std(local_std) / max(float(np.mean(local_std)), 1e-4))

        # 构造可视化高频噪声残差热力图（融合高频细节与局部底噪异常场）
        p99_res = max(float(np.percentile(combined_res, 99.0)), 4.0)
        res_norm = np.clip(combined_res / p99_res, 0.0, 1.0)
        dev_norm = np.clip(noise_dev / max(float(np.percentile(noise_dev, 99.5)), 4.0), 0.0, 1.0)
        dev_smooth = cv2.GaussianBlur(dev_norm, (0, 0), sigmaX=max(2.0, min(h, w) / 160.0))
        vis = np.clip(0.42 * res_norm + 0.58 * dev_smooth, 0.0, 1.0)
        noise_u8 = (np.power(vis, 0.8) * 255.0).astype(np.uint8)
        noise_img = _apply_custom_lut(noise_u8, NOISE_COLORMAP_STOPS)

        return noise_img, {
            "noise_median_std": round(med_noise, 3),
            "noise_cv": round(noise_cv, 3),
            "noise_max_block_zscore": round(max_noise_z, 3),
            "noise_inconsistent_area_ratio": round(inconsistent_ratio, 4),
        }

    def analyze(
        self,
        image: Image.Image,
        context: Optional[Dict[str, Any]] = None,
    ) -> DetectorResult:
        t0 = time.perf_counter()
        self.ensure_loaded()

        rgb = image.convert("RGB")
        # 为保证热力图与原图对齐且响应迅速，如分辨率极大则适度缩放生成可视化产物
        w, h = rgb.size
        max_edge = 1280
        if max(w, h) > max_edge:
            scale = max_edge / float(max(w, h))
            work_rgb = rgb.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        else:
            work_rgb = rgb

        ela_img, ela_stats = self._compute_ela(work_rgb, quality=90)
        noise_img, noise_stats = self._compute_noise_residual(work_rgb)

        # 计算局部篡改异常综合评分（聚焦空间不一致性而非全局清晰度）
        ela_z = ela_stats["ela_max_block_zscore"]
        ela_out = ela_stats["ela_outlier_block_ratio"]
        noise_z = noise_stats["noise_max_block_zscore"]
        noise_out = noise_stats["noise_inconsistent_area_ratio"]

        ela_score = np.clip((ela_z - 2.6) / 6.0, 0.0, 1.0) * 52.0 + np.clip(ela_out / 0.14, 0.0, 1.0) * 18.0
        noise_score = np.clip((noise_z - 2.8) / 6.5, 0.0, 1.0) * 44.0 + np.clip(noise_out / 0.15, 0.0, 1.0) * 16.0

        # 两者均异常时显著抬高局部篡改风险
        combined = 0.52 * ela_score + 0.48 * noise_score
        if ela_z > 4.5 and noise_z > 4.5:
            combined += 14.0
        score = float(np.clip(combined + 6.0, 4.0, 95.0))
        confidence = float(np.clip(0.4 + (max(ela_z, noise_z) / 12.0) * 0.42, 0.4, 0.82))

        evidences: List[EvidenceItem] = []
        if ela_z >= 4.2 or ela_out >= 0.05:
            evidences.append(
                EvidenceItem(
                    title="ELA 误差级别分析检出局部压缩异常热点",
                    detail=f"局部区域最大误差 Z-Score 达 {ela_z:.2f}（异常块占比 {ela_out*100:.1f}%），疑似存在二次粘贴、局部修图或 AI 局部重绘，建议在热力图叠加视图中重点核查高亮区域。",
                    severity="high" if ela_z >= 6.0 else "medium",
                    engine=self.name,
                    score_impact=round(score, 1),
                )
            )
        if noise_z >= 4.2 or noise_out >= 0.06:
            evidences.append(
                EvidenceItem(
                    title="高频噪声残差场存在区域底噪断层",
                    detail=f"局部高频噪声方差最大偏离度 Z-Score={noise_z:.2f}（不一致面积 {noise_out*100:.1f}%），局部纹理底噪与周围环境不匹配。",
                    severity="high" if noise_z >= 6.5 else "medium",
                    engine=self.name,
                )
            )
        if not evidences:
            evidences.append(
                EvidenceItem(
                    title="ELA 与高频噪声分布整体一致",
                    detail=f"全图误差级别与噪声底噪分布较均匀（ELA 最大 Z={ela_z:.2f}，噪声最大 Z={noise_z:.2f}），未见明显局部拼接边界。",
                    severity="info",
                    engine=self.name,
                )
            )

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
            summary=f"局部篡改热力图异常分 {score:.1f}（ELA Z={ela_z:.1f} / 噪声 Z={noise_z:.1f}）",
            details={
                **ela_stats,
                **noise_stats,
            },
            evidences=evidences,
            artifacts=[
                VisualArtifact(
                    key="ela_heatmap",
                    label="ELA 热力图",
                    description="JPEG 误差级别分析（高亮紫粉/金黄区域代表局部重压缩或拼接差异显著）",
                    pil_image=ela_img,
                    overlay_supported=True,
                ),
                VisualArtifact(
                    key="noise_residual",
                    label="噪声残差图",
                    description="高频噪声残差方差场（亮紫/冰蓝高亮区域提示传感器噪声底噪断层）",
                    pil_image=noise_img,
                    overlay_supported=True,
                ),
            ],
        )
