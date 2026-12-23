"""
v2 检测引擎插件标准模板（零侵入扩展 BaseDetector）

本文件演示如何在不修改核心调度与融合逻辑的前提下，快速接入以下前沿开源伪造检测算法：
1. NPR (CVPR 2024) — chuangchuangtan/NPR-DeepfakeDetection（相邻像素关系局部伪影，泛化强、速度快）
2. TruFor (CVPR 2023) — grip-unina/TruFor（深度 Noiseprint++ 局部篡改像素级定位热力图）
3. SBI (CVPR 2022) — mapooon/SelfBlendedImages（人脸换脸 Deepfake 专项检测，搭配 RetinaFace/MTCNN 人脸裁剪）

接入步骤（3 步零侵入）：
  Step 1: 复制本文件并实现 load() 与 analyze()；
  Step 2: 在 app.py 的 create_registry() 中调用 registry.register(YourDetector())；
  Step 3: 权重自动参与 RiskFusionEngine 动态重归一化，前端引擎管理面板自动呈现该引擎开关与运行状态。
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import torch
from PIL import Image

from engines.base import (
    BaseDetector,
    DetectorResult,
    EngineStatus,
    EvidenceItem,
    GPU_INFERENCE_LOCK,
    VisualArtifact,
)


class CustomPluginDetectorTemplate(BaseDetector):
    """标准 v2 插件模板示例（可直接作为 NPR / TruFor / SBI 的起点）。"""

    name = "plugin_template_example"
    display_name = "自定义插件模板（示例）"
    category = "ai_generation"  # 可选: ai_generation | tamper_localization | face_deepfake | watermark_provenance
    version = "0.1.0"
    description = "v2 开源算法接入模板（未默认注册）。"
    weight = 0.20
    requires_gpu = True

    def __init__(self, weights_path: str = "", weight: Optional[float] = None, enabled: bool = False) -> None:
        super().__init__(weight=weight, enabled=enabled)
        self.weights_path = weights_path
        self._torch_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.device = "cuda:0 (FP16)" if torch.cuda.is_available() else "cpu"
        self._model: Any = None

    def load(self) -> None:
        """
        ===================================================================
        v2 接入参考实现：
        -------------------------------------------------------------------
        [1] NPR (CVPR'24 - chuangchuangtan/NPR-DeepfakeDetection):
            - 核心思想：对图像下采样再双线性上采样，计算相邻像素差值残差 NPR = x - upsample(downsample(x))，
              输入轻量 ResNet-50 分类器，对扩散模型/GAN 上采样结构极度敏感。
            - 权重加载：加载官方 NPR.pth checkpoint，放入 weights/npr/NPR.pth，使用 GPU FP16 推理。

        [2] TruFor (CVPR'23 - grip-unina/TruFor):
            - 核心思想：RGB + Noiseprint++ 双流 Transformer（CMX/SegFormer 架构），输出：
              (a) 整图篡改完整性分 Integrity Score (0-1) -> 映射为 score (0-100)；
              (b) 像素级篡改定位概率图 Localization Map -> 通过 VisualArtifact(overlay_supported=True)
                  直接无缝对接前端热力图透明度叠加滑块！

        [3] SBI (CVPR'22 - mapooon/SelfBlendedImages):
            - 核心思想：先通过 RetinaFace / InsightFace / MediaPipe 检测人脸框；
              若图中无人脸，返回 score=None（融合引擎自动重归一化权重，不影响非人像图！）；
              若检测到人脸，裁剪对齐后送入 EfficientNet-B4 (SBI 权重) 输出换脸伪造概率。
        ===================================================================
        """
        self.status = EngineStatus.UNLOADED
        self.status_note = "模板插件占位，尚未绑定真实权重"

    def analyze(
        self,
        image: Image.Image,
        context: Optional[Dict[str, Any]] = None,
    ) -> DetectorResult:
        t0 = time.perf_counter()
        self.ensure_loaded()

        # 如尚未加载权重，安全返回 score=None，融合引擎将自动重归一化其余引擎权重
        if self._model is None:
            return DetectorResult(
                engine_name=self.name,
                display_name=self.display_name,
                category=self.category,
                version=self.version,
                device=self.device,
                status=self.status.value,
                status_note=self.status_note,
                score=None,
                confidence=0.0,
                weight=self.weight,
                elapsed_ms=(time.perf_counter() - t0) * 1000,
                summary="插件尚未加载权重，已跳过。",
            )

        with GPU_INFERENCE_LOCK:
            # 在此处执行 GPU FP16 推理，计算 fake_prob (0..1) 以及可选热力图 pil_heatmap
            fake_prob = 0.0
            pil_heatmap: Optional[Image.Image] = None

        artifacts = []
        if pil_heatmap is not None:
            artifacts.append(
                VisualArtifact(
                    key="trufor_heatmap",
                    label="TruFor 深度篡改图",
                    description="TruFor Noiseprint++ 像素级篡改置信度热力图",
                    pil_image=pil_heatmap,
                    overlay_supported=True,
                )
            )

        return DetectorResult(
            engine_name=self.name,
            display_name=self.display_name,
            category=self.category,
            version=self.version,
            device=self.device,
            status=self.status.value,
            status_note=self.status_note,
            score=fake_prob * 100.0,
            confidence=abs(fake_prob - 0.5) * 2.0,
            weight=self.weight,
            elapsed_ms=(time.perf_counter() - t0) * 1000,
            summary=f"插件评估伪造概率 {fake_prob*100:.1f}%",
            evidences=[
                EvidenceItem(
                    title="自定义插件检测结果",
                    detail=f"输出伪造概率 {fake_prob*100:.1f}%",
                    severity="info",
                    engine=self.name,
                )
            ],
            artifacts=artifacts,
        )
