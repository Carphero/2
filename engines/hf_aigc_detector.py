"""引擎 A — 开源现代 AIGC 检测模型（HuggingFace Transformers + GPU FP16）。"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

import config
from engines.base import (
    BaseDetector,
    DetectorResult,
    EngineStatus,
    EvidenceItem,
    GPU_INFERENCE_LOCK,
)
from services.hf_network import configure_hf_endpoint

logger = logging.getLogger(__name__)


AI_LABEL_KEYWORDS = (
    "ai",
    "artificial",
    "fake",
    "generated",
    "synthetic",
    "sdxl",
    "diffusion",
    "deepfake",
    "gan",
)
REAL_LABEL_KEYWORDS = ("hum", "human", "real", "authentic", "natural", "photo", "camera")


class HFAIGCDetector(BaseDetector):
    """
    基于 HuggingFace 开源预训练权重的现代 AIGC 图像检测引擎。
    首选 Ateeqq/ai-vs-human-image-detector，支持配置或自动切换至 Organika/sdxl-detector。
    """

    name = "hf_aigc_detector"
    display_name = "开源 AIGC 深度检测模型"
    category = "ai_generation"
    version = "1.0.0"
    description = "基于 HuggingFace 开源预训练分类网络（默认 Ateeqq/ai-vs-human-image-detector，可切换 Organika/sdxl-detector），在 NVIDIA GPU 上自动启用 FP16 半精度推理。"
    weight = 0.38
    requires_gpu = True

    def __init__(
        self,
        model_id: Optional[str] = None,
        fallback_model_id: Optional[str] = None,
        weight: Optional[float] = None,
        enabled: bool = True,
    ) -> None:
        super().__init__(weight=weight, enabled=enabled)
        self.preferred_model_id = model_id or config.HF_AIGC_MODEL_ID
        self.fallback_model_id = fallback_model_id or config.HF_AIGC_FALLBACK_MODEL_ID
        self.active_model_id: Optional[str] = None
        self._processor: Any = None
        self._model: Any = None
        self._torch_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self._use_fp16 = bool(torch.cuda.is_available() and config.USE_FP16)
        self.device = (
            f"cuda:0 ({'FP16' if self._use_fp16 else 'FP32'})"
            if torch.cuda.is_available()
            else "cpu"
        )
        self.model_info = {
            "preferred_model": self.preferred_model_id,
            "fallback_model": self.fallback_model_id,
            "active_model": None,
            "fp16": self._use_fp16,
            "candidates": config.HF_AIGC_CANDIDATE_MODELS,
        }

    def _try_load_model(self, model_id: str) -> Tuple[Any, Any]:
        processor = AutoImageProcessor.from_pretrained(model_id)
        if self._use_fp16:
            try:
                model = AutoModelForImageClassification.from_pretrained(model_id, dtype=torch.float16)
            except TypeError:
                model = AutoModelForImageClassification.from_pretrained(
                    model_id, torch_dtype=torch.float16
                )
        else:
            model = AutoModelForImageClassification.from_pretrained(model_id)
        model.to(self._torch_device)
        model.eval()
        return processor, model

    def load(self) -> None:
        net_info = configure_hf_endpoint()
        candidates: List[str] = [self.preferred_model_id]
        if self.fallback_model_id and self.fallback_model_id not in candidates:
            candidates.append(self.fallback_model_id)

        errors: List[str] = []
        for idx, mid in enumerate(candidates):
            try:
                logger.info("Loading HF AIGC detector model: %s (endpoint=%s)", mid, net_info["endpoint"])
                processor, model = self._try_load_model(mid)
                self._processor = processor
                self._model = model
                self.active_model_id = mid
                self.model_info.update(
                    {
                        "active_model": mid,
                        "endpoint": net_info["endpoint"],
                        "id2label": dict(model.config.id2label),
                    }
                )
                if idx == 0:
                    self.status = EngineStatus.READY
                    self.status_note = f"已加载 {mid}（{self.device}）"
                else:
                    self.status = EngineStatus.DEGRADED
                    self.status_note = f"主模型不可用，已自动切换至备选模型 {mid}（{self.device}）"
                logger.info("HF AIGC detector ready: %s on %s", mid, self.device)
                return
            except Exception as exc:
                logger.warning("Failed to load HF AIGC model %s: %s", mid, exc)
                errors.append(f"{mid}: {exc}")

        self.status = EngineStatus.UNLOADED
        self.device = "unloaded"
        self.status_note = f"模型下载或加载失败（已尝试 {', '.join(candidates)}）"
        self.model_info["load_errors"] = errors

    def unload(self) -> None:
        self._model = None
        self._processor = None
        self.active_model_id = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        super().unload()

    def _resolve_ai_probability(
        self, probs: List[float], id2label: Dict[int, str]
    ) -> Tuple[float, Dict[str, float]]:
        label_probs: Dict[str, float] = {}
        ai_prob = 0.0
        real_prob = 0.0
        matched_ai = False
        matched_real = False

        for idx, prob in enumerate(probs):
            raw_label = str(id2label.get(idx, f"class_{idx}"))
            label_probs[raw_label] = round(float(prob), 4)
            lower = raw_label.lower()
            if any(k in lower for k in AI_LABEL_KEYWORDS):
                ai_prob += float(prob)
                matched_ai = True
            elif any(k in lower for k in REAL_LABEL_KEYWORDS):
                real_prob += float(prob)
                matched_real = True

        if matched_ai:
            final_ai = ai_prob
        elif matched_real:
            final_ai = 1.0 - real_prob
        else:
            # 默认二分类索引 0 或 1 兜底
            final_ai = float(probs[0]) if len(probs) == 2 else float(max(probs))

        return max(0.0, min(1.0, final_ai)), label_probs

    def _extract_isotropic_crops(self, rgb: Image.Image) -> List[Image.Image]:
        """
        提取等比例（1:1 无畸变）方形切片，避免非方形真实照片（4:3 / 16:9 / 21:9）
        被 SiglipImageProcessor 强行压扁拉伸至 224x224 后产生各向异性插值伪影导致严重误报。
        """
        w, h = rgb.size
        s = min(w, h)
        if s <= 0:
            return [rgb]

        cx0 = (w - s) // 2
        cy0 = (h - s) // 2
        center_crop = rgb.crop((cx0, cy0, cx0 + s, cy0 + s))
        crops = [center_crop]

        aspect = max(w, h) / float(s)
        if aspect >= 1.2:
            if w > h:
                crops.append(rgb.crop((0, 0, s, s)))
                crops.append(rgb.crop((w - s, 0, w, s)))
            else:
                crops.append(rgb.crop((0, 0, s, s)))
                crops.append(rgb.crop((0, h - s, s, h)))
        return crops

    def analyze(
        self,
        image: Image.Image,
        context: Optional[Dict[str, Any]] = None,
    ) -> DetectorResult:
        t0 = time.perf_counter()
        self.ensure_loaded()

        if self._model is None or self._processor is None:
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
                summary="开源 AIGC 深度学习模型未就绪，已跳过并由其余引擎重归一化评分。",
                error=self.status_note,
            )

        rgb = image.convert("RGB")
        crops = self._extract_isotropic_crops(rgb)

        with GPU_INFERENCE_LOCK:
            inputs = self._processor(images=crops, return_tensors="pt")
            inputs = {k: v.to(self._torch_device) for k, v in inputs.items()}
            if self._use_fp16 and "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)

            with torch.inference_mode():
                if self._use_fp16:
                    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                        outputs = self._model(**inputs)
                else:
                    outputs = self._model(**inputs)

            logits_batch = outputs.logits.float().cpu()
            probs_batch = torch.softmax(logits_batch, dim=-1).tolist()

        id2label = {int(k): str(v) for k, v in self._model.config.id2label.items()}
        crop_ai_probs: List[float] = []
        center_label_probs: Dict[str, float] = {}
        for idx, row_probs in enumerate(probs_batch):
            p_ai, lbl_map = self._resolve_ai_probability(row_probs, id2label)
            crop_ai_probs.append(p_ai)
            if idx == 0:
                center_label_probs = lbl_map

        # 对多视角无畸变切片取鲁棒中位数与中心视角融合，防止边缘空白/文字水印单点误报
        sorted_probs = sorted(crop_ai_probs)
        median_ai = sorted_probs[len(sorted_probs) // 2]
        center_ai = crop_ai_probs[0]
        ai_prob = 0.55 * median_ai + 0.45 * center_ai if len(crop_ai_probs) > 1 else center_ai
        label_probs = center_label_probs

        score = ai_prob * 100.0
        confidence = abs(ai_prob - 0.5) * 2.0  # 0..1 距离决策边界的置信度

        evidences: List[EvidenceItem] = []
        if score >= 75.0:
            evidences.append(
                EvidenceItem(
                    title="深度 AIGC 检测器检出高概率合成特征",
                    detail=f"开源模型 {self.active_model_id} 判定 AI 生成概率为 {score:.1f}%（置信度 {confidence*100:.0f}%），视觉纹理与生成模型分布高度吻合。",
                    severity="high",
                    engine=self.name,
                    score_impact=round(score, 1),
                )
            )
        elif score >= 45.0:
            evidences.append(
                EvidenceItem(
                    title="深度 AIGC 检测器呈可疑区间",
                    detail=f"开源模型 {self.active_model_id} 输出 AI 生成概率 {score:.1f}%，图像可能经过 AI 局部修图、超分增强或重度后期处理，建议人工复核。",
                    severity="medium",
                    engine=self.name,
                    score_impact=round(score, 1),
                )
            )
        else:
            evidences.append(
                EvidenceItem(
                    title="深度 AIGC 检测器倾向真实拍摄",
                    detail=f"开源模型 {self.active_model_id} 判定 AI 生成概率仅 {score:.1f}%，整体视觉统计更接近自然相机成像。",
                    severity="positive",
                    engine=self.name,
                    score_impact=round(score, 1),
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
            summary=f"{self.active_model_id} 判定 AI 概率 {score:.1f}%",
            details={
                "model_id": self.active_model_id,
                "ai_probability": round(ai_prob, 4),
                "real_probability": round(1.0 - ai_prob, 4),
                "crop_count": len(crop_ai_probs),
                "crop_ai_probabilities": [round(p, 4) for p in crop_ai_probs],
                "isotropic_multicrop": True,
                "label_probabilities": label_probs,
                "fp16_enabled": self._use_fp16,
            },
            evidences=evidences,
        )
