"""风险融合评分引擎 — 动态权重重归一化 + 强证据规则增强 + 中文可解释结论生成。"""

from __future__ import annotations

from typing import Any, Dict, List

import config
from engines.base import DetectorResult, EngineStatus, EvidenceItem


SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2, "positive": 3, "info": 4}


class RiskFusionEngine:
    """
    将各活跃检测引擎的独立结果融合为综合风险分（0-100）、风险等级与可解释证据链。
    特性：
    1. 自动剔除已关闭 / 未加载 / 异常或未输出分数的引擎，并对剩余引擎权重动态重归一化；
    2. 降级模式引擎（如 UnivFD 零样本模式）自动应用保守置信度衰减系数（0.72），提高稳健性；
    3. 确凿来源凭证（DWT-DCT 水印 / C2PA AI 声明 / SD·ComfyUI 元数据）触发透明风险下限增强；
    4. 强局部篡改异常（ELA + 噪声残差）确保即使全局非 AI 生成也会触发人工复核预警。
    """

    def fuse(self, results: List[DetectorResult]) -> Dict[str, Any]:
        scoring_items: List[tuple[DetectorResult, float]] = []

        for r in results:
            if r.score is None or r.weight <= 0:
                continue
            if r.status in (EngineStatus.UNLOADED.value, EngineStatus.ERROR.value, EngineStatus.DISABLED.value):
                continue
            eff_w = float(r.weight)
            if r.status == EngineStatus.DEGRADED.value:
                eff_w *= 0.72
            scoring_items.append((r, eff_w))

        total_w = sum(w for _, w in scoring_items)
        effective_weights: Dict[str, float] = {}

        if total_w > 0:
            weighted_sum = 0.0
            for r, w in scoring_items:
                norm_w = w / total_w
                effective_weights[r.engine_name] = round(norm_w, 4)
                weighted_sum += float(r.score) * norm_w
            base_score = weighted_sum
        else:
            base_score = 0.0

        final_score = base_score
        fusion_notes: List[str] = []
        extra_evidences: List[EvidenceItem] = []

        # 检查强证据规则
        wm_res = next((r for r in results if r.engine_name == "watermark_c2pa_detector"), None)
        tamper_res = next((r for r in results if r.engine_name == "tamper_heatmap_detector"), None)
        hf_res = next((r for r in results if r.engine_name == "hf_aigc_detector"), None)
        univfd_res = next((r for r in results if r.engine_name == "univfd_clip_detector"), None)

        has_watermark = False
        has_c2pa = False
        has_aigc_metadata = False
        watermark_summary = "未检出"

        if wm_res and isinstance(wm_res.details, dict):
            iw = wm_res.details.get("invisible_watermark") or {}
            c2pa = wm_res.details.get("c2pa") or {}
            meta = wm_res.details.get("implicit_metadata") or {}

            has_watermark = bool(iw.get("detected"))
            has_c2pa = bool(c2pa.get("detected"))
            has_aigc_metadata = bool(meta.get("detected_aigc_metadata"))
            watermark_summary = wm_res.summary

            if c2pa.get("is_ai_generated_claim"):
                if final_score < 88.0:
                    final_score = max(final_score, 88.0)
                    fusion_notes.append("C2PA 内容凭证明确声明 AI 生成，综合风险上调至高风险区间。")
            elif has_watermark:
                if final_score < 84.0:
                    final_score = max(final_score, 84.0)
                    fusion_notes.append(
                        f"解码命中开源盲水印（{iw.get('matched_signature') or iw.get('payload')}），触发高风险保底规则。"
                    )
            elif has_aigc_metadata:
                if final_score < 80.0:
                    final_score = max(final_score, 80.0)
                    fusion_notes.append("检测到明确的 AIGC 生成工具隐式元数据，触发高风险增强规则。")
            elif c2pa.get("is_camera_capture_claim") and c2pa.get("valid_signature"):
                final_score = max(0.0, final_score * 0.55)
                fusion_notes.append("C2PA 相机原片数字签名有效，综合风险显著下调。")

        # 双深度模型高一致协同增强 & 极端分歧防误报保护
        if (
            hf_res
            and univfd_res
            and hf_res.score is not None
            and univfd_res.score is not None
        ):
            if hf_res.score >= 80.0 and univfd_res.score >= 70.0:
                final_score = min(99.0, max(final_score, 0.55 * hf_res.score + 0.45 * univfd_res.score))
                fusion_notes.append("双深度 AIGC 检测引擎（HF 分类器 + UnivFD）高度一致判定为高概率合成图。")
            elif (
                abs(hf_res.score - univfd_res.score) >= 65.0
                and not (has_watermark or has_aigc_metadata or (has_c2pa and wm_res and (wm_res.details.get("c2pa") or {}).get("is_ai_generated_claim")))
                and (tamper_res is None or tamper_res.score is None or tamper_res.score < 45.0)
            ):
                # 单一深度模型高分而另一跨生成器模型极低分（且无水印/无篡改）时应用保守分歧阻尼，避免单点域偏移误报
                final_score = final_score * 0.78
                fusion_notes.append(
                    f"双深度模型存在显著分歧（HF={hf_res.score:.1f} vs UnivFD={univfd_res.score:.1f}），且未见水印或局部篡改证据，已启用跨模型共识保守校正。"
                )

        # 局部篡改热力图高异常兜底（真实拍摄照片但存在局部 PS 拼接）
        if tamper_res and tamper_res.score is not None and tamper_res.score >= 66.0:
            if final_score < config.RISK_MEDIUM_THRESHOLD + 8.0:
                final_score = max(final_score, config.RISK_MEDIUM_THRESHOLD + 12.0)
                fusion_notes.append(
                    "局部篡改热力图（ELA / 高频噪声残差）异常显著，已强制提升至需人工复核区间。"
                )

        final_score = round(max(0.0, min(100.0, final_score)), 2)

        if final_score >= config.RISK_HIGH_THRESHOLD:
            risk_level = "high"
            risk_label = "高风险"
            verdict = "图像呈现显著 AI 生成或伪造篡改特征，建议拦截或重点核查来源。"
        elif final_score >= config.RISK_MEDIUM_THRESHOLD:
            risk_level = "medium"
            risk_label = "需人工复核"
            verdict = "图像存在可疑合成/修图痕迹或引擎分歧，建议结合热力图与频谱图人工复核。"
        else:
            risk_level = "low"
            risk_label = "低风险"
            verdict = "未检出明显 AI 生成、隐形水印或局部拼接异常，整体倾向真实影像。"

        if fusion_notes:
            extra_evidences.append(
                EvidenceItem(
                    title="多引擎融合策略说明",
                    detail=" ".join(fusion_notes),
                    severity="info",
                    engine="risk_fusion",
                )
            )

        # 汇总并按严重级别排序所有中文证据
        all_evidences: List[Dict[str, Any]] = []
        for r in results:
            for e in r.evidences:
                all_evidences.append(e.to_dict())
        for e in extra_evidences:
            all_evidences.append(e.to_dict())
        all_evidences.sort(key=lambda item: SEVERITY_ORDER.get(item.get("severity", "info"), 9))

        return {
            "risk_score": final_score,
            "base_weighted_score": round(base_score, 2),
            "risk_level": risk_level,
            "risk_label": risk_label,
            "verdict_summary": verdict,
            "effective_weights": effective_weights,
            "fusion_notes": fusion_notes,
            "has_watermark": has_watermark,
            "has_c2pa": has_c2pa,
            "has_aigc_metadata": has_aigc_metadata,
            "watermark_summary": watermark_summary,
            "evidences": all_evidences,
        }
