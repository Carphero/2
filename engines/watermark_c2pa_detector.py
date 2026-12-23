"""引擎 D — 隐藏水印解码（invisible-watermark）、C2PA 内容凭证、隐式 AIGC 元数据与 LSB 卡方隐写检测。"""

from __future__ import annotations

import io
import json
import logging
import re
import struct
import time
import zlib
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import ExifTags, Image
from scipy.stats import chi2

from engines.base import BaseDetector, DetectorResult, EngineStatus, EvidenceItem

logger = logging.getLogger(__name__)

# 检测覆盖范围与技术边界声明（在报告与前端中透明展示）
WATERMARK_COVERAGE_NOTICE = {
    "supported": [
        "Stable Diffusion 开源盲水印（ShieldMnt invisible-watermark: DWT-DCT / DWT-DCT-SVD）",
        "C2PA / Content Credentials 内容凭证（c2pa-python 标准校验 + JUMBF/caBX 底层块解析兜底）",
        "PNG tEXt / iTXt / zTXt 隐式生成参数（SD WebUI / ComfyUI Workflow / NovelAI / InvokeAI）",
        "EXIF / XMP / IPTC 隐式来源标识（Midjourney / Adobe Firefly / Photoshop / 国标 GB AIGC 标识字段）",
        "LSB 最低有效位统计隐写检测（Westfeld-Pfitzmann 卡方检验 Chi-Square Attack）",
    ],
    "limitations": [
        "闭源专有隐形水印（如 Google SynthID、部分厂商私有频域水印密钥）无法在本地离线解码，系统已预留插件扩展槽位。",
        "经过强压缩、裁剪、截图翻拍或二次重编码的图像，其 DWT-DCT 水印与 EXIF/C2PA 元数据可能已被破坏或剥离。",
        "LSB 卡方检验面向传统顺序 LSB 隐写，对自适应内容隐写或 JPEG 有损压缩图仅作统计学辅助参考。",
    ],
}

# 已知常见开源隐形水印标识（支持容错比对）
KNOWN_WATERMARK_SIGNATURES = [
    ("StableDiffusionV1", 136),  # Stable Diffusion 1.x / 2.x 官方 17-byte (136-bit) 水印
    ("SDXL_WATERMARK!", 120),
    ("VeriSightAIGC!", 112),
    ("AIGC_WM_V1", 80),
    ("SDV1", 32),
    ("SDV2", 32),
    ("AIGC", 32),
]

AI_METADATA_KEYWORDS = (
    "stable diffusion",
    "comfyui",
    "novelai",
    "invokeai",
    "midjourney",
    "dall-e",
    "dall·e",
    "openai",
    "adobe firefly",
    "generative fill",
    "trainedalgorithmicmedia",
    "compositewithtrainedalgorithmicmedia",
    "algorithmicmedia",
    "flux",
    "sdxl",
    "automatic1111",
    "forge",
    "kling",
    "jimeng",
    "kolors",
)


def _bit_similarity(a: bytes, b: bytes) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    total_bits = n * 8
    same_bits = 0
    for ba, bb in zip(a[:n], b[:n]):
        diff = ba ^ bb
        same_bits += 8 - bin(diff).count("1")
    return same_bits / total_bits


def _is_plausible_ascii_watermark(raw: bytes) -> Optional[str]:
    """严格过滤随机噪声，仅放行高置信度的可见 ASCII 水印串。"""
    if len(raw) < 6:
        return None
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        return None
    # 至少 85% 字符为字母数字或常见分隔符，且包含至少 4 个字母，避免随机符号误报
    alnum_count = sum(ch.isalnum() for ch in text)
    alpha_count = sum(ch.isalpha() for ch in text)
    printable_ok = all(32 <= ord(ch) <= 126 for ch in text)
    if not printable_ok:
        return None
    if alnum_count / len(text) >= 0.85 and alpha_count >= 4:
        # 检查熵/字符重复模式，排除全相同字节或随机无结构碰撞（要求有连续单词特征）
        if re.search(r"[A-Za-z]{4,}", text):
            return text.strip()
    return None


def _parse_png_text_chunks(raw_bytes: bytes) -> Dict[str, str]:
    """直接解析 PNG 原始字节流中的 tEXt / zTXt / iTXt 块（防止 PIL 遗漏压缩文本块）。"""
    chunks: Dict[str, str] = {}
    if not raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return chunks

    pos = 8
    total = len(raw_bytes)
    while pos + 12 <= total:
        length = struct.unpack(">I", raw_bytes[pos : pos + 4])[0]
        ctype = raw_bytes[pos + 4 : pos + 8]
        data_start = pos + 8
        data_end = data_start + length
        if data_end > total:
            break
        data = raw_bytes[data_start:data_end]
        pos = data_end + 4  # skip CRC

        try:
            if ctype == b"tEXt" and b"\x00" in data:
                k, v = data.split(b"\x00", 1)
                chunks[k.decode("latin-1", errors="ignore")] = v.decode("utf-8", errors="replace")
            elif ctype == b"zTXt" and b"\x00" in data:
                k, rest = data.split(b"\x00", 1)
                if len(rest) >= 2 and rest[0] == 0:
                    val = zlib.decompress(rest[1:]).decode("utf-8", errors="replace")
                    chunks[k.decode("latin-1", errors="ignore")] = val
            elif ctype == b"iTXt" and b"\x00" in data:
                k, rest = data.split(b"\x00", 1)
                if len(rest) >= 2:
                    comp_flag = rest[0]
                    after = rest[2:]
                    # language_tag \0 translated_keyword \0 text
                    parts = after.split(b"\x00", 2)
                    if len(parts) == 3:
                        raw_text = parts[2]
                        if comp_flag == 1:
                            raw_text = zlib.decompress(raw_text)
                        chunks[k.decode("latin-1", errors="ignore")] = raw_text.decode(
                            "utf-8", errors="replace"
                        )
        except Exception:
            continue
    return chunks


def _extract_xmp_text(raw_bytes: bytes) -> str:
    """从原始字节中提取 XMP XML 片段（适用于 JPEG/PNG/WebP/TIFF）。"""
    start = raw_bytes.find(b"<x:xmpmeta")
    if start == -1:
        start = raw_bytes.find(b"<rdf:RDF")
    if start == -1:
        return ""
    end = raw_bytes.find(b"</x:xmpmeta>", start)
    if end != -1:
        end += len(b"</x:xmpmeta>")
    else:
        end = raw_bytes.find(b"</rdf:RDF>", start)
        if end != -1:
            end += len(b"</rdf:RDF>")
        else:
            end = min(len(raw_bytes), start + 65536)
    return raw_bytes[start:end].decode("utf-8", errors="ignore")


class WatermarkC2PADetector(BaseDetector):
    """
    隐藏水印解码 + C2PA 内容凭证校验 + 隐式 AIGC 元数据 + LSB 卡方隐写检测。
    """

    name = "watermark_c2pa_detector"
    display_name = "隐藏水印与数字来源凭证"
    category = "watermark_provenance"
    version = "1.0.0"
    description = "集成 ShieldMnt invisible-watermark（DWT-DCT / DWT-DCT-SVD）、c2pa-python（含 JUMBF 兜底）、PNG/EXIF/XMP/国标 AIGC 隐式元数据解析与 LSB 卡方隐写检验。"
    weight = 0.08
    requires_gpu = False

    def __init__(self, weight: Optional[float] = None, enabled: bool = True) -> None:
        super().__init__(weight=weight, enabled=enabled)
        self.device = "cpu"
        self._has_imwatermark = False
        self._has_c2pa = False
        self.model_info = {
            "imwatermark_available": False,
            "c2pa_python_available": False,
            "coverage": WATERMARK_COVERAGE_NOTICE,
        }

    def load(self) -> None:
        try:
            import imwatermark  # noqa: F401

            self._has_imwatermark = True
        except Exception as exc:
            logger.warning("invisible-watermark unavailable: %s", exc)
            self._has_imwatermark = False

        try:
            import c2pa  # noqa: F401

            self._has_c2pa = True
        except Exception as exc:
            logger.warning("c2pa-python unavailable, using JUMBF fallback: %s", exc)
            self._has_c2pa = False

        self.model_info.update(
            {
                "imwatermark_available": self._has_imwatermark,
                "c2pa_python_available": self._has_c2pa,
            }
        )

        if self._has_imwatermark and self._has_c2pa:
            self.status = EngineStatus.READY
            self.status_note = "invisible-watermark + c2pa-python + 元数据 + LSB 全部就绪"
        else:
            missing = []
            if not self._has_imwatermark:
                missing.append("invisible-watermark")
            if not self._has_c2pa:
                missing.append("c2pa-python(已启用JUMBF兜底)")
            self.status = EngineStatus.DEGRADED
            self.status_note = f"部分能力降级运行（缺失: {', '.join(missing)}）"

    # ------------------------------------------------------------------
    # 1. ShieldMnt invisible-watermark (DWT-DCT & DWT-DCT-SVD)
    # ------------------------------------------------------------------
    def _detect_invisible_watermark(self, image: Image.Image) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "available": self._has_imwatermark,
            "detected": False,
            "algorithm": None,
            "payload": None,
            "matched_signature": None,
            "bit_similarity": 0.0,
            "checked_methods": ["dwtDct", "dwtDctSvd"],
        }
        if not self._has_imwatermark:
            result["note"] = "未安装 invisible-watermark 库"
            return result

        from imwatermark import WatermarkDecoder

        rgb = image.convert("RGB")
        # imwatermark 依赖 OpenCV BGR 图像；过小图像（<64px）跳过防止 DCT 越界
        w, h = rgb.size
        if min(w, h) < 64:
            result["note"] = "图像尺寸过小（<64px），跳过频域盲水印解码"
            return result

        bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)

        # 按特征长度去重测试（优先 136-bit StableDiffusionV1，兼顾 80/112/120/64/32 bit）
        lengths_to_check = [136, 112, 80, 64, 32]
        best_candidate: Optional[Dict[str, Any]] = None

        for method in ("dwtDct", "dwtDctSvd"):
            for bit_len in lengths_to_check:
                try:
                    decoder = WatermarkDecoder("bytes", bit_len)
                    decoded_bytes = decoder.decode(bgr, method)
                    if not isinstance(decoded_bytes, (bytes, bytearray)):
                        continue
                    decoded_bytes = bytes(decoded_bytes)
                except Exception:
                    continue

                # 先与已知开源 AIGC 水印签名进行精确/容错比对（允许少量压缩误码）
                for sig_text, sig_bits in KNOWN_WATERMARK_SIGNATURES:
                    if sig_bits != bit_len:
                        continue
                    sig_bytes = sig_text.encode("utf-8")
                    sim = _bit_similarity(decoded_bytes, sig_bytes)
                    # 长签名 (>=80 bit) 容忍 >=80% 比特匹配（136-bit 随机碰撞概率 < 1e-12）；短签名 (32 bit) 需 100% 精确匹配
                    threshold = 0.80 if bit_len >= 80 else 1.0
                    if sim >= threshold:
                        if best_candidate is None or sim > best_candidate["bit_similarity"]:
                            best_candidate = {
                                "detected": True,
                                "algorithm": method,
                                "payload": decoded_bytes.decode("utf-8", errors="replace"),
                                "matched_signature": sig_text,
                                "bit_length": bit_len,
                                "bit_similarity": round(sim, 4),
                            }

                # 若未命中已知签名，仅对 >=64 bit 长度做严格可见 ASCII 校验（减少随机碰撞误报）
                if best_candidate is None and bit_len >= 64:
                    ascii_text = _is_plausible_ascii_watermark(decoded_bytes)
                    if ascii_text:
                        best_candidate = {
                            "detected": True,
                            "algorithm": method,
                            "payload": ascii_text,
                            "matched_signature": "custom_ascii_watermark",
                            "bit_length": bit_len,
                            "bit_similarity": 1.0,
                        }

            if best_candidate is not None and best_candidate["bit_similarity"] >= 0.94:
                break

        if best_candidate:
            result.update(best_candidate)
        return result

    # ------------------------------------------------------------------
    # 2. C2PA Content Credentials (c2pa-python + JUMBF fallback)
    # ------------------------------------------------------------------
    def _detect_c2pa(self, raw_bytes: Optional[bytes], filename: str) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "detected": False,
            "parser": "c2pa-python" if self._has_c2pa else "jumbf_fallback",
            "valid_signature": None,
            "claim_generator": None,
            "is_ai_generated_claim": False,
            "is_camera_capture_claim": False,
            "actions": [],
            "validation_errors": [],
            "raw_summary": None,
        }
        if not raw_bytes:
            return result

        ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else "jpg"
        mime_map = {
            "jpg": "image/jpeg",
            "jpeg": "image/jpeg",
            "png": "image/png",
            "webp": "image/webp",
            "tif": "image/tiff",
            "tiff": "image/tiff",
        }
        mime = mime_map.get(ext, "image/jpeg")

        if self._has_c2pa:
            try:
                import c2pa

                stream = io.BytesIO(raw_bytes)
                with c2pa.Reader(mime, stream) as reader:
                    manifest_json = reader.json()
                if manifest_json:
                    parsed = json.loads(manifest_json)
                    active_id = parsed.get("active_manifest")
                    manifests = parsed.get("manifests") or {}
                    active = manifests.get(active_id, {}) if active_id else {}
                    if not active and manifests:
                        active = next(iter(manifests.values()))

                    if active:
                        result["detected"] = True
                        claim_gen = active.get("claim_generator") or active.get("claim_generator_info")
                        if isinstance(claim_gen, list) and claim_gen:
                            claim_gen = claim_gen[0].get("name", str(claim_gen[0]))
                        result["claim_generator"] = str(claim_gen) if claim_gen else None

                        val_status = parsed.get("validation_status") or []
                        result["validation_errors"] = [
                            str(v.get("code", v)) for v in val_status if isinstance(v, dict)
                        ]
                        result["valid_signature"] = len(result["validation_errors"]) == 0

                        # 提取编辑历史链与数字来源类型
                        actions_list: List[str] = []
                        blob_lower = json.dumps(active, ensure_ascii=False).lower()
                        for assertion in active.get("assertions") or []:
                            label = str(assertion.get("label", ""))
                            data = assertion.get("data") or {}
                            if "actions" in label and isinstance(data, dict):
                                for act in data.get("actions") or []:
                                    if isinstance(act, dict):
                                        act_name = act.get("action", "")
                                        src_type = act.get("digitalSourceType", "")
                                        desc = f"{act_name}" + (f" ({src_type.rsplit('/', 1)[-1]})" if src_type else "")
                                        if desc:
                                            actions_list.append(desc)
                        result["actions"] = actions_list[:10]

                        if any(
                            k in blob_lower
                            for k in (
                                "trainedalgorithmicmedia",
                                "compositewithtrainedalgorithmicmedia",
                                "openai",
                                "dall-e",
                                "firefly",
                                "midjourney",
                                "stable diffusion",
                                "generative",
                            )
                        ):
                            result["is_ai_generated_claim"] = True
                        elif "digitalcapture" in blob_lower and not result["is_ai_generated_claim"]:
                            result["is_camera_capture_claim"] = True

                        result["raw_summary"] = {
                            "title": active.get("title"),
                            "signature_info": active.get("signature_info"),
                            "active_manifest": active_id,
                        }
                        return result
            except Exception as exc:
                # 无 C2PA manifest 时 c2pa-python 会抛 ManifestNotFound，属于正常情况
                err_str = str(exc)
                if "ManifestNotFound" not in err_str and "No JUMBF" not in err_str:
                    logger.debug("c2pa-python read notice: %s", err_str)

        # JUMBF / PNG caBX / 字节级兜底扫描（兼容非标准或被部分截断的 C2PA 容器）
        has_jumbf_sig = (
            b"c2pa" in raw_bytes
            and (b"jumb" in raw_bytes or b"caBX" in raw_bytes or b"c2ma" in raw_bytes or b"c2cl" in raw_bytes)
        )
        if has_jumbf_sig:
            result["detected"] = True
            result["parser"] = "jumbf_fallback"
            result["valid_signature"] = False
            ascii_window = re.findall(rb"[ -~]{6,80}", raw_bytes)
            hits = [
                s.decode("ascii", errors="ignore")
                for s in ascii_window
                if any(
                    k in s.lower()
                    for k in (b"openai", b"adobe", b"firefly", b"c2pa", b"trainedalgorithmic", b"leica", b"sony", b"nikon")
                )
            ]
            if hits:
                result["claim_generator"] = hits[0]
            joined = " ".join(hits).lower()
            if any(k in joined for k in ("openai", "firefly", "trainedalgorithmic", "dall-e", "midjourney")):
                result["is_ai_generated_claim"] = True
            result["actions"] = hits[:5]

        return result

    # ------------------------------------------------------------------
    # 3. 隐式 AIGC 元数据解析（PNG chunks / EXIF / XMP / 国标 AIGC 字段）
    # ------------------------------------------------------------------
    def _detect_implicit_metadata(
        self, image: Image.Image, raw_bytes: Optional[bytes]
    ) -> Dict[str, Any]:
        found_fields: Dict[str, str] = {}
        matched_sources: List[str] = []
        gb_aigc_flag: Optional[Dict[str, Any]] = None

        # A. PIL image.info + 原始 PNG tEXt/iTXt/zTXt 块
        for k, v in (image.info or {}).items():
            if isinstance(v, (str, bytes)):
                text_val = v.decode("utf-8", errors="ignore") if isinstance(v, bytes) else v
                if len(text_val) > 0:
                    found_fields[f"info:{k}"] = text_val[:1200]

        if raw_bytes:
            png_chunks = _parse_png_text_chunks(raw_bytes)
            for k, v in png_chunks.items():
                found_fields[f"png:{k}"] = v[:1200]

        # B. EXIF 字段
        try:
            exif = image.getexif()
            if exif:
                for tag_id, val in exif.items():
                    tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    val_str = val.decode("utf-8", errors="ignore") if isinstance(val, bytes) else str(val)
                    if val_str.strip():
                        found_fields[f"exif:{tag_name}"] = val_str[:800]
        except Exception:
            pass

        # C. XMP XML 片段
        xmp_text = _extract_xmp_text(raw_bytes) if raw_bytes else ""
        if xmp_text:
            found_fields["xmp:snippet"] = xmp_text[:1500]

        # D. 规则匹配常见生成工具 & 国标 AIGC 隐式标识
        all_lower = "\n".join(f"{k}={v}" for k, v in found_fields.items()).lower()

        if any(k in found_fields for k in ("png:parameters", "info:parameters")) and (
            "steps:" in all_lower or "sampler:" in all_lower or "cfg scale:" in all_lower
        ):
            matched_sources.append("Stable Diffusion WebUI (PNG parameters)")
        if any(k in found_fields for k in ("png:workflow", "info:workflow", "png:prompt", "info:prompt")):
            if "ksampler" in all_lower or "class_type" in all_lower or "nodes" in all_lower:
                matched_sources.append("ComfyUI Workflow (PNG JSON)")
        if "novelai" in all_lower:
            matched_sources.append("NovelAI (PNG Metadata)")
        if "sd-metadata" in all_lower or "invokeai" in all_lower:
            matched_sources.append("InvokeAI (PNG Metadata)")
        if "midjourney" in all_lower or ("--ar " in all_lower and "--v " in all_lower):
            matched_sources.append("Midjourney (EXIF/XMP)")
        if "firefly" in all_lower or "generative fill" in all_lower:
            matched_sources.append("Adobe Firefly / Photoshop AI")
        if "trainedalgorithmicmedia" in all_lower or "compositewithtrainedalgorithmicmedia" in all_lower:
            matched_sources.append("IPTC DigitalSourceType (TrainedAlgorithmicMedia)")

        # 检查中国国标《人工智能生成合成内容标识办法》隐式元数据字段（AIGC JSON）
        for k, v in found_fields.items():
            if "aigc" in k.lower() or ("contentproducer" in v.lower() and "produceid" in v.lower()):
                try:
                    m = re.search(r"\{.*?\}", v, re.S)
                    if m:
                        gb_aigc_flag = json.loads(m.group(0))
                    else:
                        gb_aigc_flag = {"raw": v[:300]}
                except Exception:
                    gb_aigc_flag = {"raw": v[:300]}
                matched_sources.append("国标 AIGC 隐式标识字段 (GB/T 45225)")
                break

        if not matched_sources:
            for kw in AI_METADATA_KEYWORDS:
                if kw in all_lower:
                    matched_sources.append(f"隐式 AIGC 关键词命中 ({kw})")
                    break

        camera_make = found_fields.get("exif:Make") or ""
        camera_model = found_fields.get("exif:Model") or ""
        camera_info = f"{camera_make} {camera_model}".strip() or None

        # 提取精选展示字段（去除冗长原始 XMP）
        preview_fields = {
            k: (v[:240] + "..." if len(v) > 240 else v)
            for k, v in list(found_fields.items())[:12]
            if k != "xmp:snippet"
        }

        return {
            "detected_aigc_metadata": len(matched_sources) > 0,
            "matched_sources": matched_sources,
            "gb_aigc_flag": gb_aigc_flag,
            "camera_exif": camera_info,
            "software_exif": found_fields.get("exif:Software"),
            "field_count": len(found_fields),
            "preview_fields": preview_fields,
        }

    # ------------------------------------------------------------------
    # 4. LSB 最低有效位卡方检验（Westfeld & Pfitzmann Chi-Square Attack）
    # ------------------------------------------------------------------
    def _detect_lsb_chi_square(self, image: Image.Image) -> Dict[str, Any]:
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
        flat = arr.reshape(-1, 3)
        total_pixels = flat.shape[0]

        # 对前 15%、35%、100% 像素前缀执行 PoV 卡方检验（顺序 LSB 隐写在前部前缀 p-value 极接近 1.0）
        prefixes = (0.15, 0.35, 1.0)
        channel_names = ("R", "G", "B")
        channel_p_max: Dict[str, float] = {}
        channel_full_p: Dict[str, float] = {}

        for c_idx, cname in enumerate(channel_names):
            vals = flat[:, c_idx]
            best_p = 0.0
            full_p = 0.0
            for frac in prefixes:
                n_pix = max(256, int(total_pixels * frac))
                hist = np.bincount(vals[:n_pix], minlength=256).astype(np.float64)
                even_bins = hist[0::2]
                odd_bins = hist[1::2]
                expected = (even_bins + odd_bins) / 2.0
                valid = expected >= 5.0
                df = int(np.sum(valid)) - 1
                if df <= 5:
                    p_val = 0.0
                else:
                    chi_stat = float(np.sum(((even_bins[valid] - expected[valid]) ** 2) / expected[valid]))
                    p_val = float(chi2.sf(chi_stat, df))
                if frac == 1.0:
                    full_p = p_val
                if p_val > best_p:
                    best_p = p_val
            channel_p_max[cname] = round(best_p, 4)
            channel_full_p[cname] = round(full_p, 4)

        high_p_channels = sum(1 for p in channel_p_max.values() if p >= 0.95)
        max_p = max(channel_p_max.values()) if channel_p_max else 0.0
        suspected = high_p_channels >= 2 and max_p >= 0.98

        return {
            "suspected": suspected,
            "channel_max_pvalue": channel_p_max,
            "channel_full_pvalue": channel_full_p,
            "max_pvalue": round(max_p, 4),
            "interpretation": (
                "多通道 LSB 对值分布呈现高度均衡（p≥0.98），疑似存在常规顺序 LSB 隐写或嵌入痕迹。"
                if suspected
                else "未检出显著的顺序 LSB 隐写统计异常。"
            ),
        }

    def analyze(
        self,
        image: Image.Image,
        context: Optional[Dict[str, Any]] = None,
    ) -> DetectorResult:
        t0 = time.perf_counter()
        self.ensure_loaded()

        ctx = context or {}
        raw_bytes: Optional[bytes] = ctx.get("raw_bytes")
        filename: str = ctx.get("filename", "image.png")

        wm_res = self._detect_invisible_watermark(image)
        c2pa_res = self._detect_c2pa(raw_bytes, filename)
        meta_res = self._detect_implicit_metadata(image, raw_bytes)
        lsb_res = self._detect_lsb_chi_square(image)

        evidences: List[EvidenceItem] = []
        sub_score: Optional[float] = None  # 若无阳性信号，仅提供证据不强行拉低/拉高深度模型分数

        if wm_res["detected"]:
            sub_score = 92.0
            evidences.append(
                EvidenceItem(
                    title=f"检出开源隐形水印（{wm_res['algorithm']}）",
                    detail=(
                        f"通过 ShieldMnt invisible-watermark ({wm_res['algorithm']}) 成功解码隐形水印载荷 "
                        f"「{wm_res['matched_signature'] or wm_res['payload']}」（比特匹配率 {wm_res['bit_similarity']*100:.1f}%），"
                        "该特征强烈指向 Stable Diffusion 或同类开源 AIGC 生成管线。"
                    ),
                    severity="high",
                    engine=self.name,
                    score_impact=92.0,
                )
            )

        if c2pa_res["detected"]:
            if c2pa_res["is_ai_generated_claim"]:
                sub_score = max(sub_score or 0.0, 95.0)
                evidences.append(
                    EvidenceItem(
                        title="C2PA 内容凭证声明该图像由 AI 生成/合成",
                        detail=(
                            f"解析到 C2PA 数字内容凭证（签发器: {c2pa_res['claim_generator'] or '未知'}，"
                            f"签名校验: {'有效' if c2pa_res['valid_signature'] else '未通过或兜底解析'}），"
                            f"包含 AI 合成来源声明（actions: {', '.join(c2pa_res['actions']) or 'trainedAlgorithmicMedia'}）。"
                        ),
                        severity="high",
                        engine=self.name,
                        score_impact=95.0,
                    )
                )
            elif c2pa_res["is_camera_capture_claim"] and c2pa_res["valid_signature"]:
                sub_score = 8.0
                evidences.append(
                    EvidenceItem(
                        title="C2PA 内容凭证验真：物理相机原片签名有效",
                        detail=f"通过 c2pa-python 验证该图像携带有效的相机 C2PA 原始拍摄凭证（{c2pa_res['claim_generator'] or '认证设备'}），显著降低伪造风险。",
                        severity="positive",
                        engine=self.name,
                        score_impact=-25.0,
                    )
                )
            else:
                evidences.append(
                    EvidenceItem(
                        title="检测到 C2PA 内容凭证元数据",
                        detail=f"签发器：{c2pa_res['claim_generator'] or '未知'}，编辑链路：{', '.join(c2pa_res['actions']) or '无详细操作记录'}。",
                        severity="info",
                        engine=self.name,
                    )
                )

        if meta_res["detected_aigc_metadata"]:
            sub_score = max(sub_score or 0.0, 88.0)
            evidences.append(
                EvidenceItem(
                    title="隐式元数据检出 AIGC 生成工具标识",
                    detail=f"在 PNG 文本块 / EXIF / XMP 中发现明确生成来源痕迹：{', '.join(meta_res['matched_sources'])}。",
                    severity="high",
                    engine=self.name,
                    score_impact=88.0,
                )
            )

        if lsb_res["suspected"]:
            sub_score = max(sub_score or 0.0, 62.0)
            evidences.append(
                EvidenceItem(
                    title="LSB 卡方检验提示疑似隐写痕迹",
                    detail=f"RGB 最低有效位 PoV 卡方检验最大 p-value={lsb_res['max_pvalue']}（{lsb_res['channel_max_pvalue']}），疑似携带隐写或低比特位嵌入数据。",
                    severity="medium",
                    engine=self.name,
                )
            )

        if not evidences:
            cam_hint = f"（相机 EXIF：{meta_res['camera_exif']}）" if meta_res["camera_exif"] else "（未包含相机 EXIF）"
            evidences.append(
                EvidenceItem(
                    title="未检出已知开源隐形水印、C2PA 或隐式 AIGC 标识",
                    detail=f"已扫描 DWT-DCT/SVD 盲水印、C2PA 凭证、PNG/EXIF/XMP 元数据及 LSB 卡方隐写均未见阳性命中{cam_hint}。注：闭源水印（如 SynthID）暂不支持本地解码。",
                    severity="info",
                    engine=self.name,
                )
            )

        has_any_provenance_hit = bool(
            wm_res["detected"] or meta_res["detected_aigc_metadata"] or c2pa_res["is_ai_generated_claim"]
        )
        summary_parts = []
        if wm_res["detected"]:
            summary_parts.append(f"命中 {wm_res['algorithm']} 水印")
        if c2pa_res["detected"]:
            summary_parts.append("含 C2PA 凭证")
        if meta_res["detected_aigc_metadata"]:
            summary_parts.append("含 AIGC 隐式元数据")
        if lsb_res["suspected"]:
            summary_parts.append("LSB 卡方疑似隐写")
        summary = " / ".join(summary_parts) if summary_parts else "未检出已知开源水印或 AIGC 隐式标识"

        elapsed_ms = (time.perf_counter() - t0) * 1000
        return DetectorResult(
            engine_name=self.name,
            display_name=self.display_name,
            category=self.category,
            version=self.version,
            device=self.device,
            status=self.status.value,
            status_note=self.status_note,
            score=sub_score,  # 无阳性凭证时返回 None，避免“无水印”错误稀释深度模型 AI 风险分
            confidence=0.95 if has_any_provenance_hit else 0.5,
            weight=self.weight,
            elapsed_ms=elapsed_ms,
            summary=summary,
            details={
                "invisible_watermark": wm_res,
                "c2pa": c2pa_res,
                "implicit_metadata": meta_res,
                "lsb_chi_square": lsb_res,
                "has_aigc_provenance_hit": has_any_provenance_hit,
                "coverage_notice": WATERMARK_COVERAGE_NOTICE,
            },
            evidences=evidences,
        )
