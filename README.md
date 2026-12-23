# VeriSight AI · 图像伪造检测平台 (v1)

面向内部团队的插件化 **AI 图像伪造检测与数字取证平台（v1 基础版）**，基于 Python + FastAPI + SQLite + PyTorch 构建，支持 NVIDIA GPU `FP16` 加速与 HuggingFace 镜像自动切换（`HF_ENDPOINT=https://hf-mirror.com`）。

## 核心特性

### 1. 插件化多引擎检测架构（`BaseDetector` + `DetectorRegistry`）
- **引擎 A · 开源现代 AIGC 深度模型**：默认集成 `Ateeqq/ai-vs-human-image-detector`（可配置切换 `Organika/sdxl-detector`），采用 **等比例 1:1 多视角无畸变切片（Isotropic Multi-Crop）+ 中位数融合**，有效避免非方形真实照片拉伸误报，NVIDIA GPU 自动启用 `FP16` 推理。
- **引擎 B · UnivFD 跨生成器检测（CVPR 2023）**：参考 `WisconsinAIVision/UniversalFakeDetect`，基于冻结 `CLIP ViT-L/14` 视觉特征 + 官方线性分类头 `fc_weights.pth`；缺少线性头权重时自动降级为同骨干零样本真伪语义对比评分并在前端明确标注。
- **引擎 C · 2D FFT 频域取证**：等比例中心裁切 + 2D Hann 窗提取径向功率谱密度（PSD）高频衰减与非轴向周期尖峰，并生成暗黑紫调可视化 2D FFT 频谱图。
- **引擎 D · 隐藏水印与数字来源凭证**：
  - ShieldMnt `invisible-watermark`（DWT-DCT / DWT-DCT-SVD 盲水印解码，支持 `StableDiffusionV1` 等常见载荷）；
  - `c2pa-python` C2PA Content Credentials 校验（附带 JUMBF / `caBX` 底层块解析兜底）；
  - PNG `tEXt/iTXt/zTXt`（SD WebUI / ComfyUI / NovelAI / InvokeAI）、EXIF / XMP / IPTC（Midjourney / Adobe Firefly / 国标 AIGC 隐式标识）解析；
  - Westfeld-Pfitzmann LSB 最低有效位卡方隐写检验；
  - 报告透明标注覆盖范围与边界（如闭源专有水印 Google SynthID 暂不支持本地解码，已预留扩展槽位）。
- **引擎 E · 局部篡改热力图定位**：结合 **ELA（Error Level Analysis）** 与 **高频噪声残差方差场** 生成可实时调节透明度叠加对比的伪彩色热力图。
- **风险融合引擎**：根据活跃引擎状态自动重归一化权重，融合来源凭证保底规则与跨模型共识防误报保护，输出 0–100 综合风险分、风险等级与可解释中文证据链。

### 2. 平台业务能力
- **单图深度检测**：拖拽上传、激光扫描动效、综合风险仪表盘、引擎子分明细、交互式热力图透明度叠加与四视图切换（原图 / ELA / 噪声残差 / FFT 频谱）、JSON 导出。
- **批量队列检测**：多图异步并发队列 + GPU 推理互斥锁防显存 OOM、实时进度与风险分布汇总、侧滑完整诊断抽屉、CSV（UTF-8 BOM）/ JSON 导出。
- **历史记录与人工复核**：SQLite WAL 持久化存储，支持按风险等级、水印/凭证标志、复核状态与文件名检索，支持人工标记「待复核 / 确认伪造 / 确认真实 / 误报」与级联删除。
- **标准 REST API**：内置 FastAPI `/docs` Swagger 接口文档，便于内部业务系统对接。

## 目录结构

```text
.
├── app.py                     # FastAPI 启动入口与静态资源托管
├── config.py                  # 全局配置（模型ID、GPU FP16、风险阈值、路径）
├── api/routes.py              # REST API 路由 (/api/v1/*)
├── db/database.py             # SQLite WAL 持久化层
├── engines/                   # 插件化检测引擎
│   ├── base.py                # BaseDetector 基类、DetectorResult 与 GPU 锁
│   ├── registry.py            # DetectorRegistry 注册中心
│   ├── hf_aigc_detector.py    # HuggingFace AIGC 深度模型 (FP16 + Isotropic Multi-Crop)
│   ├── univfd_detector.py     # UnivFD (CLIP ViT-L/14 + fc_weights.pth / 零样本降级)
│   ├── fft_detector.py        # 2D FFT 频域取证
│   ├── watermark_c2pa_detector.py  # invisible-watermark + C2PA + 隐式元数据 + LSB
│   ├── tamper_heatmap_detector.py  # ELA + 高频噪声残差热力图
│   ├── fusion.py              # 动态风险融合引擎
│   └── plugins/               # v2 插件模板与接入指南 (NPR / TruFor / SBI)
├── services/                  # 业务编排、异步批量队列、HF 镜像自动检测
├── static/                    # MotionSites 风格暗黑紫调单页前端
├── scripts/                   # UnivFD 权重拉取脚本 & 端到端验证脚本
├── weights/univfd/            # UnivFD 官方线性分类头权重 (fc_weights.pth)
├── requirements.txt
├── start.bat                  # Windows 一键启动 (CMD)
└── start.ps1                  # Windows 一键启动 (PowerShell)
```

## 快速开始（Windows + NVIDIA GPU）

1. **安装依赖**（若已有 PyTorch + CUDA 环境，建议保留现有 GPU 版 `torch`）：
   ```powershell
   pip install -r requirements.txt
   ```
2. **可选：一键拉取 UnivFD 官方分类头权重**（仓库已内置 4KB `fc_weights.pth`，缺失时可运行）：
   ```powershell
   python scripts/download_univfd_weights.py
   ```
3. **一键启动平台**：
   - 双击 `start.bat` 或运行 `.\start.ps1`
   - 浏览器访问：`http://127.0.0.1:8000`
   - Swagger API 文档：`http://127.0.0.1:8000/docs`
4. **端到端验证**：
   ```powershell
   python scripts/verify_e2e.py --base-url http://127.0.0.1:8000
   ```

## 常用环境变量

| 变量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `HF_ENDPOINT` | 自动探测（不可达时切至 `https://hf-mirror.com`） | 指定 HuggingFace 镜像地址 |
| `HF_AIGC_MODEL_ID` | `Ateeqq/ai-vs-human-image-detector` | 切换引擎 A 模型（如 `Organika/sdxl-detector`） |
| `USE_FP16` | `true` | CUDA GPU 上自动启用半精度推理 |
| `PORT` | `8000` | Web 与 API 服务监听端口 |

## v2 插件扩展路线

参见 [engines/plugins/README.md](engines/plugins/README.md) 与 [engines/plugins/template_detector.py](engines/plugins/template_detector.py)，支持零侵入接入：
- **NPR (CVPR'24)**：`chuangchuangtan/NPR-DeepfakeDetection`
- **TruFor (CVPR'23)**：Noiseprint++ 深度局部篡改像素级定位热力图
- **SBI (CVPR'22)**：人脸换脸 Deepfake 专项检测
