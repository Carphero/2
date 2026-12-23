# VeriSight AI 检测引擎插件扩展指南（v2 演进路线）

本平台采用 `BaseDetector` + `DetectorRegistry` + `RiskFusionEngine` 插件化架构。新增任何开源算法只需 **3 步**，无需改动 API 路由、批量队列或前端核心代码。

## 推荐 v2 优先接入的三大开源算法

| 阶段 | 开源项目 | 会议 / 能力 | 融合定位 | 接入要点 |
| :--- | :--- | :--- | :--- | :--- |
| **v2.1** | **NPR** (`chuangchuangtan/NPR-DeepfakeDetection`) | CVPR 2024 · 跨生成器 AIGC 检测 | `ai_generation` (建议权重 `0.22`) | 提取邻域像素差值残差（Neighboring Pixel Relationships）送入 ResNet-50，对 SDXL/Flux/Midjourney 上采样伪影极敏感且显存占用极低（<500MB）。 |
| **v2.2** | **TruFor** (`grip-unina/TruFor`) | CVPR 2023 · 深度局部篡改定位 | `tamper_localization` (建议权重 `0.20`) | RGB + Noiseprint++ 双流 Transformer，直接返回整图完整性分与像素级热力图；将热力图封装为 `VisualArtifact(overlay_supported=True)` 即可自动出现在前端叠加滑块视图。 |
| **v2.3** | **SBI** (`mapooon/SelfBlendedImages`) | CVPR 2022 · 人脸换脸 Deepfake 检测 | `face_deepfake` (建议权重 `0.25`) | 先调用人脸检测器（RetinaFace / MediaPipe）裁剪人脸；若图像中**未检出人脸**，返回 `score=None`，融合引擎会自动重归一化权重，绝不误伤风景/商品图。 |

## 零侵入接入步骤

1. 在 `engines/plugins/` 下新建文件（可复制 `template_detector.py`），继承 `engines.base.BaseDetector`。
2. 实现 `load()` 与 `analyze(image, context) -> DetectorResult`，GPU 推理请包裹在 `with GPU_INFERENCE_LOCK:` 中以保证批量任务下的显存安全。
3. 在 `app.py` 的引擎装配函数中注册实例：
   ```python
   registry.register(NPRDetector(weights_path="weights/npr/NPR.pth", weight=0.22))
   ```
4. 重启服务后，新引擎会自动出现在：
   - 前端「引擎状态与开关」面板（支持一键开关、权重查看与 GPU/CPU 状态监控）；
   - 单图与批量检测报告的「各开源算法子分明细」；
   - 若返回了 `VisualArtifact`，前端热力图对比工具会自动渲染对应视图切换按钮。
