/* VeriSight AI · 前端交互与状态管理 */

const state = {
  currentView: "single",
  engines: [],
  currentSingleReport: null,
  currentBatchId: null,
  batchPollTimer: null,
  drawerReport: null,
  searchTimer: null,
};

const REVIEW_LABELS = {
  pending: { text: "待复核", pill: "pill-neutral" },
  confirmed_fake: { text: "确认伪造", pill: "pill-high" },
  confirmed_real: { text: "确认真实", pill: "pill-low" },
  false_positive: { text: "误报", pill: "pill-medium" },
};

const ENGINE_STATUS_LABELS = {
  ready: { text: "运行就绪", pill: "pill-low" },
  degraded: { text: "降级运行", pill: "pill-medium" },
  loading: { text: "加载中", pill: "pill-violet" },
  unloaded: { text: "未加载", pill: "pill-neutral" },
  disabled: { text: "已关闭", pill: "pill-neutral" },
  error: { text: "异常", pill: "pill-high" },
};

const CATEGORY_LABELS = {
  ai_generation: "AI 生成检测",
  frequency_forensics: "频域信号取证",
  watermark_provenance: "水印与来源凭证",
  tamper_localization: "局部篡改热力图",
  face_deepfake: "人脸换脸检测",
};

function escapeHtml(str) {
  if (str === null || str === undefined) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatBytes(bytes) {
  if (!bytes && bytes !== 0) return "--";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatTime(isoStr) {
  if (!isoStr) return "--";
  try {
    const d = new Date(isoStr);
    const pad = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  } catch {
    return isoStr;
  }
}

function riskPillClass(level) {
  if (level === "high") return "pill-high";
  if (level === "medium") return "pill-medium";
  return "pill-low";
}

function riskStrokeColor(level) {
  if (level === "high") return "#FB7185";
  if (level === "medium") return "#FBBF24";
  return "#34D399";
}

function showToast(message) {
  const container = document.getElementById("toastContainer");
  const el = document.createElement("div");
  el.className = "toast";
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => {
    el.style.opacity = "0";
    el.style.transform = "translateY(6px)";
    el.style.transition = "all 220ms ease";
    setTimeout(() => el.remove(), 240);
  }, 3000);
}

function downloadJsonFile(data, filename) {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

// =========================================================================
// 导航切换
// =========================================================================
function switchView(viewName) {
  state.currentView = viewName;
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewName);
  });
  document.querySelectorAll(".view-section").forEach((sec) => {
    sec.classList.toggle("active", sec.id === `view-${viewName}`);
  });

  if (viewName === "history") {
    loadHistory();
  } else if (viewName === "engines") {
    loadEngines();
  }
}

// =========================================================================
// 系统健康 / GPU 遥测 / 引擎状态加载
// =========================================================================
async function loadHealth() {
  try {
    const res = await fetch("/api/v1/health");
    if (!res.ok) return;
    const data = await res.json();

    const badge = document.getElementById("gpuDeviceBadge");
    const gpuNameEl = document.getElementById("gpuNameText");
    const vram = document.getElementById("gpuVramText");
    const hfText = document.getElementById("hfMirrorText");

    if (data.gpu && data.gpu.available) {
      const shortName = (data.gpu.name || "CUDA GPU").replace("NVIDIA GeForce ", "");
      badge.textContent = data.gpu.fp16_enabled ? "GPU · FP16" : "GPU · FP32";
      badge.className = "status-pill pill-violet mono";
      if (gpuNameEl) gpuNameEl.textContent = shortName;
      vram.textContent = `VRAM ${Math.round(data.gpu.vram_allocated_mb)} / ${Math.round(data.gpu.vram_total_mb)} MB`;
    } else {
      badge.textContent = "CPU 模式";
      badge.className = "status-pill pill-neutral mono";
      if (gpuNameEl) gpuNameEl.textContent = "CPU 推理模式";
      vram.textContent = "未检测到 CUDA GPU";
    }

    if (data.hf_network) {
      const ep = data.hf_network.endpoint || "";
      hfText.textContent = data.hf_network.mirror_used
        ? `HF 镜像: hf-mirror.com`
        : `HF 直连: ${ep.replace("https://", "")}`;
    }

    if (data.stats) {
      document.getElementById("navHistoryCount").textContent = data.stats.total ?? 0;
    }
  } catch (err) {
    console.warn("Health check failed:", err);
  }
}

async function loadEngines() {
  try {
    const res = await fetch("/api/v1/engines");
    if (!res.ok) return;
    const data = await res.json();
    state.engines = data.engines || [];
    renderEngineChips();
    renderEnginesView();

    const anyLoading = state.engines.some((e) => e.status === "loading");
    const dot = document.getElementById("navEngineDot");
    dot.classList.toggle("loading", anyLoading);
  } catch (err) {
    console.warn("Load engines failed:", err);
  }
}

function renderEngineChips() {
  const container = document.getElementById("singleActiveEngineChips");
  if (!container) return;
  container.innerHTML = state.engines
    .map((e) => {
      const st = ENGINE_STATUS_LABELS[e.status] || ENGINE_STATUS_LABELS.unloaded;
      const cls = e.enabled ? (e.status === "degraded" ? "pill-medium" : e.status === "ready" ? "pill-violet" : "pill-neutral") : "pill-neutral";
      return `<span class="status-pill ${cls}" title="${escapeHtml(e.status_note)}">${escapeHtml(e.display_name)} · ${e.enabled ? st.text : "已关闭"}</span>`;
    })
    .join("");
}

function renderEnginesView() {
  const grid = document.getElementById("enginesGrid");
  if (!grid) return;

  grid.innerHTML = state.engines
    .map((e) => {
      const st = ENGINE_STATUS_LABELS[e.status] || ENGINE_STATUS_LABELS.unloaded;
      const cat = CATEGORY_LABELS[e.category] || e.category;
      return `
        <div class="engine-card">
          <div class="engine-card-head">
            <div>
              <div class="card-kicker mono">${escapeHtml(cat)} · v${escapeHtml(e.version)}</div>
              <div class="engine-title">${escapeHtml(e.display_name)}</div>
            </div>
            <label class="switch" title="按需开启或关闭该检测引擎">
              <input type="checkbox" data-engine-toggle="${escapeHtml(e.name)}" ${e.enabled ? "checked" : ""} />
              <span class="switch-slider"></span>
            </label>
          </div>
          <div class="engine-desc">${escapeHtml(e.description)}</div>
          <div class="engine-meta-row">
            <span class="status-pill ${st.pill}">${st.text}</span>
            <span class="status-pill pill-neutral mono">${escapeHtml(e.device)}</span>
            <span class="status-pill pill-violet mono">基准权重 ${(e.weight * 100).toFixed(0)}%</span>
          </div>
          <div class="engine-note">${escapeHtml(e.status_note)}</div>
        </div>
      `;
    })
    .join("");

  grid.querySelectorAll("[data-engine-toggle]").forEach((input) => {
    input.addEventListener("change", async (ev) => {
      const name = ev.target.dataset.engineToggle;
      const enabled = ev.target.checked;
      try {
        const res = await fetch(`/api/v1/engines/${encodeURIComponent(name)}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ enabled }),
        });
        if (!res.ok) throw new Error("更新失败");
        showToast(`${enabled ? "已开启" : "已关闭"}检测引擎，融合权重将自动重归一化`);
        await loadEngines();
      } catch (err) {
        ev.target.checked = !enabled;
        showToast(`切换失败: ${err.message}`);
      }
    });
  });
}

// =========================================================================
// 核心诊断报告渲染器（单图页面 & 侧滑详情抽屉共用）
// =========================================================================
function renderReportInto(container, report, options = {}) {
  const score = Number(report.risk_score || 0);
  const radius = 72;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = circumference * (1 - Math.min(100, Math.max(0, score)) / 100);
  const strokeColor = riskStrokeColor(report.risk_level);

  const visuals = report.visuals || {};
  const visualOrder = ["original", "ela_heatmap", "noise_residual", "fft_spectrum"];
  // 兼容 v2 插件新增的可视化热力图产物
  Object.keys(visuals).forEach((k) => {
    if (!visualOrder.includes(k)) visualOrder.push(k);
  });
  const availableVisuals = visualOrder.filter((k) => visuals[k] && visuals[k].url).map((k) => visuals[k]);

  const prov = report.provenance || {};
  const iw = prov.invisible_watermark || {};
  const c2pa = prov.c2pa || {};
  const meta = prov.implicit_metadata || {};
  const lsb = prov.lsb_chi_square || {};
  const coverage = prov.coverage_notice || {};

  const defaultOverlayKey = visuals.ela_heatmap ? "ela_heatmap" : "original";

  container.innerHTML = `
    <div class="report-hero-grid">
      <!-- 综合风险仪表盘 -->
      <div class="surface-card gauge-card">
        <div class="card-kicker mono">FUSED FORENSIC SCORE</div>
        <div class="gauge-wrap">
          <svg class="gauge-svg" viewBox="0 0 170 170">
            <circle class="gauge-track" cx="85" cy="85" r="${radius}"></circle>
            <circle class="gauge-progress" cx="85" cy="85" r="${radius}"
              stroke="${strokeColor}"
              stroke-dasharray="${circumference.toFixed(2)}"
              stroke-dashoffset="${circumference.toFixed(2)}"
              data-target-offset="${dashOffset.toFixed(2)}"></circle>
          </svg>
          <div class="gauge-center">
            <div class="gauge-score mono" style="color:${strokeColor}">${score.toFixed(1)}</div>
            <div class="gauge-unit mono">RISK / 100</div>
          </div>
        </div>
        <span class="status-pill ${riskPillClass(report.risk_level)}" style="font-size:13px;padding:6px 14px;">
          ${escapeHtml(report.risk_label || "未知")}
        </span>
        <p class="verdict-text">${escapeHtml(report.verdict_summary || "")}</p>
        <div class="meta-strip mono">
          <div class="meta-kv"><span>分辨率</span><strong>${report.width || "-"} × ${report.height || "-"}</strong></div>
          <div class="meta-kv"><span>文件大小</span><strong>${formatBytes(report.file_size)}</strong></div>
          <div class="meta-kv"><span>推理耗时</span><strong>${Math.round(report.elapsed_ms || 0)} ms</strong></div>
          <div class="meta-kv"><span>SHA-256</span><strong>${escapeHtml((report.file_hash || "").slice(0, 10))}…</strong></div>
        </div>
      </div>

      <!-- 交互式热力图叠加与多视图检查器 -->
      <div class="surface-card inspector-card">
        <div class="inspector-top">
          <div>
            <div class="card-kicker mono">INTERACTIVE VISUAL FORENSICS</div>
            <div class="panel-title">可解释热力图叠加与频谱检查</div>
          </div>
          <div class="view-tabs" data-view-tabs>
            ${availableVisuals
              .map(
                (v) => `
              <button class="view-tab-btn ${v.key === defaultOverlayKey ? "active" : ""}" data-vis-key="${escapeHtml(v.key)}">
                ${escapeHtml(v.label)}
              </button>`
              )
              .join("")}
          </div>
        </div>

        <div class="inspector-stage">
          <div class="inspector-layer-wrap">
            <img class="inspector-base-img" data-base-img src="${escapeHtml(report.image_url)}" alt="检测图像" />
            <img class="inspector-overlay-img" data-overlay-img src="" alt="热力图叠加" style="opacity:0;display:none;" />
          </div>
        </div>

        <div class="opacity-bar" data-opacity-bar style="display:none;">
          <span class="opacity-label">热力图叠加透明度</span>
          <input type="range" min="0" max="100" value="68" class="opacity-slider" data-opacity-slider />
          <span class="mono text-violet" data-opacity-val>68%</span>
        </div>
        <div class="inspector-caption" data-vis-caption></div>
      </div>
    </div>

    <div class="report-two-col">
      <!-- 各开源算法子分明细 -->
      <div class="surface-card">
        <div class="panel-header">
          <h3 class="panel-title">各开源算法引擎子分明细</h3>
          <span class="panel-sub mono">${(report.engines || []).length} 个活跃引擎</span>
        </div>
        <div class="subscore-list">
          ${(report.engines || [])
            .map((eng) => {
              const hasScore = eng.score !== null && eng.score !== undefined;
              const sVal = hasScore ? Number(eng.score) : 0;
              const barCls = sVal >= 68 ? "high" : sVal >= 38 ? "medium" : "low";
              const st = ENGINE_STATUS_LABELS[eng.status] || ENGINE_STATUS_LABELS.unloaded;
              const effW = (report.effective_weights || {})[eng.engine_name];
              const wLabel = effW !== undefined ? `动态权重 ${(effW * 100).toFixed(0)}%` : "辅助证据";
              return `
                <div class="subscore-item">
                  <div class="subscore-top">
                    <div class="subscore-name">${escapeHtml(eng.display_name)}</div>
                    <div class="subscore-badges">
                      <span class="status-pill ${st.pill}">${st.text}</span>
                      <span class="status-pill pill-neutral mono">${escapeHtml(eng.device)}</span>
                      <span class="mono" style="font-weight:700;font-size:15px;">${hasScore ? sVal.toFixed(1) : "N/A"}</span>
                    </div>
                  </div>
                  <div class="subscore-bar-track">
                    <div class="subscore-bar-fill ${hasScore ? barCls : ""}" style="width:${hasScore ? Math.max(3, sVal) : 0}%"></div>
                  </div>
                  <div class="subscore-foot">
                    <span>${escapeHtml(eng.summary || eng.status_note || "")}</span>
                    <span class="mono">${wLabel} · ${Math.round(eng.elapsed_ms || 0)}ms</span>
                  </div>
                  ${
                    eng.status === "degraded"
                      ? `<div style="margin-top:6px;font-size:11.5px;color:#FCD34D;">⚡ ${escapeHtml(eng.status_note)}</div>`
                      : ""
                  }
                </div>
              `;
            })
            .join("")}
        </div>
      </div>

      <!-- 隐藏水印、C2PA 与数字来源凭证卡片 -->
      <div class="surface-card">
        <div class="panel-header">
          <h3 class="panel-title">隐藏水印与数字来源凭证</h3>
          <span class="status-pill ${report.has_any_provenance ? "pill-high" : "pill-neutral"}">
            ${report.has_any_provenance ? "检出来源标识" : "无已知开源水印"}
          </span>
        </div>

        <div class="provenance-grid">
          <div class="prov-tile">
            <div class="prov-tile-head">
              <span class="prov-tile-title">隐形盲水印 (DWT-DCT/SVD)</span>
              <span class="status-pill ${iw.detected ? "pill-high" : "pill-neutral"}">${iw.detected ? "已命中" : "未检出"}</span>
            </div>
            <div class="prov-tile-body mono">
              ${
                iw.detected
                  ? `算法: ${escapeHtml(iw.algorithm)}<br/>载荷: ${escapeHtml(iw.matched_signature || iw.payload)}<br/>匹配率: ${((iw.bit_similarity || 0) * 100).toFixed(1)}%`
                  : "已扫描 DWT-DCT 与 DWT-DCT-SVD（含 StableDiffusionV1 等常见比特串）"
              }
            </div>
          </div>

          <div class="prov-tile">
            <div class="prov-tile-head">
              <span class="prov-tile-title">C2PA 内容凭证</span>
              <span class="status-pill ${c2pa.detected ? (c2pa.is_ai_generated_claim ? "pill-high" : "pill-low") : "pill-neutral"}">
                ${c2pa.detected ? (c2pa.is_ai_generated_claim ? "AI 声明" : "含凭证") : "未检出"}
              </span>
            </div>
            <div class="prov-tile-body">
              ${
                c2pa.detected
                  ? `签发器: ${escapeHtml(c2pa.claim_generator || "未知")}<br/>校验: ${c2pa.valid_signature ? "签名有效" : "未通过/兜底解析"}`
                  : `解析器: ${escapeHtml(c2pa.parser || "c2pa-python")}，未发现 JUMBF / C2PA 签名链`
              }
            </div>
          </div>

          <div class="prov-tile">
            <div class="prov-tile-head">
              <span class="prov-tile-title">隐式 AIGC 元数据</span>
              <span class="status-pill ${meta.detected_aigc_metadata ? "pill-high" : "pill-neutral"}">
                ${meta.detected_aigc_metadata ? "命中标识" : "未命中"}
              </span>
            </div>
            <div class="prov-tile-body">
              ${
                meta.detected_aigc_metadata
                  ? escapeHtml((meta.matched_sources || []).join(" · "))
                  : meta.camera_exif
                  ? `相机 EXIF: ${escapeHtml(meta.camera_exif)}`
                  : "PNG 文本块 / EXIF / XMP / 国标 AIGC 字段均无命中"
              }
            </div>
          </div>

          <div class="prov-tile">
            <div class="prov-tile-head">
              <span class="prov-tile-title">LSB 卡方隐写检验</span>
              <span class="status-pill ${lsb.suspected ? "pill-medium" : "pill-neutral"}">
                ${lsb.suspected ? "疑似隐写" : "正常"}
              </span>
            </div>
            <div class="prov-tile-body mono">
              max p = ${lsb.max_pvalue !== undefined ? lsb.max_pvalue : "--"}<br/>
              R:${lsb.channel_max_pvalue?.R ?? "-"} · G:${lsb.channel_max_pvalue?.G ?? "-"} · B:${lsb.channel_max_pvalue?.B ?? "-"}
            </div>
          </div>
        </div>

        <div class="boundary-box">
          <strong>检测覆盖范围与技术边界：</strong>
          当前已覆盖 Stable Diffusion 开源 DWT-DCT/SVD 盲水印、C2PA 数字凭证、PNG/EXIF/XMP/国标 AIGC 隐式标识及 LSB 卡方统计。
          <br/>
          <span style="color:#C084FC;">边界说明：</span>${escapeHtml(
            (coverage.limitations && coverage.limitations[0]) ||
              "闭源专有水印（如 Google SynthID）暂不支持本地离线解码，架构已预留扩展槽位。"
          )}
        </div>
      </div>
    </div>

    <!-- 可解释中文证据链 -->
    <div class="surface-card">
      <div class="panel-header">
        <h3 class="panel-title">可解释取证依据链</h3>
        <span class="panel-sub">按风险显著度排序，供人工审核员快速核验</span>
      </div>
      <div class="evidence-list">
        ${(report.evidences || [])
          .map(
            (ev) => `
          <div class="evidence-item">
            <span class="evidence-dot ev-${escapeHtml(ev.severity || "info")}"></span>
            <div>
              <div class="evidence-title">${escapeHtml(ev.title)}</div>
              <div class="evidence-detail">${escapeHtml(ev.detail)}</div>
            </div>
          </div>`
          )
          .join("")}
      </div>
    </div>

    <!-- 人工复核标注条 -->
    <div class="review-bar">
      <div>
        <div style="font-weight:600;font-size:13.5px;">人工复核结论标注</div>
        <div style="font-size:12px;color:var(--text-secondary);">将复核结果持久化写入 SQLite 历史审计库</div>
      </div>
      <div class="review-btn-group" data-review-group>
        ${Object.entries(REVIEW_LABELS)
          .map(
            ([key, info]) => `
          <button class="review-chip ${report.review_status === key ? "active" : ""}" data-review-val="${key}">
            ${info.text}
          </button>`
          )
          .join("")}
      </div>
    </div>
  `;

  // 触发环形仪表盘平滑进场动画
  requestAnimationFrame(() => {
    const circle = container.querySelector(".gauge-progress");
    if (circle) {
      circle.style.strokeDashoffset = circle.dataset.targetOffset;
    }
  });

  // 绑定交互式热力图切换 & 透明度实时滑块
  const baseImg = container.querySelector("[data-base-img]");
  const overlayImg = container.querySelector("[data-overlay-img]");
  const opacityBar = container.querySelector("[data-opacity-bar]");
  const opacitySlider = container.querySelector("[data-opacity-slider]");
  const opacityVal = container.querySelector("[data-opacity-val]");
  const captionEl = container.querySelector("[data-vis-caption]");
  const tabButtons = container.querySelectorAll("[data-vis-key]");

  function applyVisualMode(visKey) {
    const vis = visuals[visKey] || visuals.original;
    if (!vis) return;

    tabButtons.forEach((b) => b.classList.toggle("active", b.dataset.visKey === visKey));
    captionEl.textContent = vis.description || "";

    if (vis.overlay_supported) {
      baseImg.src = report.image_url;
      overlayImg.src = vis.url;
      overlayImg.style.display = "block";
      opacityBar.style.display = "flex";
      const pct = Number(opacitySlider.value);
      overlayImg.style.opacity = String(pct / 100);
      opacityVal.textContent = `${pct}%`;
    } else {
      baseImg.src = vis.url;
      overlayImg.style.display = "none";
      overlayImg.style.opacity = "0";
      opacityBar.style.display = "none";
    }
  }

  tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => applyVisualMode(btn.dataset.visKey));
  });

  opacitySlider.addEventListener("input", () => {
    const pct = Number(opacitySlider.value);
    overlayImg.style.opacity = String(pct / 100);
    opacityVal.textContent = `${pct}%`;
  });

  applyVisualMode(defaultOverlayKey);

  // 绑定人工复核结论更新
  container.querySelectorAll("[data-review-val]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const nextStatus = btn.dataset.reviewVal;
      try {
        const res = await fetch(`/api/v1/history/${encodeURIComponent(report.id)}/review`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ review_status: nextStatus }),
        });
        if (!res.ok) throw new Error("更新复核结论失败");
        report.review_status = nextStatus;
        container.querySelectorAll("[data-review-val]").forEach((b) => {
          b.classList.toggle("active", b.dataset.reviewVal === nextStatus);
        });
        showToast(`复核状态已更新为「${REVIEW_LABELS[nextStatus].text}」`);
        if (options.onReviewUpdated) options.onReviewUpdated(report);
        loadHealth();
      } catch (err) {
        showToast(err.message);
      }
    });
  });
}

// =========================================================================
// VIEW 1: 单图深度检测
// =========================================================================
function initSingleUpload() {
  const dropzone = document.getElementById("singleDropzone");
  const fileInput = document.getElementById("singleFileInput");
  const resetBtn = document.getElementById("btnResetSingle");
  const exportBtn = document.getElementById("btnExportSingleJson");

  dropzone.addEventListener("click", () => {
    if (document.getElementById("singleScanStage").style.display === "none") {
      fileInput.click();
    }
  });

  ["dragenter", "dragover"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.remove("drag-over");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) runSingleDetection(file);
  });

  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    if (file) runSingleDetection(file);
    fileInput.value = "";
  });

  resetBtn.addEventListener("click", () => {
    state.currentSingleReport = null;
    document.getElementById("singleDropzone").style.display = "block";
    document.getElementById("singleDropIdle").style.display = "flex";
    document.getElementById("singleScanStage").style.display = "none";
    document.getElementById("singleReportContainer").style.display = "none";
    resetBtn.style.display = "none";
    exportBtn.style.display = "none";
  });

  exportBtn.addEventListener("click", () => {
    if (!state.currentSingleReport) return;
    downloadJsonFile(state.currentSingleReport, `verisight_${state.currentSingleReport.id}.json`);
  });
}

async function runSingleDetection(file) {
  const idle = document.getElementById("singleDropIdle");
  const scanStage = document.getElementById("singleScanStage");
  const previewImg = document.getElementById("scanPreviewImg");
  const reportContainer = document.getElementById("singleReportContainer");
  const dropzone = document.getElementById("singleDropzone");

  const previewUrl = URL.createObjectURL(file);
  previewImg.src = previewUrl;
  dropzone.style.display = "block";
  idle.style.display = "none";
  scanStage.style.display = "flex";
  reportContainer.style.display = "none";

  try {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch("/api/v1/detect", { method: "POST", body: fd });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `HTTP ${res.status}`);
    }
    const report = await res.json();
    state.currentSingleReport = report;

    dropzone.style.display = "none";
    reportContainer.style.display = "flex";
    document.getElementById("btnResetSingle").style.display = "inline-flex";
    document.getElementById("btnExportSingleJson").style.display = "inline-flex";

    renderReportInto(reportContainer, report);
    showToast(`检测完成：${report.filename}（综合风险 ${report.risk_score}）`);
    loadHealth();
    loadEngines();
  } catch (err) {
    idle.style.display = "flex";
    scanStage.style.display = "none";
    showToast(`检测失败：${err.message}`);
  } finally {
    URL.revokeObjectURL(previewUrl);
  }
}

// =========================================================================
// VIEW 2: 批量队列检测
// =========================================================================
function initBatchUpload() {
  const dropzone = document.getElementById("batchDropzone");
  const fileInput = document.getElementById("batchFileInput");

  dropzone.addEventListener("click", () => fileInput.click());

  ["dragenter", "dragover"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.remove("drag-over");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const files = Array.from(e.dataTransfer?.files || []);
    if (files.length) submitBatch(files);
  });

  fileInput.addEventListener("change", () => {
    const files = Array.from(fileInput.files || []);
    if (files.length) submitBatch(files);
    fileInput.value = "";
  });

  document.getElementById("btnExportBatchCsv").addEventListener("click", () => {
    if (!state.currentBatchId) return;
    window.open(`/api/v1/batch/${encodeURIComponent(state.currentBatchId)}/export?format=csv`, "_blank");
  });

  document.getElementById("btnExportBatchJson").addEventListener("click", () => {
    if (!state.currentBatchId) return;
    window.open(`/api/v1/batch/${encodeURIComponent(state.currentBatchId)}/export?format=json`, "_blank");
  });
}

async function submitBatch(files) {
  if (state.batchPollTimer) {
    clearInterval(state.batchPollTimer);
    state.batchPollTimer = null;
  }

  const fd = new FormData();
  files.forEach((f) => fd.append("files", f));

  try {
    const res = await fetch("/api/v1/batch", { method: "POST", body: fd });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `HTTP ${res.status}`);
    }
    const job = await res.json();
    state.currentBatchId = job.id;
    document.getElementById("batchWorkspace").style.display = "block";
    document.getElementById("batchExportActions").style.display = "flex";
    renderBatchJob(job);
    showToast(`已提交批量任务（共 ${job.total_count} 张图像）`);

    state.batchPollTimer = setInterval(pollBatchStatus, 900);
  } catch (err) {
    showToast(`批量提交失败：${err.message}`);
  }
}

async function pollBatchStatus() {
  if (!state.currentBatchId) return;
  try {
    const res = await fetch(`/api/v1/batch/${encodeURIComponent(state.currentBatchId)}`);
    if (!res.ok) return;
    const job = await res.json();
    renderBatchJob(job);
    if (job.status === "completed" || job.status === "failed") {
      clearInterval(state.batchPollTimer);
      state.batchPollTimer = null;
      showToast(`批量任务处理完成：共 ${job.completed_count} 成功，${job.failed_count} 失败`);
      loadHealth();
    }
  } catch (err) {
    console.warn("Poll batch error:", err);
  }
}

function renderBatchJob(job) {
  const done = (job.completed_count || 0) + (job.failed_count || 0);
  const pct = job.progress_percent ?? Math.round((done / Math.max(job.total_count, 1)) * 100);

  document.getElementById("batchJobIdLabel").textContent = `BATCH · ${job.id}`;
  document.getElementById("batchStatusHeadline").textContent =
    job.status === "completed"
      ? "全部图像检测已完成"
      : job.status === "failed"
      ? "批次任务执行失败"
      : `异步队列处理中（已完成 ${done} / ${job.total_count}）`;
  document.getElementById("batchProgressPct").textContent = `${pct}%`;
  document.getElementById("batchProgressBar").style.width = `${pct}%`;

  document.getElementById("kpiBatchProgress").textContent = `${done} / ${job.total_count}`;
  document.getElementById("kpiBatchHigh").textContent = job.high_risk_count || 0;
  document.getElementById("kpiBatchMedium").textContent = job.medium_risk_count || 0;
  document.getElementById("kpiBatchLow").textContent = job.low_risk_count || 0;
  document.getElementById("kpiBatchWatermark").textContent = job.watermark_count || 0;

  const list = document.getElementById("batchResultList");
  list.innerHTML = (job.items || [])
    .map((item) => {
      const thumbHtml = item.thumbnail_url
        ? `<img class="row-thumb" src="${escapeHtml(item.thumbnail_url)}" alt="" />`
        : `<div class="row-thumb-placeholder mono">#${item.index + 1}</div>`;

      let statusBadge = `<span class="status-pill pill-neutral">排队中</span>`;
      if (item.status === "processing") statusBadge = `<span class="status-pill pill-violet">检测中...</span>`;
      else if (item.status === "completed")
        statusBadge = `<span class="status-pill ${riskPillClass(item.risk_level)}">${escapeHtml(item.risk_label)}</span>`;
      else if (item.status === "failed") statusBadge = `<span class="status-pill pill-high">失败</span>`;

      const hasProv = item.has_watermark || item.has_c2pa || item.has_aigc_metadata;
      const provBadge = hasProv
        ? `<span class="status-pill pill-violet">含水印/凭证</span>`
        : `<span class="status-pill pill-neutral">无水印标识</span>`;

      const scoreText =
        item.risk_score !== null && item.risk_score !== undefined
          ? `<span class="row-score mono" style="color:${riskStrokeColor(item.risk_level)}">${Number(item.risk_score).toFixed(1)}</span>`
          : `<span class="mono" style="color:var(--text-muted)">--</span>`;

      return `
        <div class="result-row" ${item.record_id ? `data-open-record="${escapeHtml(item.record_id)}"` : ""}>
          ${thumbHtml}
          <div class="row-main">
            <div class="row-filename">${escapeHtml(item.filename)}</div>
            <div class="row-meta">${
              item.error
                ? escapeHtml(item.error)
                : item.watermark_summary
                ? escapeHtml(item.watermark_summary)
                : item.status === "processing"
                ? "正在 GPU/CPU 引擎流水线推理..."
                : "等待调度"
            }</div>
          </div>
          <div>${scoreText}</div>
          <div>${statusBadge}</div>
          <div>${item.status === "completed" ? provBadge : ""}</div>
          <div class="row-actions mono" style="font-size:12px;color:var(--text-secondary);">
            ${item.elapsed_ms ? `${Math.round(item.elapsed_ms)}ms` : ""}
            ${item.record_id ? `<span class="text-violet">详情 →</span>` : ""}
          </div>
        </div>
      `;
    })
    .join("");

  list.querySelectorAll("[data-open-record]").forEach((row) => {
    row.addEventListener("click", () => openReportDrawer(row.dataset.openRecord));
  });
}

// =========================================================================
// VIEW 3: 历史记录与人工复核
// =========================================================================
function initHistoryFilters() {
  const reload = () => loadHistory();
  document.getElementById("filterRisk").addEventListener("change", reload);
  document.getElementById("filterWatermark").addEventListener("change", reload);
  document.getElementById("filterReview").addEventListener("change", reload);
  document.getElementById("btnRefreshHistory").addEventListener("click", reload);
  document.getElementById("filterSearch").addEventListener("input", () => {
    clearTimeout(state.searchTimer);
    state.searchTimer = setTimeout(loadHistory, 260);
  });
}

async function loadHistory() {
  try {
    const [statsRes, histRes] = await Promise.all([
      fetch("/api/v1/stats"),
      fetch(buildHistoryQuery()),
    ]);

    if (statsRes.ok) {
      const st = await statsRes.json();
      document.getElementById("statTotal").textContent = st.total ?? 0;
      document.getElementById("statHigh").textContent = st.high_risk ?? 0;
      document.getElementById("statProvenance").textContent = st.with_provenance ?? 0;
      document.getElementById("statPending").textContent = st.pending_review ?? 0;
      document.getElementById("navHistoryCount").textContent = st.total ?? 0;
    }

    if (!histRes.ok) return;
    const data = await histRes.json();
    renderHistoryList(data.items || []);
  } catch (err) {
    showToast(`加载历史记录失败：${err.message}`);
  }
}

function buildHistoryQuery() {
  const params = new URLSearchParams();
  const risk = document.getElementById("filterRisk").value;
  const wm = document.getElementById("filterWatermark").value;
  const rev = document.getElementById("filterReview").value;
  const q = document.getElementById("filterSearch").value.trim();

  if (risk !== "all") params.set("risk_level", risk);
  if (wm !== "all") params.set("has_watermark", wm);
  if (rev !== "all") params.set("review_status", rev);
  if (q) params.set("search", q);
  params.set("limit", "60");
  return `/api/v1/history?${params.toString()}`;
}

function renderHistoryList(items) {
  const list = document.getElementById("historyList");
  const empty = document.getElementById("historyEmpty");

  if (!items.length) {
    list.innerHTML = "";
    empty.style.display = "block";
    return;
  }

  empty.style.display = "none";
  list.innerHTML = items
    .map((item) => {
      const rev = REVIEW_LABELS[item.review_status] || REVIEW_LABELS.pending;
      const provTag = item.has_any_provenance
        ? `<span class="status-pill pill-violet">含水印/凭证</span>`
        : `<span class="status-pill pill-neutral">无水印标识</span>`;

      return `
        <div class="result-row" data-hist-id="${escapeHtml(item.id)}">
          <img class="row-thumb" src="${escapeHtml(item.thumbnail_url)}" alt="" loading="lazy" />
          <div class="row-main">
            <div class="row-filename">${escapeHtml(item.filename)}</div>
            <div class="row-meta mono">
              ${formatTime(item.created_at)} · ${item.width}×${item.height} · ${Math.round(item.elapsed_ms)}ms
            </div>
          </div>
          <div>
            <span class="row-score mono" style="color:${riskStrokeColor(item.risk_level)}">${Number(item.risk_score).toFixed(1)}</span>
          </div>
          <div>
            <span class="status-pill ${riskPillClass(item.risk_level)}">${escapeHtml(item.risk_label)}</span>
          </div>
          <div>${provTag}</div>
          <div class="row-actions">
            <span class="status-pill ${rev.pill}">${rev.text}</span>
            <button class="btn btn-danger-ghost btn-sm" data-delete-id="${escapeHtml(item.id)}" title="删除记录">删除</button>
          </div>
        </div>
      `;
    })
    .join("");

  list.querySelectorAll("[data-hist-id]").forEach((row) => {
    row.addEventListener("click", (e) => {
      if (e.target.closest("[data-delete-id]")) return;
      openReportDrawer(row.dataset.histId);
    });
  });

  list.querySelectorAll("[data-delete-id]").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      const id = btn.dataset.deleteId;
      if (!confirm("确定永久删除该条检测记录及其热力图/缩略图文件吗？")) return;
      try {
        const res = await fetch(`/api/v1/history/${encodeURIComponent(id)}`, { method: "DELETE" });
        if (!res.ok) throw new Error("删除失败");
        showToast("已删除该检测记录");
        loadHistory();
      } catch (err) {
        showToast(err.message);
      }
    });
  });
}

// =========================================================================
// 侧滑完整诊断报告抽屉
// =========================================================================
function initDrawer() {
  const backdrop = document.getElementById("reportDrawerBackdrop");
  const closeBtn = document.getElementById("btnCloseDrawer");
  const exportBtn = document.getElementById("btnDrawerExportJson");

  const close = () => backdrop.classList.remove("open");
  closeBtn.addEventListener("click", close);
  backdrop.addEventListener("click", (e) => {
    if (e.target === backdrop) close();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") close();
  });

  exportBtn.addEventListener("click", () => {
    if (!state.drawerReport) return;
    downloadJsonFile(state.drawerReport, `verisight_${state.drawerReport.id}.json`);
  });
}

async function openReportDrawer(recordId) {
  const backdrop = document.getElementById("reportDrawerBackdrop");
  const body = document.getElementById("drawerBody");
  document.getElementById("drawerRecordId").textContent = `RECORD · ${recordId}`;
  document.getElementById("drawerFilename").textContent = "加载报告中...";
  body.innerHTML = `<div style="padding:48px;text-align:center;color:var(--text-secondary);">正在读取完整诊断报告...</div>`;
  backdrop.classList.add("open");

  try {
    const res = await fetch(`/api/v1/history/${encodeURIComponent(recordId)}`);
    if (!res.ok) throw new Error("记录不存在");
    const report = await res.json();
    state.drawerReport = report;
    document.getElementById("drawerFilename").textContent = report.filename || recordId;
    body.innerHTML = `<div class="report-root" id="drawerReportInner"></div>`;
    renderReportInto(document.getElementById("drawerReportInner"), report, {
      onReviewUpdated: () => {
        if (state.currentView === "history") loadHistory();
      },
    });
  } catch (err) {
    body.innerHTML = `<div style="padding:48px;text-align:center;color:var(--rose-text);">加载失败：${escapeHtml(err.message)}</div>`;
  }
}

// =========================================================================
// 初始化启动
// =========================================================================
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  document.getElementById("btnRefreshEngines").addEventListener("click", () => {
    loadEngines();
    loadHealth();
    showToast("已刷新全部检测引擎状态");
  });

  initSingleUpload();
  initBatchUpload();
  initHistoryFilters();
  initDrawer();

  loadHealth();
  loadEngines();
  // 每 8 秒静默刷新 GPU/引擎预热状态，便于刚启动时看到 GPU 模型从 loading -> ready
  setInterval(() => {
    loadHealth();
    loadEngines();
  }, 8000);
});
