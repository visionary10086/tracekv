/* TraceKV — Liquid Glass Frontend Controller */

(() => {
  "use strict";

  const PAGE = document.body?.dataset?.page || "monitor";

  const MAX_CHART_SAMPLES = 80;
  const MAX_TIMELINE_ROWS = 30;
  const MAX_CACHE_ENTRIES = 12;
  const MAX_DRAWER_ISSUES = 4;

  const state = {
    runs: [],
    comparisons: [],
    optimizations: [],
    preset: null,
    resumableOpt: null,
    selectedRunId: "",
    selectedComparisonId: "",
    selectedOptimizationId: "",
    activeJob: null,
    sseLiveRun: null,
    timelineCursor: null,
    timelineLoadedKey: "",
    trendData: null,
    trendPoints: [],
    trendHoverIndex: -1,
    trendSelectedRunId: "",
    monitorTimer: null,
    monitorRefresh: null,
    monitorTrendKey: null,
    monitorTrendAt: 0,
    monitorReportKey: null,
    monitorReportAt: 0,
    monitorOptionsKey: "",
    lastReportView: null,
    lastReportViewKey: "",
    reportKind: "run",
    cCompilerAvailable: true,
    userPickedTrendGroup: false,
    caches: {
      runHistory: new Map(),
      reportView: new Map(),
      drawer: new Map(),
      runArchive: new Map(),
      comparison: new Map(),
    },
    controllers: {
      report: null,
      trend: null,
      runArchive: null,
      comparison: null,
      runsList: null,
      timeline: null,
      monitorTick: null,
      drawer: null,
      expTrack: null,
      kvCapacity: null,
    },
    reqSeq: {
      report: 0,
      trend: 0,
      runArchive: 0,
      comparison: 0,
      runsList: 0,
      timeline: 0,
      monitorTick: 0,
      drawer: 0,
      expTrack: 0,
      kvCapacity: 0,
    },
    loopPacer: {
      queue: [],
      current: null,
      timer: null,
      subLoopTimer: null,
      subLoopIdx: 0,
      runKey: "",
      maxPct: 0,
      shownPct: 0,
      lastRound: 0,
      history: new Set(),
      cycleTimer: null,
    },
  };

  function getCachedEntry(map, key) {
    if (!map || !key || !map.has(key)) return null;
    const val = map.get(key);
    map.delete(key);
    map.set(key, val);
    return val;
  }

  function setCachedEntry(map, key, val, limit = MAX_CACHE_ENTRIES) {
    if (!map || !key) return;
    if (map.has(key)) map.delete(key);
    map.set(key, val);
    while (map.size > limit) {
      const oldestKey = map.keys().next().value;
      map.delete(oldestKey);
    }
  }

  function clearRunCaches() {
    state.caches.runHistory.clear();
    state.caches.reportView.clear();
    state.caches.drawer.clear();
    state.caches.runArchive.clear();
    state.caches.comparison.clear();
  }

  const ACTIVE_STATUSES = new Set([
    "running",
    "queued",
    "stopping",
    "pending",
    "external_running",
    "starting",
    "pausing",
  ]);

  function isActiveStatus(status) {
    return ACTIVE_STATUSES.has(String(status || "").toLowerCase());
  }

  function isCacheableStatus(status) {
    const s = String(status || "").toLowerCase();
    return Boolean(s) && !ACTIVE_STATUSES.has(s) && s !== "paused";
  }

  function beginAbortableRequest(key) {
    if (state.controllers[key]) {
      try {
        state.controllers[key].abort();
      } catch {
        // ignore
      }
    }
    const controller = new AbortController();
    state.controllers[key] = controller;
    const seq = (state.reqSeq[key] || 0) + 1;
    state.reqSeq[key] = seq;
    return {
      signal: controller.signal,
      seq,
      isStale: () => state.reqSeq[key] !== seq,
    };
  }

  function abortRequestKey(key) {
    state.reqSeq[key] = (state.reqSeq[key] || 0) + 1;
    if (state.controllers[key]) {
      try {
        state.controllers[key].abort();
      } catch {
        // ignore
      }
      state.controllers[key] = null;
    }
  }

  function isAbortError(err) {
    return err?.name === "AbortError";
  }

  // ---------- Safe DOM & Formatting Utilities ----------

  function qs(sel, root = document) {
    return root.querySelector(sel);
  }

  function qsa(sel, root = document) {
    return Array.from(root.querySelectorAll(sel));
  }

  function el(tag, attrs = {}, children = []) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined) continue;
      if (k === "class") node.className = v;
      else if (k === "text") node.textContent = String(v);
      else if (k.startsWith("on") && typeof v === "function") {
        node.addEventListener(k.slice(2).toLowerCase(), v);
      } else {
        node.setAttribute(k, String(v));
      }
    }
    const list = Array.isArray(children) ? children : [children];
    for (const child of list) {
      if (child === null || child === undefined) continue;
      if (typeof child === "string" || typeof child === "number") {
        node.appendChild(document.createTextNode(String(child)));
      } else {
        node.appendChild(child);
      }
    }
    return node;
  }

  function setText(selectorOrEl, value) {
    const target = typeof selectorOrEl === "string" ? qs(selectorOrEl) : selectorOrEl;
    if (target) target.textContent = value == null ? "--" : String(value);
  }

  function toFiniteNum(value) {
    if (value === null || value === undefined || typeof value === "boolean") return null;
    if (typeof value === "string" && value.trim() === "") return null;
    const num = Number(value);
    return Number.isFinite(num) ? num : null;
  }

  function fmtNum(value, digits = 1, unit = "", nullText = "--") {
    const num = toFiniteNum(value);
    if (num === null) return nullText;
    return `${num.toFixed(digits)}${unit ? " " + unit : ""}`;
  }

  function fmtCompactVal(value) {
    if (value === null || value === undefined) return "-";
    if (typeof value === "number" && Number.isFinite(value)) {
      return String(Number(value.toFixed(2)));
    }
    return String(value);
  }

  function fmtSignedPct(value, digits = 1, nullText = "--") {
    const num = toFiniteNum(value);
    if (num === null) return nullText;
    const sign = num > 0 ? "+" : "";
    return `${sign}${num.toFixed(digits)}%`;
  }

  function fmtRatioPct(value, digits = 1, nullText = "—") {
    const num = toFiniteNum(value);
    if (num === null) return nullText;
    return `${(num * 100).toFixed(digits)}%`;
  }

  function splitCsv(value) {
    return String(value || "")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
  }

  function withButtonBusy(btn, fn) {
    if (!btn) return fn();
    if (btn.dataset.busy === "1") return Promise.resolve();
    btn.dataset.busy = "1";
    const prevDisabled = btn.disabled;
    btn.disabled = true;
    return Promise.resolve()
      .then(fn)
      .finally(() => {
        delete btn.dataset.busy;
        btn.disabled = prevDisabled;
      });
  }

  const isGguf = (path) => /\.gguf$/i.test(path || "");

  const RUN_PHASE_LABELS = {
    queued: "排队中",
    starting_server: "初始化与加载模型",
    switching_policy: "切换策略与隔离缓存",
    warmup: "预热",
    attaching: "挂载 eBPF 探针",
    measuring: "实际推理测量",
    stopping: "停止采集与服务",
    analyzing: "结果分析",
    finished: "已完成",
    running: "执行中",
  };

  function runPhaseLabel(phase, fallback = "执行中") {
    if (!phase) return fallback;
    return RUN_PHASE_LABELS[phase] || phase;
  }

  function cacheLabel(cfg) {
    const c = cfg || {};
    if (isGguf(c.model_path) || c.backend === "llama_cpp") return "llama.cpp 原生缓存";
    const gpu = String(c.gpu_policy || "gpu_lru").replace(/_/g, "-").toUpperCase();
    const tier = c.policy || c.strategy_id || "gpu_only";
    if (tier === "gpu_only") return gpu;
    const tierLabel = c.strategy_name || (String(tier).startsWith("cpu_") ? String(tier).replace(/_/g, "-").toUpperCase() : tier);
    return `${gpu} + ${tierLabel}`;
  }

  function fmtIdTimePart(id, sliceLen = 12) {
    const str = String(id || "");
    const tMatch = str.match(/T(\d{2})(\d{2})(\d{2})Z/);
    return tMatch ? `${tMatch[1]}:${tMatch[2]}:${tMatch[3]}` : str.slice(0, sliceLen);
  }

  function fmtShortRunOption(run) {
    const cfg = run.config || {};
    const policy = cacheLabel(cfg);
    const timePart = fmtIdTimePart(run.run_id, 12);
    const st =
      run.status === "completed"
        ? "完成"
        : run.status === "running"
        ? "运行中"
        : run.status === "failed"
        ? "失败"
        : run.status || "-";
    return `${policy} · ${timePart} (${st})`;
  }

  function fmtShortCompOption(comp) {
    const timePart = fmtIdTimePart(comp.comparison_id, 14);
    const reps = comp.repetitions ?? comp.config?.repetitions ?? "-";
    return `对照 ${timePart} · ${reps}轮 (${comp.status || "-"})`;
  }

  function showToast(id, msgOrNodes, durationMs = 5000) {
    const box = qs(id);
    if (!box) return;
    if (typeof msgOrNodes === "string") box.textContent = msgOrNodes;
    else box.replaceChildren(...(Array.isArray(msgOrNodes) ? msgOrNodes : [msgOrNodes]));
    box.hidden = false;
    if (durationMs > 0) {
      window.clearTimeout(box._timer);
      box._timer = window.setTimeout(() => {
        box.hidden = true;
      }, durationMs);
    }
  }

  async function apiJson(url, options = {}) {
    const headers = { ...(options.headers || {}) };
    if (options.body && !headers["Content-Type"]) {
      headers["Content-Type"] = "application/json";
    }
    const res = await fetch(url, { ...options, headers });
    const raw = await res.text();
    let payload = null;
    try {
      payload = raw ? JSON.parse(raw) : {};
    } catch {
      payload = { detail: raw };
    }
    if (!res.ok) {
      let msg = `HTTP ${res.status}`;
      const d = payload?.detail ?? payload?.message;
      if (typeof d === "string" && d) msg = d;
      else if (Array.isArray(d)) {
        msg = d
          .map((item) =>
            typeof item === "string"
              ? item
              : `${Array.isArray(item?.loc) ? item.loc[item.loc.length - 1] : "字段"}: ${item?.msg || JSON.stringify(item)}`
          )
          .join("；");
      } else if (d && typeof d === "object") {
        msg = JSON.stringify(d);
      }
      throw new Error(msg);
    }
    return payload;
  }

  function mapPresetLabel(mode) {
    if (mode === "fixed_comparison") return "固定多次对照";
    if (mode === "long_auto_loop") return "长时间自动优化";
    return "单次优化";
  }

  function summarizePreset(preset) {
    if (!preset) return "等待加载预设";
    const rc = preset.run_config || {};
    const cc = preset.comparison_config || {};
    const opt = preset.optimization_options || {};
    if (isGguf(rc.model_path)) return rc.model_path.split("/").pop() + " · llama.cpp · " + rc.requests + " req";
    if (preset.mode === "long_auto_loop") {
      const scope = opt.gpu_policies?.length && !opt.policies?.length ? "GPU 算法对照" :
        opt.strategy === "adaptive_multi" ? "监测选型" : opt.strategy || "adaptive_lru";
      const liveTag = opt.live !== false ? "常驻复用" : "冷启动";
      const modeTag = opt.decision_mode === "conservative" ? "保守模式" : "主动探索";
      return `${scope} · ${liveTag} · ${modeTag} · ${cacheLabel(rc)} · 最多 ${opt.max_rounds || 3} 轮 · ${rc.requests || 6} req`;
    }
    if (preset.mode === "fixed_comparison") {
      const policies = Array.isArray(cc.policies) ? cc.policies.join("/") : rc.policy || "-";
      const reps = cc.repetitions || 3;
      return `${rc.gpu_policy || "gpu_lru"} · ${policies} · ${reps} 轮对照 · ${rc.requests || 6} req · ${rc.trace_profile || "sampling"}`;
    }
    return `${cacheLabel(rc)} · ${rc.requests || 6} req · 并发 ${rc.concurrency || 1} · KV ${rc.gpu_kv_blocks || 64}/${rc.cpu_kv_blocks ?? 0} · ${rc.trace_profile || "sampling"}`;
  }

  const DECISION_META = {
    adopt_candidate: { label: "已采纳更优配置", pillClass: "pill-ok", kind: "accept" },
    provisional_adopt: { label: "探索暂优", pillClass: "pill-teal", kind: "accept" },
    baseline_verified_best: { label: "当前基线表现最佳 · 已验证", pillClass: "pill-info", kind: "keep" },
    no_significant_gain: { label: "暂无显著收益 · 已对照", pillClass: "pill-indigo", kind: "keep" },
    insufficient_evidence_uncompared: { label: "证据不足 · 尚未完成对照", pillClass: "pill-warn", kind: "insufficient" },
    single_run_slo_violation: { label: "SLO 越限，需调整配置", pillClass: "pill-alert", kind: "regression" },
    single_run_observed: { label: "单次观测完成（未进行策略对照）", pillClass: "pill-info", kind: "keep" },
    output_mismatch: { label: "输出不一致 · 拒绝候选", pillClass: "pill-alert", kind: "regression" },
    run_incomplete: { label: "运行未完成", pillClass: "pill-warn", kind: "insufficient" },
    running: { label: "运行中", pillClass: "pill-running", kind: "running" },
  };

  function classifyDecision(code) {
    const c = String(code || "").toLowerCase();
    if (DECISION_META[c]) return DECISION_META[c].kind;
    if (["adopt_candidate", "provisional_adopt", "accept", "improved", "ok", "completed", "passed"].includes(c)) return "accept";
    if (["reject_candidate", "output_mismatch", "reject", "regression", "regressed", "failed", "error"].includes(c)) return "regression";
    if (["run_incomplete", "insufficient_evidence_uncompared", "insufficient_data", "incomparable", "requires_repeated_comparison", "defer_for_cpu_contention", "warn", "warning"].includes(c)) return "insufficient";
    if (["baseline_verified_best", "no_significant_gain", "keep_baseline", "keep", "unchanged"].includes(c)) return "keep";
    if (c === "running") return "running";
    return "";
  }

  function toneForDecision(code) {
    const c = String(code || "").toLowerCase();
    if (DECISION_META[c]) return DECISION_META[c].pillClass;
    const kind = classifyDecision(c);
    if (kind === "accept" || kind === "keep") return "pill-ok";
    if (kind === "regression") return "pill-alert";
    if (kind === "insufficient") return "pill-warn";
    if (kind === "running") return "pill-running";
    return "";
  }

  function decisionBadgeMeta(code, fallbackLabel = "") {
    const c = String(code || "").toLowerCase();
    const meta = DECISION_META[c];
    if (meta) {
      return {
        code: c,
        label: fallbackLabel || meta.label,
        defaultLabel: meta.label,
        pillClass: meta.pillClass,
        kind: meta.kind,
      };
    }
    return {
      code: c,
      label: fallbackLabel || (code ? String(code) : "--"),
      defaultLabel: code ? String(code) : "--",
      pillClass: toneForDecision(c),
      kind: classifyDecision(c),
    };
  }

  function decisionLabel(code, fallbackLabel = "") {
    return decisionBadgeMeta(code, fallbackLabel).label;
  }

  function applyDecisionBadge(selectorOrEl, code, fallbackLabel = "") {
    const target = typeof selectorOrEl === "string" ? qs(selectorOrEl) : selectorOrEl;
    if (!target) return null;
    const meta = decisionBadgeMeta(code, fallbackLabel);
    if (target.dataset) target.dataset.decision = meta.code || "";
    const badge = el("span", {
      class: `pill pill-decision ${meta.pillClass}`.trim(),
      text: meta.label,
    });
    if (typeof target.replaceChildren === "function") {
      target.replaceChildren(badge);
    } else {
      target.textContent = meta.label;
    }
    return meta;
  }

  function fmtDurationSec(value, nullText = "--") {
    const n = toFiniteNum(value);
    if (n === null) return nullText;
    if (n > 0 && n < 0.1) {
      const ms = n * 1000;
      if (ms < 0.1) return "<0.1ms";
      if (ms < 10) return `${ms.toFixed(1)}ms`;
      return `${Math.round(ms)}ms`;
    }
    if (n >= 100) return `${n.toFixed(0)}s`;
    return `${n.toFixed(1)}s`;
  }

  function hasValidTimingSummary(timing) {
    const t = normalizeTimingSummary(timing);
    return Boolean(
      t && (t.hasAnyTiming || t.reusedRuns !== null || t.coldStartRuns !== null || t.reusedServer !== null)
    );
  }

  function normalizeTimingSummary(timing) {
    if (!timing || typeof timing !== "object") return null;
    const isOpt = (
      timing.total_server_startup_seconds !== undefined ||
      timing.total_policy_switch_seconds !== undefined ||
      timing.total_measurement_seconds !== undefined ||
      timing.reused_server_runs !== undefined ||
      timing.cold_start_runs !== undefined
    );
    const startup = toFiniteNum(isOpt ? timing.total_server_startup_seconds : timing.server_startup_seconds);
    const switchSec = toFiniteNum(isOpt ? timing.total_policy_switch_seconds : timing.policy_switch_seconds);
    const warmup = toFiniteNum(isOpt ? timing.total_warmup_seconds : timing.warmup_seconds);
    const measurement = toFiniteNum(isOpt ? timing.total_measurement_seconds : timing.measurement_seconds);
    const analysis = toFiniteNum(isOpt ? timing.total_analysis_seconds : timing.analysis_seconds);
    const reusedServer = typeof timing.reused_server === "boolean" ? timing.reused_server : null;
    const reusedRuns = toFiniteNum(timing.reused_server_runs);
    const coldStartRuns = toFiniteNum(timing.cold_start_runs);
    const hasAnyTiming = [startup, switchSec, warmup, measurement, analysis].some((v) => v !== null);
    return {
      isOptimization: isOpt,
      startup,
      switchSec,
      warmup,
      measurement,
      analysis,
      reusedServer,
      reusedRuns,
      coldStartRuns,
      hasAnyTiming,
    };
  }

  function reuseBadgeInfo(timing, reusedOverride = null) {
    const t = normalizeTimingSummary(timing);
    if (t && (t.reusedRuns !== null || t.coldStartRuns !== null)) {
      const reused = t.reusedRuns ?? 0;
      const cold = t.coldStartRuns ?? 0;
      if (reused > 0) {
        return {
          text: cold > 0 ? `常驻复用 ${reused} 次 · 冷启动 ${cold} 次` : `常驻复用 · 免重载 (${reused} 次)`,
          pillClass: "pill-ok",
        };
      }
      if (cold > 0) {
        return { text: `冷启动加载 (${cold} 次)`, pillClass: "pill-neutral" };
      }
    }
    const flag = typeof reusedOverride === "boolean" ? reusedOverride : t?.reusedServer;
    if (flag === true) return { text: "常驻复用 · 免重载", pillClass: "pill-ok" };
    if (flag === false) return { text: "冷启动加载", pillClass: "pill-neutral" };
    return null;
  }

  function renderReuseBadge(selectorOrEl, timing, reusedOverride = null) {
    const node = typeof selectorOrEl === "string" ? qs(selectorOrEl) : selectorOrEl;
    if (!node) return;
    const info = reuseBadgeInfo(timing, reusedOverride);
    const sig = info ? `${info.pillClass}|${info.text}` : "";
    if (node.dataset && node.dataset.reuseSig === sig && node.hidden === !info) return;
    if (node.dataset) node.dataset.reuseSig = sig;
    if (!info) {
      node.hidden = true;
      return;
    }
    node.hidden = false;
    node.className = `pill ${info.pillClass}`;
    node.textContent = info.text;
  }

  function renderTimingSummary(selectorOrEl, timing, opts = {}) {
    const container = typeof selectorOrEl === "string" ? qs(selectorOrEl) : selectorOrEl;
    if (!container) return;
    const t = normalizeTimingSummary(timing);
    const reuse = reuseBadgeInfo(timing, opts.reusedServer ?? null);
    if (!t || (!t.hasAnyTiming && !reuse)) {
      if (container.dataset && container.dataset.timingSig === "" && container.hidden === true) return;
      if (container.dataset) container.dataset.timingSig = "";
      container.hidden = true;
      container.replaceChildren?.();
      return;
    }
    const sig = JSON.stringify([
      opts.title || "阶段耗时拆解",
      opts.phase || "",
      reuse ? `${reuse.pillClass}|${reuse.text}` : "",
      t.startup,
      t.switchSec,
      t.warmup,
      t.measurement,
      t.analysis,
    ]);
    if (container.dataset && container.dataset.timingSig === sig && container.hidden === false) {
      return;
    }
    if (container.dataset) container.dataset.timingSig = sig;
    container.hidden = false;
    const segments = [
      { key: "startup", label: "模型初始化", val: t.startup, cls: "timing-seg-startup" },
      { key: "switch", label: "策略切换", val: t.switchSec, cls: "timing-seg-switch" },
      { key: "warmup", label: "预热", val: t.warmup, cls: "timing-seg-warmup" },
      { key: "measure", label: "实际推理测量", val: t.measurement, cls: "timing-seg-measure" },
      { key: "analysis", label: "结果分析", val: t.analysis, cls: "timing-seg-analysis" },
    ];
    const total = segments.reduce((acc, s) => acc + (s.val !== null && s.val > 0 ? s.val : 0), 0);

    const headerLeft = [
      el("span", { class: "timing-title", text: opts.title || "阶段耗时拆解" }),
      reuse ? el("span", { class: `pill ${reuse.pillClass}`, text: reuse.text }) : null,
      opts.phase ? el("span", { class: "pill pill-running", text: runPhaseLabel(opts.phase) }) : null,
    ].filter(Boolean);
    const headerRight = total > 0
      ? el("span", { class: "text-xs text-muted mono", text: `合计 ${fmtDurationSec(total)}` })
      : null;

    const barChildren = total > 0
      ? segments
          .filter((s) => s.val !== null && s.val > 0)
          .map((s) => {
            const pct = Math.max(2, (s.val / total) * 100);
            const segEl = el("span", {
              class: `timing-seg ${s.cls}`,
              title: `${s.label}: ${fmtDurationSec(s.val)}`,
            });
            if (segEl.style) segEl.style.width = `${pct.toFixed(1)}%`;
            return segEl;
          })
      : [];

    const legendItems = segments.map((s) =>
      el("span", { class: "timing-legend-item" }, [
        el("span", { class: `timing-dot ${s.cls}` }),
        el("span", { text: `${s.label} ` }),
        el("strong", { class: "mono", text: fmtDurationSec(s.val) }),
      ])
    );

    const children = [
      el("div", { class: "timing-head flex-between flex-wrap" }, [
        el("div", { class: "flex-row gap-sm" }, headerLeft),
        headerRight,
      ]),
      barChildren.length ? el("div", { class: "timing-bar", role: "img", "aria-label": "阶段耗时占比条" }, barChildren) : null,
      el("div", { class: "timing-legend" }, legendItems),
    ].filter(Boolean);

    container.replaceChildren(...children);
  }

  function renderOfflineReplays(replays) {
    if (!Array.isArray(replays) || !replays.length) return [];
    const cards = [];
    for (const rep of replays) {
      if (!rep || typeof rep !== "object") continue;
      const metaParts = [
        rep.source_run_id ? `源运行 ${rep.source_run_id}` : null,
        `轨迹来源 ${rep.trace_source || "--"}`,
        rep.status ? `状态 ${rep.status}` : null,
        `回放耗时 ${fmtNum(rep.elapsed_ms, 1, "ms")}`,
        rep.total_accesses != null ? `访问 ${fmtNum(rep.total_accesses, 0)} 次` : null,
        rep.unique_blocks != null ? `唯一块 ${fmtNum(rep.unique_blocks, 0)}` : null,
      ].filter(Boolean);

      const fmtRecList = (val) => (Array.isArray(val) ? val.filter(Boolean).join(", ") : (val ? String(val) : ""));
      const recGpu = fmtRecList(rep.recommended_gpu);
      const recCpu = fmtRecList(rep.recommended_cpu);
      const recParts = [
        recGpu ? `推荐 GPU: ${recGpu}` : null,
        recCpu ? `推荐 CPU: ${recCpu}` : null,
      ].filter(Boolean);

      const fmtReplayHit = (item) => {
        if (!item) return "--";
        if (item.hit_rate != null) {
          const v = toFiniteNum(item.hit_rate);
          if (v === null) return "--";
          return v <= 1 ? fmtRatioPct(v, 1, "--") : `${v.toFixed(1)}%`;
        }
        if (item.hit_rate_pct != null) return fmtNum(item.hit_rate_pct, 1, "%");
        return "--";
      };
      const fmtReplayDelta = (item) => {
        if (!item) return "--";
        const raw = toFiniteNum(item.hit_rate_delta_vs_incumbent ?? item.hit_rate_delta_pct);
        if (raw === null) return "--";
        const useRatioScale = item.hit_rate_delta_vs_incumbent != null && item.hit_rate != null && toFiniteNum(item.hit_rate) <= 1 && Math.abs(raw) <= 1;
        return fmtSignedPct(useRatioScale ? raw * 100 : raw, 1, "--");
      };

      const rows = [];
      for (const [tier, list] of [["GPU", rep.gpu_results], ["CPU", rep.cpu_results]]) {
        if (!Array.isArray(list)) continue;
        for (const item of list) {
          if (!item || typeof item !== "object") continue;
          const name = item.policy || item.gpu_policy || item.strategy || item.name || "--";
          const deltaVal = toFiniteNum(item.hit_rate_delta_vs_incumbent ?? item.hit_rate_delta_pct);
          const deltaClass = deltaVal === null ? "" : deltaVal > 0 ? "text-ok" : deltaVal < 0 ? "text-alert" : "";
          rows.push(
            el("tr", {}, [
              el("td", { text: tier }),
              el("td", { class: "mono", text: String(name) }),
              el("td", { class: "num mono", text: fmtReplayHit(item) }),
              el("td", { class: "num mono" }, [
                el("span", { class: deltaClass, text: fmtReplayDelta(item) }),
              ]),
              el("td", { class: "num mono", text: fmtNum(item.evicted_blocks ?? item.evictions, 0) }),
            ])
          );
        }
      }

      const limitations = Array.isArray(rep.limitations)
        ? rep.limitations.filter(Boolean).join("；")
        : typeof rep.limitations === "string"
        ? rep.limitations
        : "";

      const cardChildren = [
        el("div", { class: "flex-between flex-wrap mb-2" }, [
          el("strong", { text: "离线 KV 轨迹回放预筛" }),
          el("span", { class: "pill pill-info", text: "零推理预筛，最终以真实推理验证为准" }),
        ]),
        el("div", { class: "section-sub", text: metaParts.join(" · ") }),
        recParts.length ? el("div", { class: "text-xs text-strong mt-1", text: recParts.join(" · ") }) : null,
        rows.length
          ? el("div", { class: "scroll-x mt-2" }, [
              el("table", { class: "glass-table nowrap" }, [
                el("thead", {}, [
                  el("tr", {}, [
                    el("th", { scope: "col", text: "层级" }),
                    el("th", { scope: "col", text: "候选策略" }),
                    el("th", { scope: "col", class: "num", text: "模拟命中率" }),
                    el("th", { scope: "col", class: "num", text: "相对基线变化" }),
                    el("th", { scope: "col", class: "num", text: "淘汰块数" }),
                  ]),
                ]),
                el("tbody", {}, rows),
              ]),
            ])
          : el("div", { class: "section-sub mt-2", text: "暂无候选策略回放明细" }),
        limitations ? el("div", { class: "section-sub mt-2", text: `说明：${limitations}` }) : null,
      ].filter(Boolean);

      cards.push(el("div", { class: "glass-inset mb-3 offline-replay-card" }, cardChildren));
    }
    return cards;
  }

  function renderReportMetricsPanel(rv) {
    const basic = rv?.basic || {};
    const timing = normalizeTimingSummary(rv?.timing_summary);

    const badgesBox = qs("#rpt-metrics-badges");
    if (badgesBox) {
      const badges = [];
      if (rv?.decision_mode) {
        const isCons = rv.decision_mode === "conservative";
        badges.push(el("span", {
          class: `pill ${isCons ? "pill-neutral" : "pill-info"}`,
          text: isCons ? "保守运行模式" : "主动探索模式",
        }));
      }
      if (rv?.output_protection?.enforced) {
        badges.push(el("span", { class: "pill pill-ok", text: "模型输出保护已生效" }));
      }
      const reuse = reuseBadgeInfo(rv?.timing_summary);
      if (reuse) {
        badges.push(el("span", { class: `pill ${reuse.pillClass}`, text: reuse.text }));
      }
      badgesBox.replaceChildren(...badges);
    }

    const probeBadge = qs("#rpt-short-probe-badge");
    if (probeBadge) {
      const isShortProbe = basic.is_short_probe_like === true || basic.workload_category === "short_probe";
      probeBadge.hidden = !isShortProbe;
      if (isShortProbe) {
        probeBadge.textContent = "短输出探测负载（仅代表前缀缓存/TTFT，不代表正常对话 E2E）";
      }
    }

    const grid = qs("#rpt-metrics-grid");
    if (grid) {
      const items = [
        {
          label: "TTFT P50 / P95",
          val: `${fmtNum(basic.ttft_p50_ms, 1, "ms")} / ${fmtNum(basic.ttft_p95_ms, 1, "ms")}`,
          sub: "首字响应延迟",
        },
        {
          label: "E2E P50 / P95",
          val: `${fmtNum(basic.e2e_p50_ms, 1, "ms")} / ${fmtNum(basic.e2e_p95_ms, 1, "ms")}`,
          sub: "端到端请求延迟",
        },
        {
          label: "TPOT P50 / P95",
          val: `${fmtNum(basic.tpot_p50_ms, 1, "ms")} / ${fmtNum(basic.tpot_p95_ms, 1, "ms")}`,
          sub: "单 Token 生成延迟",
        },
        {
          label: "输出吞吐",
          val: fmtNum(basic.throughput_tok_s, 1, "tok/s"),
          sub: `请求吞吐 ${fmtNum(basic.throughput_req_s, 2, "req/s")}`,
        },
        {
          label: "平均输入 / 输出 Token",
          val: `${fmtNum(basic.avg_prompt_tokens, 1)} / ${fmtNum(basic.avg_completion_tokens, 1)}`,
          sub: basic.workload_category ? `负载类型 ${basic.workload_category}` : "平均上下文与生成长度",
        },
        {
          label: "输出完整率 / 一致率",
          val: `${fmtRatioPct(basic.output_completeness_rate, 1, "--")} / ${fmtRatioPct(basic.output_consistency_rate, 1, "--")}`,
          sub: "完整性与输出核对",
        },
        {
          label: "模型初始化 vs 实际推理",
          val: `${fmtDurationSec(timing?.startup)} / ${fmtDurationSec(timing?.measurement)}`,
          sub: `策略切换 ${fmtDurationSec(timing?.switchSec)}`,
        },
      ];
      grid.replaceChildren(
        ...items.map((item) =>
          el("div", { class: "metric-cell" }, [
            el("span", { class: "metric-cell-label", text: item.label }),
            el("span", { class: "metric-cell-val mono", text: item.val }),
            el("span", { class: "metric-cell-sub", text: item.sub }),
          ])
        )
      );
    }

    renderTimingSummary(qs("#rpt-timing-strip"), rv?.timing_summary);

    const compBox = qs("#rpt-comparison-summary");
    if (compBox) {
      const cs = rv?.comparison_summary;
      if (cs && typeof cs === "object") {
        compBox.hidden = false;
        const parts = [
          `已评估 ${fmtNum(cs.evaluated_rounds, 0)} 轮`,
          `有效对照 ${fmtNum(cs.valid_comparisons, 0)} 组`,
          `采纳 ${fmtNum(cs.accepted_rounds, 0)}`,
          `回退 ${fmtNum(cs.rollback_rounds, 0)}`,
          `证据不足 ${fmtNum(cs.inconclusive_rounds, 0)}`,
          `常驻复用 ${fmtNum(cs.reused_server_runs, 0)} 次`,
        ];
        compBox.textContent = `对照汇总：${parts.join(" · ")}`;
      } else {
        compBox.hidden = true;
      }
    }
  }

  function truncNote(text, limit = 16) {
    const s = String(text || "").trim();
    if (!s) return "";
    return s.length > limit ? `${s.slice(0, limit - 1)}…` : s;
  }

  // ---------- Unified Decision & Detail Drawer Rendering ----------

  function setKpiWithUnit(sel, val, digits = 1, unit = "") {
    const node = typeof sel === "string" ? qs(sel) : sel;
    if (!node) return;
    const n = toFiniteNum(val);
    if (n === null) {
      node.classList.add("is-empty");
      node.textContent = unit ? `-- ${unit}` : "--";
      return;
    }
    node.classList.remove("is-empty");
    const numText = n.toFixed(digits);
    if (!unit) {
      node.textContent = numText;
    } else {
      node.replaceChildren(
        document.createTextNode(numText),
        el("span", { class: "kpi-unit", text: unit })
      );
    }
  }

  function renderDecisionCard(container, record) {
    if (!container) return;
    if (!record) {
      container.replaceChildren(
        el("div", { class: "glass-inset", text: "暂无结构化决策记录。" })
      );
      return;
    }

    const concl = record.final_decision || {};
    const adviceActionLabels = {
      keep: "保持当前策略",
      switch_policy: "建议切换策略",
      increase_cpu_kv_blocks: "建议扩大 CPU KV 容量",
      decrease_cpu_kv_blocks: "建议收缩 CPU KV 容量",
      pause_offload: "建议暂停卸载",
    };
    const fallbackLabel = record.action ? (adviceActionLabels[record.action] || record.action) : null;
    const decMeta = decisionBadgeMeta(concl.decision || record.action, concl.label || fallbackLabel || "");
    const pillClass = decMeta.pillClass;
    const reasonSummary = formatReasonSummary(record.candidate_reasons) || (concl.summary ? record.reason : null);
    const strategyText = record.effective_params?.gpu_policy
      ? cacheLabel({ ...record, gpu_policy: record.effective_params.gpu_policy })
      : record.strategy_name || record.recommended_policy || record.strategy_id || record.policy || "--";

    const metaGrid = el("div", { class: "decision-meta" }, [
      el("div", { class: "decision-meta-item" }, [
        el("span", { class: "decision-meta-label", text: "决策判定" }),
        el("span", { class: "decision-meta-val", text: decMeta.label || "--" }),
      ]),
      el("div", { class: "decision-meta-item" }, [
        el("span", { class: "decision-meta-label", text: "推荐下一步" }),
        el("span", { class: "decision-meta-val", text: concl.next_action || record.next_action || record.apply_mode || "--" }),
      ]),
      el("div", { class: "decision-meta-item" }, [
        el("span", { class: "decision-meta-label", text: "候选策略" }),
        el("span", { class: "decision-meta-val", text: strategyText }),
      ]),
    ]);

    const summaryBox = el("div", { class: "glass-inset" }, [
      el("div", { class: "flex-row mb-2" }, [
        el("span", { class: `pill ${pillClass}`.trim(), text: decMeta.label || "结论" }),
        el("span", { class: "section-sub mono", text: record.run_id || record.comparison_id || record.recommendation_id || record.record_id || "" }),
      ]),
      el("div", { class: "text-sm", text: concl.summary || record.summary || record.reason || "--" }),
      reasonSummary
        ? el("div", { class: "section-sub mt-2", text: `原因依据：${reasonSummary}` })
        : null,
    ]);

    const blocks = [summaryBox, metaGrid];

    const diffs = Array.isArray(record.config_diff) && record.config_diff.length
      ? record.config_diff
      : record.config_patch && typeof record.config_patch === "object"
      ? Object.entries(record.config_patch).map(([k, v]) => ({
          field: k,
          label: k,
          baseline: record.current_config?.[k] ?? "-",
          current: v,
          changed: record.current_config ? record.current_config[k] !== v : true,
        }))
      : [];
    if (diffs.length) {
      const rows = diffs.map((d) =>
        el("tr", {}, [
          el("td", { text: d.label || d.field || "-" }),
          el("td", { class: "mono num", text: fmtCompactVal(d.baseline) }),
          el("td", { class: "mono num", text: fmtCompactVal(d.current) }),
          el("td", { text: d.changed ? "已调整" : "一致" }),
        ])
      );
      blocks.push(
        el("div", { class: "glass-inset" }, [
          el("div", { class: "field-label mb-2", text: "参数调整对照" }),
          el("table", { class: "glass-table" }, [
            el("thead", {}, el("tr", {}, [
              el("th", { text: "参数项" }),
              el("th", { class: "num", text: "基线" }),
              el("th", { class: "num", text: "当前" }),
              el("th", { text: "状态" }),
            ])),
            el("tbody", {}, rows),
          ]),
        ])
      );
    }

    const metrics = Array.isArray(record.metric_changes) ? record.metric_changes : [];
    if (metrics.length) {
      const hasVal = (v) => v !== null && v !== undefined && v !== "" && v !== "-";
      const hasAnyBaseline = metrics.some((m) => hasVal(m.baseline));
      const fmtCell = (v, unit) =>
        hasVal(v)
          ? el("td", { class: "mono num", text: `${fmtCompactVal(v)}${unit}` })
          : el("td", { class: "num cell-empty", text: "—" });
      const mRows = metrics.map((m) => {
        const pct = m.relative_change_pct;
        const unit = m.unit ? ` ${m.unit}` : "";
        const cells = [el("td", { text: m.label || m.metric || "-" })];
        if (hasAnyBaseline) cells.push(fmtCell(m.baseline, unit));
        cells.push(fmtCell(m.current, unit));
        if (hasAnyBaseline) {
          cells.push(
            pct != null
              ? el("td", { class: "mono num", text: fmtSignedPct(pct) })
              : el("td", { class: "num cell-empty", text: "—" })
          );
        }
        return el("tr", {}, cells);
      });
      const headCells = [el("th", { text: "指标" })];
      if (hasAnyBaseline) headCells.push(el("th", { class: "num", text: "对比基准" }));
      headCells.push(el("th", { class: "num", text: "当前数值" }));
      if (hasAnyBaseline) headCells.push(el("th", { class: "num", text: "变化幅度" }));
      blocks.push(
        el("div", { class: "glass-inset" }, [
          el("div", { class: "field-label mb-2", text: "指标变化明细" }),
          !hasAnyBaseline
            ? el("div", { class: "text-xs text-muted mb-2", text: "本次为单次运行，无对照基准" })
            : null,
          el("table", { class: "glass-table" }, [
            el("thead", {}, el("tr", {}, headCells)),
            el("tbody", {}, mRows),
          ]),
        ])
      );
    }

    container.replaceChildren(...blocks);
  }

  async function openRunDetailDrawer(drawerEl, runId, extraTrendItem = null, prevRunId = "") {
    if (!drawerEl || !runId) return;
    drawerEl.hidden = false;
    const req = beginAbortableRequest("drawer");
    const cacheKey = `${runId}|${prevRunId || ""}`;
    let rv = getCachedEntry(state.caches.drawer, cacheKey);

    if (!rv) {
      drawerEl.replaceChildren(el("div", { class: "section-sub", text: `正在加载 ${runId} 的详细参数调整与报告…` }));
    }

    try {
      if (!rv) {
        rv = await apiJson(`/api/v1/runs/${encodeURIComponent(runId)}/report-view?compare_to=prev`, {
          signal: req.signal,
        });
        if (req.isStale()) return;
        if (isCacheableStatus(rv?.basic?.status)) {
          setCachedEntry(state.caches.drawer, cacheKey, rv);
        }
      }

      const basic = rv.basic || {};
      const decision = basic.final_decision || {};
      const opt = extraTrendItem?.optimization;
      const issues = Array.isArray(rv.issues) ? rv.issues.map(formatIssue) : [];
      const diffs = (Array.isArray(rv.config_diff) ? rv.config_diff : []).filter((d) => d.changed);
      const changes = Array.isArray(rv.metric_changes) ? rv.metric_changes : [];
      const baselineRunId = rv.compared_baseline_run_id || prevRunId || "";

      const header = el("div", { class: "section-head mb-3" }, [
        el("div", {}, [
          el("h3", { text: `${runId} · ${cacheLabel(basic)}` }),
          el("span", {
            class: "section-sub",
            text: `Profile: ${basic.trace_profile || "-"} · GPU KV ${basic.gpu_kv_blocks ?? "-"} · CPU KV ${basic.cpu_kv_blocks ?? "-"}`,
          }),
        ]),
        el("div", { class: "topbar-actions" }, [
          el("span", { class: `pill ${toneForDecision(opt?.code || decision.decision)}`.trim(), text: opt?.label || decision.label || decision.decision || basic.status || "已完成" }),
          opt ? el("a", { class: "btn btn-sm", href: `/report?optimization_id=${encodeURIComponent(opt.id)}#rpt-window-selection`, text: "查看所属闭环" }) : null,
          el("a", { class: "btn btn-sm", href: `/report?run_id=${encodeURIComponent(runId)}`, text: "设为当前报告" }),
          el("button", {
            class: "btn btn-sm",
            type: "button",
            text: "收起详情",
            onclick: () => {
              drawerEl.hidden = true;
            },
          }),
        ]),
      ]);

      const metricsRow = el("div", { class: "grid-4 mb-3" }, [
        el("div", { class: "kpi-tile" }, [
          el("span", { class: "kpi-label", text: "E2E P95" }),
          el("span", { class: "kpi-value kpi-value--text", text: fmtNum(basic.e2e_p95_ms, 1, "ms") }),
          el("span", { class: "kpi-sub", text: `TTFT P95: ${fmtNum(basic.ttft_p95_ms, 1, "ms")}` }),
        ]),
        el("div", { class: "kpi-tile" }, [
          el("span", { class: "kpi-label", text: "吞吐量" }),
          el("span", { class: "kpi-value kpi-value--text", text: fmtNum(basic.throughput_tok_s, 1, "tok/s") }),
          el("span", { class: "kpi-sub", text: `成功 ${basic.successful_requests ?? 0}/${basic.planned_requests ?? 0}` }),
        ]),
        el("div", { class: "kpi-tile" }, [
          el("span", { class: "kpi-label", text: "较上次综合变化" }),
          el("span", {
            class: "kpi-value kpi-value--text",
            text: extraTrendItem ? fmtSignedPct(extraTrendItem.delta_vs_prev_pct) : "--",
          }),
          el("span", {
            class: "kpi-sub",
            text: extraTrendItem ? `较基线 ${fmtSignedPct(extraTrendItem.delta_vs_base_pct)}` : "单次视角",
          }),
        ]),
        el("div", { class: "kpi-tile" }, [
          el("span", { class: "kpi-label", text: "相邻调参项" }),
          el("span", { class: "kpi-value kpi-value--text", text: `${diffs.length} 项` }),
          el("span", {
            class: "kpi-sub",
            text: diffs.map((d) => `${d.label}:${d.baseline}→${d.current}`).join(", ") || "参数与对比基线一致",
          }),
        ]),
      ]);

      const conclusionBox = el("div", { class: "glass-inset mb-3 text-sm" }, [
        opt ? el("div", { class: "text-strong mb-2", text: optimizationCaption(extraTrendItem) }) : null,
        el("strong", { text: opt ? "单次观测建议：" : "结论摘要：" }),
        el("span", { text: decision.summary || "暂无" }),
        decision.next_action ? el("div", { class: "section-sub mt-1", text: `建议动作：${decision.next_action}` }) : null,
      ]);

      const parts = [header, metricsRow, conclusionBox];

      if (baselineRunId) {
        parts.push(
          el("div", { class: "glass-inset mb-3" }, [
            el("div", { class: "field-label mb-2", text: `较紧邻前一次 (${baselineRunId}) 参数差异` }),
            diffs.length
              ? el("div", { class: "flex-wrap gap-sm" }, diffs.map((d) =>
                  el("span", { class: "pill pill-running", text: `${d.label}: ${fmtCompactVal(d.baseline)} → ${fmtCompactVal(d.current)}` })
                ))
              : el("span", { class: "section-sub", text: "核心实验参数与紧邻前一次完全一致。" }),
          ])
        );
      }

      if (changes.length) {
        parts.push(
          el("div", { class: "glass-inset mb-3" }, [
            el("div", { class: "field-label mb-2", text: rv.diff_mode === "previous_run" ? "较紧邻前一次指标变化" : "指标变化详情" }),
            el("div", { class: "flex-wrap gap-md" }, changes.map((c) => {
              const pct = c.relative_change_pct;
              return el("span", {
                class: "pill",
                text: `${c.label || c.metric}: ${fmtCompactVal(c.baseline)} → ${fmtCompactVal(c.current)} (${pct != null ? fmtSignedPct(pct) : "-"})`,
              });
            })),
          ])
        );
      }

      if (issues.length) {
        parts.push(
          el("div", { class: "issue-list" }, issues.slice(0, MAX_DRAWER_ISSUES).map((iss) =>
            el("div", { class: `issue-item ${iss.severity || "info"}` }, [
              el("strong", { class: "text-xs text-strong", title: iss.diagnosisCode, text: iss.title || "诊断项" }),
              el("span", { class: "section-sub", text: iss.detail || "" }),
            ])
          ))
        );
      }

      drawerEl.replaceChildren(...parts);
    } catch (err) {
      if (isAbortError(err) || req.isStale()) return;
      drawerEl.replaceChildren(el("div", { class: "issue-item critical", text: `加载详情失败：${err.message}` }));
    }
  }

  function optimizationCaption(item) {
    const opt = item.optimization;
    const round = opt.round ? `第 ${opt.round} 轮 · 第 ${opt.repeat} 组 · ` : "";
    const delta = Number.isFinite(opt.gain_pct) ? ` · 本组首 Token P95 改善率 ${fmtSignedPct(opt.gain_pct)}` : "";
    return `${round}${cacheLabel(item)} · ${opt.label}${delta}`;
  }

  function renderCollapsedHistoryRows(container, drawerEl, items, selectedId = "") {
    if (!container) return;
    if (!items || !items.length) {
      container.replaceChildren(el("div", { class: "glass-inset", text: "暂无历史优化数据。" }));
      return;
    }

    const ordered = [...items].reverse();
    const rows = ordered.map((item, revIdx) => {
      const origIdx = items.length - 1 - revIdx;
      const prevRunId = origIdx > 0 ? items[origIdx - 1].run_id : "";
      const deltaPrev = item.delta_vs_prev_pct;
      const deltaCls =
        deltaPrev == null ? "mono" : deltaPrev >= 0 ? "mono text-ok text-strong" : "mono text-alert text-strong";
      return el(
        "button",
        {
          type: "button",
          class: `history-row${item.run_id === selectedId ? " active" : ""}`,
          onclick: (ev) => {
            qsa(".history-row", container).forEach((n) => n.classList.remove("active"));
            ev.currentTarget.classList.add("active");
            openRunDetailDrawer(drawerEl, item.run_id, item, prevRunId);
          },
        },
        [
          el("span", { class: "mono truncate", text: item.run_id }),
          el("span", { class: "truncate", text: cacheLabel(item) }),
          el("span", { class: "mono", text: `得分 ${fmtNum(item.composite_score, 1)}` }),
          el("span", { class: deltaCls, text: `较上次 ${fmtSignedPct(deltaPrev)}` }),
          el("span", { class: "mono", text: `E2E ${fmtNum(item.e2e_p95_ms, 0, "ms")}` }),
          el("span", { class: "truncate section-sub", text: `${item.trace_profile || "-"} · KV ${item.gpu_kv_blocks ?? "-"}/${item.cpu_kv_blocks ?? "-"}` }),
          el("span", {
            class: `pill ${toneForDecision(item.optimization?.code || item.decision_code)}`.trim(),
            text: item.optimization?.label || item.decision_label || "查看",
            title: item.optimization ? optimizationCaption(item) : item.decision_label || "",
          }),
        ]
      );
    });
    container.replaceChildren(...rows);
  }

  // ---------- 15-Node Closed-Loop Architecture Diagram Updater & Click Navigation ----------

  function stageToNodeClass(status) {
    const s = String(status || "").toLowerCase();
    if (["completed", "ok", "done", "passed", "ready", "keep", "keep_baseline", "unchanged", "proposed", "accept", "adopt_candidate", "improved"].includes(s)) {
      return "state-ok";
    }
    if (["running", "active", "in_progress"].includes(s)) return "state-running";
    if (["warning", "warn", "skipped", "insufficient_data", "insufficient", "defer", "off"].includes(s)) return "state-warn";
    if (["error", "failed", "alert", "regressed", "regression", "reject", "reject_candidate", "output_mismatch"].includes(s)) return "state-alert";
    return "";
  }

  function bindLoopInteractions(getRunIdFn) {
    const svg = qs("#loop-flow");
    if (!svg || svg._boundClick) return;
    svg._boundClick = true;

    qsa(".loop-node", svg).forEach((node) => {
      node.addEventListener("click", () => {
        const name = node.getAttribute("data-node");
        const runId = typeof getRunIdFn === "function" ? getRunIdFn() : "";
        const q = runId ? `?run_id=${encodeURIComponent(runId)}` : "";

        if (PAGE === "monitor") {
          if (name === "report") {
            window.location.href = `/report${q}`;
          } else if (name === "platform" || name === "strategy" || name === "scheduler") {
            window.location.href = "/experiments";
          } else if (name === "compare_exp") {
            window.location.href = "/runs";
          } else if (name === "collect" || name === "vllm_exp") {
            const p = qs("#live-charts-panel");
            if (p) {
              p.open = true;
              p.scrollIntoView({ behavior: "smooth", block: "start" });
            }
          } else if (name === "diagnose" || name === "evaluate" || name === "eval_api" || name === "accept" || name === "regression" || name === "insufficient") {
            if (runId) {
              const hist = qs("#home-history-details");
              if (hist) hist.open = true;
              openRunDetailDrawer(qs("#home-detail-drawer"), runId);
              qs("#home-detail-drawer")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
            } else {
              qs("#home-delta-section")?.scrollIntoView({ behavior: "smooth", block: "start" });
            }
          } else {
            const hist = qs("#home-history-details");
            if (hist) {
              hist.open = true;
              hist.scrollIntoView({ behavior: "smooth", block: "start" });
            }
          }
        } else if (PAGE === "report") {
          if (name === "platform" || name === "strategy") {
            window.location.href = "/experiments";
          } else if (name === "compare_exp") {
            window.location.href = "/runs";
          } else if (name === "diagnose") {
            qs("#report-issues-section")?.scrollIntoView({ behavior: "smooth", block: "start" });
          } else if (name === "evaluate" || name === "eval_api" || name === "accept" || name === "regression" || name === "insufficient") {
            qs("#report-chart")?.scrollIntoView({ behavior: "smooth", block: "center" });
          } else if (name === "report") {
            const md = qs("#rpt-md-details");
            if (md) {
              md.open = true;
              md.scrollIntoView({ behavior: "smooth", block: "start" });
            }
          } else {
            qs("#trend-chart")?.scrollIntoView({ behavior: "smooth", block: "center" });
          }
        }
      });
    });
  }

  const DIAG_CODE_LABELS = {
    NO_RULE_TRIGGERED: "未见瓶颈",
    INSUFFICIENT_DATA: "观测数据不足",
    DIRECT_RECLAIM_MEMORY_STALL: "内存直接回收停顿",
    THP_COMPACTION_STALL: "THP 内存压缩停顿",
    FUTEX_LOCK_CONTENTION: "Futex 锁竞争",
    CPU_PREEMPTION_CONTENTION: "CPU 时间片抢占竞争",
    HOST_SCHEDULING_CONTENTION: "主机调度竞争",
    HIGH_PCIE_UTILIZATION: "PCIe 带宽高占用",
    SYSTEM_MEMORY_IO_PRESSURE: "主机内存/IO 压力",
    GPU_HIGH_UTILIZATION: "GPU 高负载",
    CPU_SCHED_CONTENTION: "CPU 调度竞争",
    PAGE_FAULT_SPIKE: "缺页中断激增",
    MEMORY_RECLAIM_PRESSURE: "内存回收压力",
    KV_CACHE_PRESSURE: "KV 缓存压力",
    GPU_EVICTION_PRESSURE: "GPU 淘汰压力",
    CPU_OFFLOAD_COST: "CPU 回读成本高",
  };

  // Translate at display time so archived runs retain their original diagnostics.
  const DIAG_DETAILS = {
    GPU_HIGH_UTILIZATION: "采样期间，GPU 平均利用率较高。仅凭利用率无法判断瓶颈来自计算能力、显存带宽还是其他设备因素。",
    DIRECT_RECLAIM_MEMORY_STALL: "Linux 内核直接回收内存时，申请内存的线程因等待页面扫描或内存规整而阻塞。",
    THP_COMPACTION_STALL: "分配内存页时发生内存规整，内核迁移页面延长了 KV 缓存的分配时间。",
    FUTEX_LOCK_CONTENTION: "工作线程在等待互斥锁或同步屏障时发生阻塞。",
    CPU_PREEMPTION_CONTENTION: "可运行的线程频繁被抢占，在运行队列中等待 CPU 的时间较长。",
    HOST_SCHEDULING_CONTENTION: "调度延迟或 CPU 压力指标（PSI）超过参考阈值。请先核对采样范围，再判断是否与推理线程有关。",
    HIGH_PCIE_UTILIZATION: "采样流量相对 PCIe 链路的参考带宽较高，尚不能确定 KV 传输存在瓶颈。",
    SYSTEM_MEMORY_IO_PRESSURE: "主机压力指标（PSI）显示内存或 I/O 压力较高。仅凭整机数据无法确定是否与内存换页或 KV 缓存有关。",
    INSUFFICIENT_DATA: "缺少可用的调度、系统压力（PSI）或 GPU 采样数据，暂时无法判断运行是否正常。",
    NO_RULE_TRIGGERED: "现有采样指标均未超过设定阈值，未采集的指标仍无法判断。",
  };

  function formatIssue(issue) {
    const code = issue.value;
    if (issue.source !== "diagnosis" || !Object.hasOwn(DIAG_CODE_LABELS, code)) return issue;
    const raw = issue.detail || "";
    let detail = DIAG_DETAILS[code] || raw;
    const timing = raw.match(/\((peak |runwait P99 |P95 )([\d.]+) (ms|us)(?:, window sum ([\d.]+) ms)?\)/);
    if (timing) {
      const [, kind, value, unit, total] = timing;
      const label = { "peak ": "峰值", "runwait P99 ": "排队等待时间 P99", "P95 ": "阻塞时间 P95" }[kind];
      detail += `${label}为 ${value} ${unit === "us" ? "μs" : "ms"}${total ? `，窗口内累计 ${total} ms` : ""}。`;
    }
    return { ...issue, diagnosisCode: code, title: `诊断提示：${DIAG_CODE_LABELS[code]}`, detail };
  }

  function formatReasonSummary(reasons) {
    const { summary, bottleneck_hypothesis: code, bottleneck_summary: detail } = reasons || {};
    if (!summary || !code || !detail) return summary;
    const issue = formatIssue({ source: "diagnosis", value: code, detail });
    return issue.diagnosisCode
      ? summary.replace(`诊断提示[${code}]：${detail}`, `${issue.title}。${issue.detail}`)
      : summary;
  }

  const LOOP_KEY_BRANCH_NODES = new Set(["evaluate", "accept", "regression", "insufficient", "continue", "report"]);

  const NODE_IN_EDGE = {
    controller: "platform-controller",
    scheduler: "controller-scheduler",
    vllm_exp: "scheduler-vllm",
    collect: "vllm-collect",
    diagnose: "collect-diagnose",
    strategy: "diagnose-strategy",
    compare_exp: "controller-compare",
    eval_api: "compare-evalapi",
    evaluate: "evalapi-evaluate",
    accept: "evaluate-accept",
    regression: "evaluate-regression",
    insufficient: "evaluate-insufficient",
    continue: "accept-continue",
    report: "continue-report",
  };

  function prefersReducedMotion() {
    return Boolean(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  }

  function buildLoopPath(decisionKind, loopBack = false) {
    const branch = decisionKind === "regression"
      ? "regression"
      : decisionKind === "insufficient"
      ? "insufficient"
      : "accept";
    return [
      "platform",
      "controller",
      "scheduler",
      "vllm_exp",
      "collect",
      "diagnose",
      "strategy",
      "controller",
      "compare_exp",
      "eval_api",
      "evaluate",
      ...(["accept", "keep", "regression"].includes(decisionKind) ? [branch, "continue"] :
        decisionKind === "insufficient" ? ["insufficient"] : []),
      loopBack ? "controller" : "report",
    ];
  }

  function resolveEdgeForStep(prevNode, nextNode, decisionKind) {
    if (nextNode === "controller") {
      if (prevNode === "continue") return "continue-controller";
      if (prevNode === "strategy") return "strategy-controller";
      return "platform-controller";
    }
    if (nextNode === "continue") {
      return decisionKind === "regression" ? "regression-continue" : "accept-continue";
    }
    if (nextNode === "report") {
      return decisionKind === "insufficient" ? "insufficient-report" : "continue-report";
    }
    return NODE_IN_EDGE[nextNode] || "";
  }

  function renderLoopRoundUi(round, maxRounds, rounds) {
    const badge = qs("#loop-round-badge");
    if (badge) {
      if (maxRounds && maxRounds > 0) {
        badge.hidden = false;
        badge.textContent = `第 ${Math.max(0, round || 0)}/${maxRounds} 轮`;
      } else {
        badge.hidden = true;
      }
    }
    const histEl = qs("#loop-round-history");
    if (!histEl) return;
    const evaluated = (Array.isArray(rounds) ? rounds : []).filter((r) => r && r.evaluated);
    if (!evaluated.length) {
      histEl.hidden = true;
      histEl.replaceChildren();
      return;
    }
    histEl.hidden = false;
    const outcomeLabels = { accept: "采纳", provisional_accept: "探索暂优", rollback: "回退", inconclusive: "待定", stop: "停止" };
    histEl.replaceChildren(
      ...evaluated.map((r) => {
        const out = String(r.outcome || "");
        const tone = out === "accept" ? "pill-ok" : out === "rollback" ? "pill-alert" : "pill-warn";
        const gainRaw = r.paired_ttft_p95_gain_pct;
        let gainVal = null;
        if (Array.isArray(gainRaw)) {
          const nums = gainRaw.map(Number).filter(Number.isFinite);
          if (nums.length) gainVal = Math.min(...nums);
        } else if (gainRaw != null && gainRaw !== "" && Number.isFinite(Number(gainRaw))) {
          gainVal = Number(gainRaw);
        }
        const gainTxt = gainVal != null && r.reason !== "output_mismatch" ? ` · 最低 ${fmtSignedPct(gainVal)}` : "";
        return el("span", {
          class: `pill ${tone} loop-round-chip`,
          title: [r.selection?.selected?.id, r.selection?.reason || r.candidate_reason, r.reason].filter(Boolean).join(" · "),
          text: `R${r.round} · ${r.reason === "output_mismatch" ? "输出不一致" : outcomeLabels[out] || out || "完成"}${gainTxt}`,
        });
      })
    );
  }

  const STAGE_ORDER = ["collect", "diagnose", "strategy", "controller", "evaluate", "report"];

  function countStageStates(stageMap) {
    let doneCount = 0;
    let runningCount = 0;
    for (const key of STAGE_ORDER) {
      const cls = stageToNodeClass(stageMap?.[key]?.status);
      if (cls === "state-ok" || cls === "state-warn" || cls === "state-alert") doneCount += 1;
      if (cls === "state-running") runningCount += 1;
    }
    return { doneCount, runningCount };
  }

  function animateEdgeDraw(edgeEl, durationMs = 260) {
    if (!edgeEl || prefersReducedMotion() || document.hidden || typeof edgeEl.getTotalLength !== "function") {
      return 0;
    }
    try {
      if (edgeEl._pulseAnim) {
        try {
          edgeEl._pulseAnim.cancel();
        } catch {
          // ignore
        }
        edgeEl._pulseAnim = null;
      }
      const len = edgeEl.getTotalLength();
      if (!len || !Number.isFinite(len)) return 0;
      const dur = Math.max(120, Number(durationMs) || 260);
      edgeEl.classList.add("pulse");
      edgeEl.style.strokeDasharray = `${len}`;
      edgeEl.style.strokeDashoffset = `${len}`;
      const anim = edgeEl.animate(
        [{ strokeDashoffset: `${len}` }, { strokeDashoffset: "0" }],
        { duration: dur, easing: "ease-out", fill: "forwards" }
      );
      edgeEl._pulseAnim = anim;
      const cleanup = () => {
        if (edgeEl._pulseAnim === anim) edgeEl._pulseAnim = null;
        edgeEl.style.strokeDasharray = "";
        edgeEl.style.strokeDashoffset = "";
        edgeEl.classList.remove("pulse");
      };
      anim.onfinish = cleanup;
      anim.oncancel = cleanup;
      return dur;
    } catch {
      return 0;
    }
  }

  function applyLoopSnapshot(snapshot) {
    const svg = qs("#loop-flow");
    if (!svg || !snapshot) return;

    const {
      stageMap,
      decisionKind,
      isRunning,
      isStepping,
      activeNode,
      pulseEdge,
      pulseDurationMs,
      visitedNodes,
      pct,
      round,
      maxRounds,
      rounds,
      recordedRequests,
      plannedRequests,
      collector,
      liveSources,
      cycleCount,
    } = snapshot;

    const { doneCount, runningCount } = countStageStates(stageMap);

    const isTerminalCompleted = !isRunning && Boolean(snapshot.isCompletedStatus || snapshot.isCompleted);
    const clampedPct = isTerminalCompleted
      ? 100
      : Math.max(0, Math.min(100, Number.isFinite(Number(pct)) ? Number(pct) : 0));
    const displayPct = Math.round(clampedPct);

    const bar = qs("#loop-progress-bar");
    if (bar) {
      bar.style.width = `${clampedPct.toFixed(1)}%`;
      bar.classList.toggle("running", Boolean(isRunning) || runningCount > 0);
    }

    const pillParts = [isRunning ? `运行中 · ${displayPct}%` :
      isTerminalCompleted ? "100% 完成" :
      snapshot.decisionCode === "run_incomplete" ? `已停止 · ${displayPct}%` : `${displayPct}% 完成`];
    if (isRunning && plannedRequests && plannedRequests > 0) {
      pillParts.push(`采集 ${recordedRequests ?? 0}/${plannedRequests}`);
    }
    if (isRunning && maxRounds && maxRounds > 0) {
      pillParts.push(`第${Math.max(1, round || 0)}/${maxRounds}轮`);
    }
    setText("#loop-progress-pill", pillParts.join(" · "));

    renderLoopRoundUi(round, maxRounds, rounds);
    svg.setAttribute("data-cycles", String(Math.min(3, Math.max(0, Number(cycleCount || 0)))));

    const LIVE_FOCUS_NODES = {
      platform: new Set(["platform", "controller"]),
      controller: new Set(["controller"]),
      scheduler: new Set(["scheduler"]),
      vllm_exp: new Set(["scheduler", "vllm_exp"]),
      collect: new Set(["scheduler", "vllm_exp", "collect"]),
      compare_exp: new Set(["controller", "compare_exp"]),
      eval_api: new Set(["compare_exp", "eval_api"]),
      diagnose: new Set(["diagnose"]),
      strategy: new Set(["strategy"]),
      evaluate: new Set(["evaluate"]),
      accept: new Set(["accept"]),
      regression: new Set(["regression"]),
      insufficient: new Set(["insufficient"]),
      continue: new Set(["continue"]),
      report: new Set(["report"]),
    };
    const LIVE_FOCUS_EDGES = {
      platform: new Set(["platform-controller"]),
      controller: new Set(["platform-controller"]),
      scheduler: new Set(["controller-scheduler"]),
      vllm_exp: new Set(["controller-scheduler", "scheduler-vllm"]),
      collect: new Set(["controller-scheduler", "scheduler-vllm", "vllm-collect"]),
      compare_exp: new Set(["controller-compare"]),
      eval_api: new Set(["controller-compare", "compare-evalapi"]),
      diagnose: new Set(["collect-diagnose"]),
      strategy: new Set(["diagnose-strategy", "strategy-controller"]),
      evaluate: new Set(["evalapi-evaluate"]),
      accept: new Set(["evaluate-accept"]),
      regression: new Set(["evaluate-regression"]),
      insufficient: new Set(["evaluate-insufficient"]),
      continue: new Set([decisionKind === "regression" ? "regression-continue" : "accept-continue"]),
      report: new Set([decisionKind === "insufficient" ? "insufficient-report" : "continue-report"]),
    };
    const steppingTail = Boolean(isStepping);
    const hasReached = (nodeName) => !steppingTail || activeNode === nodeName || Boolean(visitedNodes && visitedNodes.has(nodeName));
    const focusNodes = (isRunning || steppingTail) && activeNode ? (LIVE_FOCUS_NODES[activeNode] || new Set([activeNode])) : null;
    const focusEdges = (isRunning || steppingTail) && activeNode ? (LIVE_FOCUS_EDGES[activeNode] || new Set()) : null;

    const outcomeNodes = new Set(["evaluate", "accept", "regression", "insufficient", "report"]);
    qsa(".loop-node", svg).forEach((node) => {
      const name = node.getAttribute("data-node");
      const stage = node.getAttribute("data-stage");
      node.classList.remove("state-ok", "state-done", "state-warn", "state-alert", "state-running", "state-muted", "state-visited", "state-subactive");

      const st = stageMap[stage] || {};
      let cls = stageToNodeClass(st.status);
      let note = st.note || "";

      if (cls === "state-ok" && !outcomeNodes.has(name)) {
        cls = "state-done";
      }

      if (name === "platform") {
        cls = !isRunning && doneCount > 0 ? "state-done" : "";
        note = isRunning ? "平台执行中" : "已就绪";
      } else if (name === "accept") {
        if (!hasReached("accept")) {
          cls = "";
          note = "等待评价";
        } else if (decisionKind === "accept") {
          cls = "state-ok";
          note = "已采纳更新";
        } else if (decisionKind === "keep") {
          cls = "state-ok";
          note = "保持当前基线";
        } else if (decisionKind) {
          cls = "state-muted";
          note = "未触发";
        }
      } else if (name === "regression") {
        if (!hasReached("regression") && !hasReached("accept")) {
          cls = "";
          note = "等待评价";
        } else if (decisionKind === "regression") {
          cls = "state-alert";
          note = snapshot.decisionCode === "output_mismatch" ? "输出不一致" : "已回退基线";
        } else if (decisionKind) {
          cls = "state-muted";
          note = "未触发";
        }
      } else if (name === "insufficient") {
        if (!hasReached("insufficient") && !hasReached("accept")) {
          cls = "";
          note = "等待评价";
        } else if (decisionKind === "insufficient") {
          cls = "state-warn";
          note = snapshot.decisionCode === "run_incomplete" ? "对照未完成" : "待补充实验";
        } else if (decisionKind) {
          cls = "state-muted";
          note = "未触发";
        }
      } else if (name === "evaluate" && !hasReached("evaluate")) {
        cls = "";
        note = "等待评价";
      } else if (name === "report" && !hasReached("report")) {
        cls = "";
        note = "等待结束";
      } else if (name === "continue") {
        cls = !isRunning && !steppingTail && doneCount >= 5 ? "state-done" : "";
        note = isRunning || steppingTail ? "等待本轮结束" : doneCount >= 5 ? "本轮结束" : "条件判定";
      }

      if ((isRunning || steppingTail) && focusNodes) {
        if (focusNodes.has(name)) {
          cls = "state-running";
        } else if (visitedNodes && visitedNodes.has(name) && !["state-ok", "state-warn", "state-alert"].includes(cls)) {
          cls = "state-done";
        } else if (cls === "state-running") {
          cls = "state-done";
        }
      }

      if (cls) node.classList.add(cls);
      const noteEl = qs(".loop-node-note", node);
      if (name === "diagnose" && note) {
        const rawCode = String(note).trim();
        if (DIAG_CODE_LABELS[rawCode]) {
          let titleEl = qs("title", node);
          if (!titleEl) {
            titleEl = document.createElementNS("http://www.w3.org/2000/svg", "title");
            node.prepend(titleEl);
          }
          titleEl.textContent = `${DIAG_CODE_LABELS[rawCode]} (${rawCode})`;
          note = DIAG_CODE_LABELS[rawCode];
        }
      }
      if (noteEl && note) noteEl.textContent = truncNote(note, 14);

      if (name === "collect") {
        const chMap = st.channels || {};
        const ls = liveSources || {};
        const keyMap = { ebpf: "sched", gpu: "gpu", system: "system", kv: "kv" };
        const summaryParts = [];
        qsa(".collect-chip", node).forEach((chip) => {
          const chKey = chip.getAttribute("data-channel") || "";
          chip.classList.remove("ch-ok", "ch-running", "ch-warn", "ch-off", "ch-muted");
          const liveCollector = chKey === "ebpf" && isRunning ? collector : null;
          const rawEntry = liveCollector || chMap[chKey] || ls[keyMap[chKey]] || ls[chKey];
          const rawSt = String(typeof rawEntry === "string" ? rawEntry : rawEntry?.status || "").toLowerCase();
          let chCls = "ch-muted";
          let chLabel = "待命";
          if (liveCollector?.phase === "verifying") {
            chLabel = "等待目标事件";
          } else if (rawSt === "ok" || rawSt === "active" || rawSt === "ready") {
            chCls = isRunning ? "ch-running" : "ch-ok";
            chLabel = isRunning ? "采集中" : "已采集";
          } else if (rawSt === "running") {
            chCls = "ch-running";
            chLabel = "采集中";
          } else if (chKey === "kv" && !isRunning && !chMap[chKey] && (rawSt === "unavailable" || rawSt === "failed")) {
            chCls = "ch-muted";
            chLabel = "未运行推理";
          } else if (rawSt === "warning" || rawSt === "failed" || rawSt === "unavailable") {
            chCls = "ch-warn";
            chLabel = "未就绪/异常";
          } else if (rawSt === "off" || rawSt === "disabled") {
            chCls = "ch-off";
            chLabel = "未开启";
          }
          chip.classList.add(chCls);
          const chipTitle = chip.textContent?.trim() || chKey;
          summaryParts.push(`${chipTitle}:${chLabel}`);
        });
        const titleEl = qs("title", node);
        if (titleEl && summaryParts.length) {
          titleEl.textContent = `点击展开实时采样波形（${summaryParts.join(" · ")}）`;
        }
      }
    });

    const evalClass = stageToNodeClass(stageMap.evaluate?.status);
    const collectClass = stageToNodeClass(stageMap.collect?.status);
    const diagClass = stageToNodeClass(stageMap.diagnose?.status);
    const stratClass = stageToNodeClass(stageMap.strategy?.status);
    const ctrlClass = stageToNodeClass(stageMap.controller?.status);
    const rptClass = stageToNodeClass(stageMap.report?.status);

    const edgeState = {
      "collect-diagnose": collectClass === "state-running" ? "active" : collectClass === "state-ok" ? "done" : "",
      "diagnose-strategy": diagClass === "state-running" ? "active" : diagClass === "state-ok" ? "done" : "",
      "strategy-controller": stratClass === "state-running" ? "active" : stratClass === "state-ok" ? "done" : "",
      "platform-controller": isRunning ? "active" : ctrlClass === "state-ok" ? "done" : "",
      "continue-controller": isRunning && Number(round || 0) > 1 ? "active" : "",
      "continue-report": !isRunning && hasReached("report") && rptClass === "state-ok" ? "done-accent" : "",
      "controller-compare": ctrlClass === "state-running" ? "active" : ctrlClass === "state-ok" ? "done" : "",
      "controller-scheduler": ctrlClass === "state-running" ? "active" : ctrlClass === "state-ok" ? "done" : "",
      "scheduler-vllm": collectClass === "state-running" ? "active" : collectClass === "state-ok" ? "done" : "",
      "vllm-collect": collectClass === "state-running" ? "active" : collectClass === "state-ok" ? "done" : "",
      "compare-evalapi": evalClass === "state-running" ? "active" : (evalClass === "state-ok" || evalClass === "state-alert" || evalClass === "state-warn") ? "done" : "",
      "evalapi-evaluate": evalClass === "state-running" ? "active" : hasReached("evaluate") && (evalClass === "state-ok" || evalClass === "state-alert" || evalClass === "state-warn") ? "done" : "",
      "evaluate-accept": hasReached("accept") && (decisionKind === "accept" || decisionKind === "keep") ? (isRunning ? "active" : "done-accent") : "",
      "evaluate-regression": hasReached("regression") && decisionKind === "regression" ? "alert" : "",
      "evaluate-insufficient": hasReached("insufficient") && decisionKind === "insufficient" ? (isRunning ? "active" : "done-accent") : "",
      "accept-continue": hasReached("continue") && (decisionKind === "accept" || decisionKind === "keep") ? (isRunning ? "active" : "done-accent") : "",
      "regression-continue": hasReached("continue") && decisionKind === "regression" ? "alert" : "",
      "insufficient-report": hasReached("report") && decisionKind === "insufficient" ? "done-accent" : "",
    };

    qsa(".loop-edge", svg).forEach((edge) => {
      edge.classList.remove("active", "done", "done-accent", "alert", "pulse");
      edge.style.strokeDasharray = "";
      edge.style.strokeDashoffset = "";
      const name = edge.getAttribute("data-edge");
      let stCls = edgeState[name] || "";
      if ((isRunning || steppingTail) && focusEdges) {
        if (focusEdges.has(name)) stCls = "active";
        else if (stCls === "active") stCls = "done";
      }
      if (stCls) edge.classList.add(stCls);
      if (pulseEdge && name === pulseEdge) {
        animateEdgeDraw(edge, pulseDurationMs || 240);
      }
    });
  }

  function triggerCycleAdvance() {
    const svg = qs("#loop-flow");
    if (!svg || prefersReducedMotion() || document.hidden) return;
    const pacer = state.loopPacer;
    if (pacer.cycleTimer) window.clearTimeout(pacer.cycleTimer);
    svg.classList.remove("loop-cycle-advance");
    void svg.getBoundingClientRect();
    svg.classList.add("loop-cycle-advance");
    pacer.cycleTimer = window.setTimeout(() => {
      svg.classList.remove("loop-cycle-advance");
      pacer.cycleTimer = null;
    }, 700);
  }

  const COLLECT_SUBLOOP = [
    { node: "scheduler", edge: "controller-scheduler" },
    { node: "vllm_exp", edge: "scheduler-vllm" },
    { node: "collect", edge: "vllm-collect" },
  ];

  function stopCollectSubLoop() {
    const pacer = state.loopPacer;
    if (pacer.subLoopTimer) {
      window.clearInterval(pacer.subLoopTimer);
      pacer.subLoopTimer = null;
    }
    const svg = qs("#loop-flow");
    if (svg) {
      qsa(".loop-node.state-subactive", svg).forEach((n) => n.classList.remove("state-subactive"));
    }
  }

  function syncCollectSubLoop() {
    const pacer = state.loopPacer;
    const cur = pacer.current;
    const shouldRun = Boolean(
      cur &&
      cur.isRunning &&
      cur.activeNode === "collect" &&
      !pacer.queue.length &&
      !document.hidden &&
      !prefersReducedMotion()
    );
    if (!shouldRun) {
      stopCollectSubLoop();
      return;
    }
    if (pacer.subLoopTimer) return;
    const tick = () => {
      const c = pacer.current;
      if (!c || !c.isRunning || c.activeNode !== "collect" || pacer.queue.length || document.hidden || prefersReducedMotion()) {
        stopCollectSubLoop();
        return;
      }
      const svg = qs("#loop-flow");
      if (!svg) return;
      const step = COLLECT_SUBLOOP[pacer.subLoopIdx % COLLECT_SUBLOOP.length];
      pacer.subLoopIdx = (pacer.subLoopIdx + 1) % COLLECT_SUBLOOP.length;
      qsa(".loop-node.state-subactive", svg).forEach((n) => n.classList.remove("state-subactive"));
      const nodeEl = qs(`.loop-node[data-node="${step.node}"]`, svg);
      if (nodeEl) nodeEl.classList.add("state-subactive");
      const edgeEl = qs(`.loop-edge[data-edge="${step.edge}"]`, svg);
      if (edgeEl) animateEdgeDraw(edgeEl, 240);
    };
    tick();
    pacer.subLoopTimer = window.setInterval(tick, 280);
  }

  function stopLoopPacerTimer() {
    const pacer = state.loopPacer;
    if (pacer.timer) {
      window.clearTimeout(pacer.timer);
      pacer.timer = null;
    }
    if (pacer.cycleTimer) {
      window.clearTimeout(pacer.cycleTimer);
      pacer.cycleTimer = null;
    }
  }

  function pumpLoopPacer() {
    const pacer = state.loopPacer;
    stopLoopPacerTimer();
    if (!pacer.queue.length) {
      syncCollectSubLoop();
      return;
    }
    stopCollectSubLoop();

    const frame = pacer.queue.shift();
    if (frame.cycleAdvance) triggerCycleAdvance();

    const shown = frame.final ? frame.pct : Math.max(pacer.shownPct, frame.pct);
    pacer.shownPct = shown;
    if (frame.node) pacer.history.add(frame.node);
    pacer.current = { ...frame.snapshot, activeNode: frame.node || frame.snapshot.activeNode, pct: shown };

    const isDecisionStep = LOOP_KEY_BRANCH_NODES.has(frame.node);
    const drawMs = isDecisionStep ? 300 : 240;

    applyLoopSnapshot({
      ...frame.snapshot,
      isStepping: !frame.final && !frame.snapshot.isRunning,
      activeNode: frame.node || frame.snapshot.activeNode,
      pulseEdge: frame.edge || "",
      pulseDurationMs: drawMs,
      visitedNodes: new Set(pacer.history),
      pct: shown,
    });

    if (pacer.queue.length) {
      const baseDwell = isDecisionStep ? 420 : 260;
      pacer.timer = window.setTimeout(pumpLoopPacer, baseDwell);
    } else {
      syncCollectSubLoop();
    }
  }

  function enqueueLoopSteps(targetSnapshot, runKey) {
    const pacer = state.loopPacer;
    const instant = document.hidden || prefersReducedMotion();

    if (runKey && pacer.runKey && runKey !== pacer.runKey) {
      stopLoopPacerTimer();
      pacer.queue = [];
      pacer.current = null;
      pacer.maxPct = 0;
      pacer.shownPct = 0;
      pacer.lastRound = 0;
      pacer.history.clear();
    }
    if (runKey) pacer.runKey = runKey;

    const targetRound = Number(targetSnapshot.round || 0);
    const roundAdvanced = targetRound > pacer.lastRound && pacer.lastRound > 0;
    if (targetRound > pacer.lastRound) pacer.lastRound = targetRound;
    if (roundAdvanced) pacer.history.clear();

    const rawPct = Number(targetSnapshot.pct || 0);
    const targetPct = targetSnapshot.isRunning
      ? Math.max(pacer.maxPct, rawPct)
      : (targetSnapshot.isCompleted ? 100 : rawPct);
    pacer.maxPct = targetSnapshot.isRunning ? targetPct : rawPct;

    if (instant || !pacer.current || targetSnapshot.decisionCode === "run_incomplete" || targetSnapshot.noTrial) {
      stopLoopPacerTimer();
      stopCollectSubLoop();
      pacer.queue = [];
      pacer.shownPct = targetPct;
      if (targetSnapshot.activeNode) pacer.history.add(targetSnapshot.activeNode);
      pacer.current = { ...targetSnapshot, pct: targetPct };
      applyLoopSnapshot({
        ...targetSnapshot,
        pulseEdge: "",
        visitedNodes: new Set(pacer.history),
        pct: targetPct,
      });
      syncCollectSubLoop();
      return;
    }

    // Already settled in terminal state for this run: refresh silently without re-animating final edge
    if (!targetSnapshot.isRunning && !pacer.current.isRunning && !pacer.queue.length) {
      pacer.shownPct = targetPct;
      pacer.current = { ...targetSnapshot, pct: targetPct };
      applyLoopSnapshot({
        ...targetSnapshot,
        pulseEdge: "",
        visitedNodes: new Set(pacer.history),
        pct: targetPct,
      });
      return;
    }

    const fromNode = pacer.queue.length
      ? pacer.queue[pacer.queue.length - 1].node || pacer.current.activeNode
      : pacer.current.activeNode;
    const toNode = targetSnapshot.isRunning ? targetSnapshot.activeNode : "report";
    const path = buildLoopPath(targetSnapshot.decisionKind, roundAdvanced);

    const fromIdx = fromNode ? path.indexOf(fromNode) : -1;
    const toIdx = toNode ? path.indexOf(toNode) : -1;
    let hops = [];

    if (roundAdvanced || (fromIdx >= 0 && toIdx >= 0 && toIdx < fromIdx && targetSnapshot.isRunning)) {
      const tail = fromIdx >= 0 ? path.slice(fromIdx + 1) : ["evaluate", "continue", "controller"];
      const head = toIdx >= 0 ? path.slice(0, toIdx + 1) : [toNode].filter(Boolean);
      hops = [...tail, ...head];
    } else if (fromIdx >= 0 && toIdx > fromIdx) {
      hops = path.slice(fromIdx + 1, toIdx + 1);
    } else if (toNode && toNode !== fromNode) {
      hops = [toNode];
    }

    const startPct = pacer.queue.length ? pacer.queue[pacer.queue.length - 1].pct : pacer.shownPct;
    let prevNode = fromNode;
    const newFrames = hops.map((node, i) => {
      const ratio = hops.length > 0 ? (i + 1) / hops.length : 1;
      const interpPct = startPct + (targetPct - startPct) * ratio;
      const edge = resolveEdgeForStep(prevNode, node, targetSnapshot.decisionKind);
      const isCycleEdge = edge === "continue-controller";
      prevNode = node;
      return {
        node,
        edge,
        pct: Math.max(startPct, interpPct),
        cycleAdvance: isCycleEdge || (roundAdvanced && i === 0),
        final: false,
        snapshot: targetSnapshot,
      };
    });

    if (!targetSnapshot.isRunning) {
      if (newFrames.length && newFrames[newFrames.length - 1].node === "report") {
        newFrames[newFrames.length - 1].final = true;
        newFrames[newFrames.length - 1].pct = targetPct;
        newFrames[newFrames.length - 1].snapshot = { ...targetSnapshot, pct: targetPct };
      } else {
        newFrames.push({
          node: "report",
          edge: resolveEdgeForStep(prevNode, "report", targetSnapshot.decisionKind),
          pct: targetPct,
          cycleAdvance: false,
          final: true,
          snapshot: { ...targetSnapshot, pct: targetPct },
        });
      }
    } else if (!newFrames.length) {
      newFrames.push({
        node: targetSnapshot.activeNode,
        edge: "",
        pct: targetPct,
        cycleAdvance: roundAdvanced,
        final: false,
        snapshot: targetSnapshot,
      });
    }

    pacer.queue.push(...newFrames);

    if (pacer.queue.length > 8) {
      const last = pacer.queue[pacer.queue.length - 1];
      const kept = pacer.queue.slice(0, -1).filter((f) => f.final || LOOP_KEY_BRANCH_NODES.has(f.node));
      pacer.queue = [...kept, last];
    }

    if (!pacer.timer) pumpLoopPacer();
  }

  function feedLoopSseHint(d) {
    const pacer = state.loopPacer;
    if (!pacer.current || d.progress_pct == null) return;
    const pct = Number(d.progress_pct);
    if (!Number.isFinite(pct)) return;
    const nextPct = Math.max(pacer.maxPct, pct);
    const nextNode = d.active_node || pacer.current.activeNode;
    const nextRound = d.round != null ? Number(d.round) : pacer.current.round;
    if (nextPct <= pacer.shownPct && nextNode === pacer.current.activeNode && nextRound <= (pacer.current.round || 0)) {
      return;
    }
    const hintSnapshot = {
      ...pacer.current,
      isRunning: true,
      activeNode: nextNode,
      pct: nextPct,
      recordedRequests: d.recorded_requests ?? pacer.current.recordedRequests,
      plannedRequests: d.planned_requests ?? pacer.current.plannedRequests,
      round: nextRound,
      maxRounds: d.max_rounds ?? pacer.current.maxRounds,
    };
    enqueueLoopSteps(hintSnapshot, pacer.runKey);
  }

  function renderLoopStages(loopStages = {}, opts = {}) {
    const svg = qs("#loop-flow");
    if (!svg) return;

    const decisionCode = opts.decisionCode === "running" && opts.lastRoundDecisionCode ?
      opts.lastRoundDecisionCode : opts.decisionCode;
    const decisionKind = classifyDecision(decisionCode);
    const isRunning = Boolean(opts.isRunning);
    const isCompletedStatus = Boolean(opts.isCompleted) && !isRunning;
    const isCompleted = isCompletedStatus && decisionCode !== "run_incomplete";
    const activePhase = String(opts.activePhase || "").toLowerCase();
    const mode = opts.mode || "static";

    const stageMap = {
      collect: loopStages.collect || { status: isRunning ? "running" : "idle", note: "遥测采集" },
      diagnose: loopStages.diagnose || { status: "idle", note: "瓶颈识别" },
      strategy: loopStages.strategy || { status: "idle", note: "候选推荐" },
      controller: loopStages.controller || { status: isRunning ? "running" : "idle", note: "闭环调度" },
      evaluate: loopStages.evaluate || { status: "idle", note: "量化对比" },
      report: loopStages.report || { status: "idle", note: "结论输出" },
    };

    if (isCompleted && !isRunning) {
      if (String(stageMap.evaluate?.status).toLowerCase() === "pending" && (decisionKind === "keep" || decisionKind === "accept")) {
        stageMap.evaluate = { status: "ok", note: stageMap.evaluate?.note || "已完成评价" };
      }
    }

    if (isRunning) {
      if (activePhase.includes("stop")) {
        stageMap.diagnose = { status: "running", note: "跨层诊断中…" };
        stageMap.evaluate = { status: "running", note: "量化评估中…" };
      } else if (activePhase.includes("diagnos")) stageMap.diagnose = { status: "running", note: "跨层诊断中" };
      else if (activePhase.includes("strateg") || activePhase.includes("advic")) stageMap.strategy = { status: "running", note: "策略生成中" };
      else if (activePhase.includes("eval") || activePhase.includes("analy")) stageMap.evaluate = { status: "running", note: "量化评估中" };
      else stageMap.collect = { status: "running", note: "正在采样运行" };
    }

    const { doneCount } = countStageStates(stageMap);
    const stageLen = STAGE_ORDER.length;
    const fallbackPct = isRunning
      ? Math.max(18, Math.min(92, Math.round(((doneCount + 0.5) / stageLen) * 100)))
      : doneCount === 0
      ? 0
      : Math.round((doneCount / stageLen) * 100);
    const rawPct = opts.progressPct != null && Number.isFinite(Number(opts.progressPct))
      ? Number(opts.progressPct)
      : fallbackPct;
    const pct = isCompletedStatus ? 100 : rawPct;

    const evaluatedCount = (Array.isArray(opts.rounds) ? opts.rounds : []).filter((r) => r && r.evaluated).length;
    const snapshot = {
      stageMap,
      decisionCode,
      noTrial: !isRunning && opts.maxRounds > 0 && opts.rounds?.length === 0,
      decisionKind,
      isRunning,
      isCompleted,
      isCompletedStatus,
      activeNode: opts.activeNode || (isRunning ? "collect" : "report"),
      pulseEdge: "",
      visitedNodes: null,
      pct,
      round: opts.round ?? 0,
      maxRounds: opts.maxRounds ?? 0,
      rounds: opts.rounds || [],
      recordedRequests: opts.recordedRequests ?? null,
      plannedRequests: opts.plannedRequests ?? null,
      collector: opts.collector || null,
      liveSources: opts.liveSources || null,
      cycleCount: evaluatedCount,
    };

    if (mode !== "live") {
      stopLoopPacerTimer();
      stopCollectSubLoop();
      applyLoopSnapshot(snapshot);
      return;
    }

    enqueueLoopSteps(snapshot, opts.runKey || "");
  }

  // ---------- High-DPI Light-Theme Canvas Charts ----------

  let _chartThemeCache = null;
  function chartTheme() {
    if (_chartThemeCache) return _chartThemeCache;
    const cs = getComputedStyle(document.documentElement);
    const v = (name, fb) => (cs.getPropertyValue(name) || "").trim() || fb;
    _chartThemeCache = {
      c1: v("--c1", "#2563EB"),
      c2: v("--c2", "#0EA5E9"),
      c3: v("--c3", "#10B981"),
      c4: v("--c4", "#F59E0B"),
      c5: v("--c5", "#EF4444"),
      c6: v("--c6", "#8B5CF6"),
      ok: v("--ok", "#15803D"),
      alert: v("--alert", "#DC2626"),
      surface: v("--surface", "#FFFFFF"),
      text1: v("--text-1", "#0F172A"),
      text2: v("--text-2", "#475569"),
      text3: v("--text-3", "#64748B"),
      grid: v("--chart-grid", "#EEF2F6"),
      axis: v("--chart-axis", "#94A3B8"),
      font: v("--font", "sans-serif"),
    };
    return _chartThemeCache;
  }

  function computeCanvasSize(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(320, canvas.clientWidth || Number(canvas.getAttribute("width")) || 640);
    const h = Math.max(150, canvas.clientHeight || Number(canvas.getAttribute("height")) || 220);
    return { dpr, w, h };
  }

  function prepareCanvas(canvas, dims = computeCanvasSize(canvas)) {
    const { dpr, w, h } = dims;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h, dpr };
  }

  function drawCanvasEmptyText(ctx, w, h, text, fontSize = 13) {
    const th = chartTheme();
    ctx.fillStyle = th.text3;
    ctx.font = `${fontSize}px ${th.font}`;
    ctx.textAlign = "center";
    ctx.fillText(text, w / 2, h / 2);
  }

  function drawLineSeriesChart(canvas, seriesList, emptyText = "等待采样数据…") {
    if (!canvas) return;
    const dims = computeCanvasSize(canvas);
    const sig = [
      dims.w,
      dims.h,
      dims.dpr,
      emptyText,
      ...seriesList.map((s) => `${s.label}:${s.color}:${(s.values || []).map((v) => (typeof v === "number" && Number.isFinite(v) ? v.toFixed(3) : "")).join(",")}`),
    ].join("|");
    if (canvas._renderSig === sig) return;

    const { ctx, w, h } = prepareCanvas(canvas, dims);
    const pad = { top: 28, right: 16, bottom: 26, left: 44 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    const validValues = [];
    for (const s of seriesList) {
      for (const v of s.values) {
        if (typeof v === "number" && Number.isFinite(v)) validValues.push(v);
      }
    }

    const th = chartTheme();
    if (!validValues.length) {
      drawCanvasEmptyText(ctx, w, h, emptyText, 13);
      canvas._renderSig = sig;
      return;
    }

    const minV = 0;
    let maxRaw = 10;
    for (const v of validValues) {
      if (v > maxRaw) maxRaw = v;
    }
    const maxV = maxRaw * 1.15;

    ctx.strokeStyle = th.grid;
    ctx.lineWidth = 1;
    ctx.fillStyle = th.axis;
    ctx.font = `12px ${th.font}`;
    ctx.textAlign = "right";

    for (let i = 0; i <= 4; i++) {
      const y = pad.top + (ph * i) / 4;
      const val = maxV - ((maxV - minV) * i) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + pw, y);
      ctx.stroke();
      ctx.fillText(val.toFixed(0), pad.left - 6, y + 4);
    }

    let legendX = pad.left;
    seriesList.forEach((s) => {
      ctx.fillStyle = s.color;
      ctx.beginPath();
      ctx.arc(legendX + 5, 13, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = th.text2;
      ctx.textAlign = "left";
      ctx.font = `600 12px ${th.font}`;
      ctx.fillText(s.label, legendX + 13, 17);
      legendX += ctx.measureText(s.label).width + 28;

      const pts = s.values;
      if (pts.length < 1) return;
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2;
      ctx.lineJoin = "round";
      ctx.beginPath();
      let started = false;
      pts.forEach((v, idx) => {
        if (typeof v !== "number" || !Number.isFinite(v)) return;
        const x = pad.left + (pts.length === 1 ? pw / 2 : (idx / (pts.length - 1)) * pw);
        const y = pad.top + ph - ((v - minV) / (maxV - minV)) * ph;
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      });
      ctx.stroke();
    });
    canvas._renderSig = sig;
  }

  function extractSampleMetrics(s) {
    if (!s || typeof s !== "object") return {};
    const sysCpu = s.system?.cpu || {};
    const sysMem = s.system?.memory || {};
    const proc = s.system?.target_process || s.process || {};
    const gpu = s.gpu || {};
    const kv = s.kv || s.vllm || {};

    const cpuPct = sysCpu.utilization_pct ?? s.host?.cpu_percent ?? s.cpu_percent ?? null;
    const load1m = sysCpu.loadavg_1m ?? null;
    const rssMb = proc.rss_mb ?? null;
    const memUsedMb = rssMb ?? sysMem.mem_used_mb ?? sysMem.used_mb ?? s.host?.mem_used_mb ?? null;
    const memUsedPct = sysMem.mem_used_pct ?? sysMem.used_pct ?? null;
    const swapUsedMb = sysMem.swap_used_mb ?? null;

    const kvRatio = kv.usage_ratio ?? kv.gpu_cache_usage_perc ?? s.gpu_cache_usage_perc ?? null;
    const kvPct = typeof kvRatio === "number" ? (kvRatio <= 1.2 ? kvRatio * 100 : kvRatio) : null;
    const gpuMemPct = gpu.memory_used_pct ?? null;
    const gpuUtilPct = gpu.utilization_pct ?? null;
    const preempt = kv.counter_deltas?.num_preemptions_delta ?? kv.num_preemptions ?? s.num_preemptions ?? null;

    return { cpuPct, load1m, rssMb, memUsedMb, memUsedPct, swapUsedMb, kvPct, gpuMemPct, gpuUtilPct, preempt };
  }

  function drawCharts(samples) {
    const resCanvas = qs("#resource-chart");
    const kvCanvas = qs("#kv-chart");
    const list = Array.isArray(samples) ? samples.slice(-MAX_CHART_SAMPLES) : [];

    const extracted = list.map(extractSampleMetrics);
    const cpu = extracted.map((m) => m.cpuPct);
    const memPctOrScaled = extracted.map((m) => m.memUsedPct ?? (typeof m.memUsedMb === "number" ? m.memUsedMb / 102.4 : null));
    const kvSeries = extracted.map((m) => m.kvPct ?? m.gpuMemPct);
    const preemptOrGpu = extracted.map((m) => (m.kvPct != null ? m.preempt : m.gpuUtilPct));

    const th = chartTheme();
    drawLineSeriesChart(
      resCanvas,
      [
        { label: "CPU %", color: th.c1, values: cpu },
        { label: "内存占用 %", color: th.c3, values: memPctOrScaled },
      ],
      "暂无主机实时采样，点击“启动优化”立即采集"
    );

    drawLineSeriesChart(
      kvCanvas,
      [
        { label: "KV / 显存使用率 %", color: th.c6, values: kvSeries },
        { label: "抢占 / GPU 核心 %", color: th.c4, values: preemptOrGpu },
      ],
      "暂无 KV / GPU 实时样本"
    );
  }

  function drawEvents(events) {
    const canvas = qs("#events-chart");
    if (!canvas) return;
    const list = Array.isArray(events) ? events.slice(0, MAX_CHART_SAMPLES) : [];
    const dims = computeCanvasSize(canvas);
    const sig = [
      dims.w,
      dims.h,
      dims.dpr,
      list.length,
      ...list.map((ev) => `${ev?.layer || ev?.source || ""}:${ev?.metric || ev?.event_type || ""}:${ev?.timestamp ?? ev?.ts ?? ""}`),
    ].join("|");
    if (canvas._renderSig === sig) return;

    const { ctx, w, h } = prepareCanvas(canvas, dims);
    const th = chartTheme();
    if (!list.length) {
      drawCanvasEmptyText(ctx, w, h, "暂无时间线事件", 12);
      canvas._renderSig = sig;
      return;
    }

    const laneDefs = [
      { key: "request", label: "REQ", color: th.c2 },
      { key: "vllm", label: "VLLM", color: th.c1 },
      { key: "cache", label: "CACHE", color: th.c6 },
      { key: "host", label: "HOST", color: th.c3 },
      { key: "ebpf", label: "EBPF", color: th.c5 },
    ];
    const padY = 20;
    const laneStep = laneDefs.length > 1 ? (h - padY * 2) / (laneDefs.length - 1) : 0;
    const laneMap = {};
    ctx.font = `600 11px ${th.font}`;
    laneDefs.forEach((ld, i) => {
      const y = padY + i * laneStep;
      laneMap[ld.key] = { y, color: ld.color };
      ctx.fillStyle = th.text2;
      ctx.textAlign = "left";
      ctx.fillText(ld.label, 10, y + 4);
      ctx.strokeStyle = th.grid;
      ctx.beginPath();
      ctx.moveTo(64, y);
      ctx.lineTo(w - 16, y);
      ctx.stroke();
    });

    const resolveLane = (raw) => {
      const s = String(raw || "host").toLowerCase();
      if (s === "request" || s === "requests") return "request";
      if (s === "vllm") return "vllm";
      if (s === "cache" || s === "cache_hook") return "cache";
      if (s === "ebpf" || s === "sched") return "ebpf";
      return "host";
    };

    list.forEach((ev, idx) => {
      const laneKey = resolveLane(ev.layer || ev.source);
      const lane = laneMap[laneKey] || laneMap.host;
      const x = 70 + (idx / Math.max(1, list.length - 1)) * (w - 94);
      ctx.fillStyle = lane.color;
      ctx.beginPath();
      ctx.arc(x, lane.y, 4, 0, Math.PI * 2);
      ctx.fill();
    });
    canvas._renderSig = sig;
  }

  function drawReportChart(reportView) {
    const container = qs("#report-chart");
    if (!container) return;
    const basic = reportView?.basic || {};
    const changes = Array.isArray(reportView?.metric_changes) ? reportView.metric_changes : [];
    const findChange = (keys) => changes.find((m) => keys.includes(String(m.metric || "").toLowerCase()));

    const specs = [
      {
        label: "TTFT P95",
        unit: "ms",
        lowerIsBetter: true,
        val: toFiniteNum(basic.ttft_p95_ms),
        change: findChange(["client_ttft_ms_p95", "ttft_p95_ms", "ttft_p95"]),
      },
      {
        label: "E2E P95",
        unit: "ms",
        lowerIsBetter: true,
        val: toFiniteNum(basic.e2e_p95_ms),
        change: findChange(["client_e2e_ms_p95", "e2e_p95_ms", "e2e_p95"]),
      },
      {
        label: "吞吐量",
        unit: "tok/s",
        lowerIsBetter: false,
        val: toFiniteNum(basic.throughput_tok_s),
        change: findChange(["successful_output_tokens_per_second", "throughput_tok_s", "throughput"]),
      },
    ];

    const optBaselineOnly =
      reportView?.kind === "optimization" &&
      !(reportView?.rounds || []).length &&
      String(basic.status).toLowerCase() !== "running";

    if (!specs.some((s) => s.val !== null && s.val >= 0)) {
      container.replaceChildren(
        el("div", {
          class: "empty-inline",
          text: optBaselineOnly ? "已在基线阶段收敛（无对照轮次）" : "等待加载单次指标对比",
        })
      );
      return;
    }

    const cards = specs.map((s) => {
      const cur = s.val !== null && s.val >= 0 ? s.val : null;
      const baseNum = toFiniteNum(s.change?.baseline);
      const hasBase = baseNum !== null && baseNum > 0;
      const base = hasBase ? baseNum : null;
      const relChange = toFiniteNum(s.change?.relative_change_pct);
      const pct = cur == null ? null : relChange !== null
        ? relChange
        : hasBase
        ? ((cur - base) / base) * 100
        : null;
      const isGood = pct != null && (s.lowerIsBetter ? pct <= 0 : pct >= 0);
      const isBad = pct != null && (s.lowerIsBetter ? pct > 2 : pct < -2);
      const pillTone = pct == null ? "pill-neutral" : isGood ? "pill-ok" : isBad ? "pill-alert" : "pill-neutral";
      const pillText = cur == null ? "未采集" : pct != null ? fmtSignedPct(pct) : optBaselineOnly ? "基线收敛" : "单次基线";

      const maxV = Math.max(cur ?? 0, base || 0, 1);
      const curPx = cur != null && cur > 0 ? Math.max(10, Math.round((cur / maxV) * 64)) : 0;
      const basePx = hasBase ? Math.max(10, Math.round((base / maxV) * 64)) : 0;

      const bars = [];
      if (hasBase) {
        bars.push(
          el("div", { class: "metric-bar-col" }, [
            el("div", {
              class: "metric-bar-fill baseline",
              style: `height:${basePx}px`,
              title: `基线 ${base.toFixed(1)} ${s.unit}`,
            }),
            el("span", { class: "metric-bar-lbl", text: `基线 ${base.toFixed(0)}` }),
          ])
        );
      }
      if (cur != null) bars.push(
        el("div", { class: "metric-bar-col" }, [
          el("div", {
            class: "metric-bar-fill",
            style: `height:${curPx}px`,
            title: `当前 ${cur.toFixed(1)} ${s.unit}`,
          }),
          el("span", { class: "metric-bar-lbl", text: hasBase ? `当前 ${cur.toFixed(0)}` : `${cur.toFixed(1)} ${s.unit}` }),
        ])
      );

      return el("div", { class: "metric-mini-card" }, [
        el("div", { class: "flex-between" }, [
          el("span", { class: "metric-mini-label", text: s.label }),
          el("span", { class: `pill ${pillTone}`, text: pillText }),
        ]),
        el("div", { class: "metric-mini-val" }, [
          document.createTextNode(cur != null ? cur.toFixed(1) : "--"),
          el("span", { class: "kpi-unit", text: s.unit }),
        ]),
        el("div", { class: "metric-mini-bars" }, bars),
      ]);
    });

    container.replaceChildren(...cards);
  }

  // ---------- Interactive Hover-Snap Trend Curve ----------

  function drawTrendChart(trendData) {
    const canvas = qs("#trend-chart");
    if (!canvas) return;
    const items = Array.isArray(trendData?.items) ? trendData.items : [];
    const dims = computeCanvasSize(canvas);
    const sig = [
      dims.w,
      dims.h,
      dims.dpr,
      trendData?.best_run_id || "",
      state.trendHoverIndex,
      state.trendSelectedRunId,
      ...items.map((it) => `${it.run_id}:${toFiniteNum(it.composite_score) ?? ""}:${toFiniteNum(it.delta_vs_prev_pct) ?? ""}:${it.decision_code || ""}`),
    ].join("|");
    if (canvas._renderSig === sig && (!items.length || state.trendPoints.length > 0)) return;

    const { ctx, w, h } = prepareCanvas(canvas, dims);
    const th = chartTheme();
    state.trendPoints = [];

    if (!items.length) {
      drawCanvasEmptyText(ctx, w, h, "暂无足够历史运行记录以绘制收益曲线", 13);
      canvas._renderSig = sig;
      return;
    }

    const pad = { top: 28, right: 62, bottom: 38, left: 56 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    const validScores = items.map((it) => toFiniteNum(it.composite_score)).filter((v) => v !== null);
    if (!validScores.length) {
      drawCanvasEmptyText(ctx, w, h, "暂无有效综合得分数据以绘制收益曲线", 13);
      canvas._renderSig = sig;
      return;
    }
    const baseScore = toFiniteNum(items[0].composite_score) ?? validScores[0];
    const rawMin = Math.min(...validScores, baseScore);
    const rawMax = Math.max(...validScores, baseScore);
    const step = rawMax - rawMin > 70 ? 20 : 10;
    const minS = Math.floor((rawMin - 4) / step) * step;
    const maxS = Math.max(minS + step * 4, Math.ceil((rawMax + 4) / step) * step);
    const tickCount = Math.max(1, Math.round((maxS - minS) / step));

    ctx.strokeStyle = th.grid;
    ctx.lineWidth = 1;
    ctx.fillStyle = th.axis;
    ctx.font = `12px ${th.font}`;
    ctx.textAlign = "right";
    for (let i = 0; i <= tickCount; i++) {
      const y = pad.top + (ph * i) / tickCount;
      const val = maxS - step * i;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + pw, y);
      ctx.stroke();
      ctx.fillText(String(Math.round(val)), pad.left - 8, y + 4);
    }

    const baseY = pad.top + ph - ((baseScore - minS) / (maxS - minS)) * ph;
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = th.axis;
    ctx.beginPath();
    ctx.moveTo(pad.left, baseY);
    ctx.lineTo(pad.left + pw, baseY);
    ctx.stroke();
    ctx.fillStyle = th.axis;
    ctx.font = `11px ${th.font}`;
    ctx.textAlign = "left";
    ctx.fillText(`基准 ${Math.round(baseScore)}`, pad.left + pw + 8, baseY + 4);
    ctx.restore();

    const coords = items.map((item, idx) => {
      const x = pad.left + (items.length === 1 ? pw / 2 : (idx / (items.length - 1)) * pw);
      const sc = toFiniteNum(item.composite_score);
      const y = sc == null ? null : pad.top + ph - ((sc - minS) / (maxS - minS)) * ph;
      return { x, y, item, idx };
    });
    state.trendPoints = coords.filter((p) => p.y != null);

    const grad = ctx.createLinearGradient(0, pad.top, 0, pad.top + ph);
    grad.addColorStop(0, "rgba(37, 99, 235, 0.12)");
    grad.addColorStop(1, "rgba(37, 99, 235, 0.0)");
    ctx.fillStyle = grad;
    let seg = [];
    const flushFill = () => {
      if (seg.length < 2) {
        seg = [];
        return;
      }
      ctx.beginPath();
      seg.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
      ctx.lineTo(seg[seg.length - 1].x, pad.top + ph);
      ctx.lineTo(seg[0].x, pad.top + ph);
      ctx.closePath();
      ctx.fill();
      seg = [];
    };
    coords.forEach((p) => {
      if (p.y == null) flushFill();
      else seg.push(p);
    });
    flushFill();

    ctx.strokeStyle = th.c1;
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.beginPath();
    let drawing = false;
    coords.forEach((p) => {
      if (p.y == null) {
        drawing = false;
        return;
      }
      if (!drawing) {
        ctx.moveTo(p.x, p.y);
        drawing = true;
      } else {
        ctx.lineTo(p.x, p.y);
      }
    });
    ctx.stroke();

    if (state.trendHoverIndex >= 0 && coords[state.trendHoverIndex] && coords[state.trendHoverIndex].y != null) {
      const hp = coords[state.trendHoverIndex];
      ctx.save();
      ctx.strokeStyle = "rgba(37, 99, 235, 0.32)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(hp.x, pad.top);
      ctx.lineTo(hp.x, pad.top + ph);
      ctx.stroke();
      ctx.restore();
    }

    const labelStep = items.length > 10 ? Math.ceil(items.length / 8) : 1;

    coords.forEach((p) => {
      const isHovered = p.idx === state.trendHoverIndex;
      const isSelected = p.item.run_id === state.trendSelectedRunId;
      const isBest = p.item.run_id === trendData.best_run_id;

      let dotColor = th.c1;
      if ((p.item.delta_vs_prev_pct ?? 0) < -0.5 || classifyDecision(p.item.decision_code) === "regression") dotColor = th.alert;
      else if ((p.item.delta_vs_prev_pct ?? 0) > 0.5 || classifyDecision(p.item.decision_code) === "accept") dotColor = th.ok;

      if (p.y != null) {
        const dotR = isHovered || isSelected ? 6 : 4;
        if (isHovered || isSelected) {
          ctx.fillStyle = "rgba(37, 99, 235, 0.14)";
          ctx.beginPath();
          ctx.arc(p.x, p.y, 10, 0, Math.PI * 2);
          ctx.fill();
        }

        ctx.fillStyle = th.surface;
        ctx.beginPath();
        ctx.arc(p.x, p.y, dotR, 0, Math.PI * 2);
        ctx.fill();

        ctx.strokeStyle = dotColor;
        ctx.lineWidth = isBest ? 2.5 : 2;
        ctx.beginPath();
        ctx.arc(p.x, p.y, dotR, 0, Math.PI * 2);
        ctx.stroke();
      }

      const showXLabel = p.idx === 0 || p.idx === coords.length - 1 || p.idx % labelStep === 0;
      if (showXLabel) {
        ctx.fillStyle = th.axis;
        ctx.font = `12px ${th.font}`;
        ctx.textAlign = "center";
        const lbl = items.length > 12 ? `#${p.idx + 1}` : (p.item.short_label || `#${p.idx + 1}`);
        ctx.fillText(lbl, p.x, h - 14);
      }
    });
    canvas._renderSig = sig;
  }

  function bindTrendInteractions() {
    const canvas = qs("#trend-chart");
    const tooltip = qs("#trend-tooltip");
    if (!canvas || !tooltip || canvas._bound) return;
    canvas._bound = true;

    function snapPoint(clientX, clientY) {
      const rect = canvas.getBoundingClientRect();
      const x = clientX - rect.left;
      const y = clientY - rect.top;
      let bestIdx = -1;
      let bestDist = Infinity;
      state.trendPoints.forEach((p, arrIdx) => {
        const dx = Math.abs(p.x - x);
        const dy = Math.abs(p.y - y) * 0.35;
        const d = dx + dy;
        if (dx <= 52 && d < bestDist) {
          bestDist = d;
          bestIdx = arrIdx;
        }
      });
      return { bestIdx, rect };
    }

    canvas.addEventListener("mousemove", (ev) => {
      const { bestIdx, rect } = snapPoint(ev.clientX, ev.clientY);
      if (bestIdx !== state.trendHoverIndex) {
        state.trendHoverIndex = bestIdx;
        drawTrendChart(state.trendData);
      }
      if (bestIdx < 0 || !state.trendPoints[bestIdx]) {
        tooltip.classList.remove("visible");
        return;
      }
      const p = state.trendPoints[bestIdx];
      const item = p.item;
      tooltip.replaceChildren(
        el("div", { class: "tt-title", text: `${item.run_id} (${cacheLabel(item)})` }),
        el("div", { class: "tt-row" }, [el("span", { text: "综合得分" }), el("strong", { text: fmtNum(item.composite_score, 1) })]),
        el("div", { class: "tt-row" }, [el("span", { text: "较上次" }), el("span", { text: fmtSignedPct(item.delta_vs_prev_pct) })]),
        el("div", { class: "tt-row" }, [el("span", { text: "E2E / 吞吐" }), el("span", { text: `${fmtNum(item.e2e_p95_ms, 0, "ms")} · ${fmtNum(item.throughput_tok_s, 1)}` })]),
        el("div", { class: "tt-hint", text: "点击节点查看详细调整与报告" })
      );
      const tx = p.x > rect.width * 0.65 ? Math.max(10, p.x - 236) : Math.min(Math.max(10, p.x + 14), Math.max(10, rect.width - 230));
      const ty = Math.max(10, Math.min(p.y - 78, rect.height - 115));
      tooltip.style.left = `${tx}px`;
      tooltip.style.top = `${ty}px`;
      tooltip.classList.add("visible");
    });

    canvas.addEventListener("mouseleave", () => {
      tooltip.classList.remove("visible");
      if (state.trendHoverIndex !== -1) {
        state.trendHoverIndex = -1;
        drawTrendChart(state.trendData);
      }
    });

    canvas.addEventListener("click", (ev) => {
      const { bestIdx } = snapPoint(ev.clientX, ev.clientY);
      const target = bestIdx >= 0 ? state.trendPoints[bestIdx] : null;
      if (!target) return;
      state.trendSelectedRunId = target.item.run_id;
      drawTrendChart(state.trendData);
      const prevRunId = bestIdx > 0 ? state.trendPoints[bestIdx - 1].item.run_id : "";
      openRunDetailDrawer(qs("#trend-detail-drawer"), target.item.run_id, target.item, prevRunId);
    });
  }

  // ---------- Monitor Homepage ----------

  function populateRunSelect(selectEl, runs, defaultFirst = false) {
    if (!selectEl) return;
    const prev = selectEl.value;
    const firstOpt = selectEl.options[0] ? selectEl.options[0].cloneNode(true) : el("option", { value: "", text: "全部" });
    selectEl.replaceChildren(firstOpt);
    runs.forEach((r) => {
      selectEl.appendChild(
        el("option", { value: r.run_id, title: r.run_id, text: fmtShortRunOption(r) })
      );
    });
    if (prev && runs.some((r) => r.run_id === prev)) selectEl.value = prev;
    else if (defaultFirst && runs.length) selectEl.value = runs[0].run_id;
  }

  function renderHomeDeltaStrip(trend) {
    const strip = qs("#home-delta-strip");
    const section = qs("#home-delta-section");
    if (!strip) return;
    const items = Array.isArray(trend?.items) ? trend.items : [];
    if (items.length < 2) {
      section?.classList.add("is-compact");
      strip.replaceChildren(
        el("div", { class: "empty-inline" }, [
          el("span", { class: "live-dot" }),
          el("span", { text: "需至少两次已完成实验才能对比" }),
        ])
      );
      return;
    }

    section?.classList.remove("is-compact");
    const latest = items[items.length - 1];
    const prev = items[items.length - 2];
    const grpTag = trend.comparability_label ? ` · 同条件组 [${trend.comparability_label}]` : "";
    setText("#home-delta-sub", `最新 ${latest.run_id} 对比上一次 ${prev.run_id}${grpTag}`);

    const safeDeltaPct = (cur, base) => {
      const c = toFiniteNum(cur);
      const b = toFiniteNum(base);
      if (c === null || b === null || b <= 0) return null;
      return ((c - b) / b) * 100;
    };
    const scoreDelta = latest.delta_vs_prev_pct;
    const e2eDeltaPct = safeDeltaPct(latest.e2e_p95_ms, prev?.e2e_p95_ms);
    const ttftDeltaPct = safeDeltaPct(latest.ttft_p95_ms, prev?.ttft_p95_ms);
    const tpsDeltaPct = safeDeltaPct(latest.throughput_tok_s, prev?.throughput_tok_s);

    const cards = [
      {
        title: "综合收益变化 (vs 上次)",
        val: fmtSignedPct(scoreDelta),
        good: scoreDelta != null && scoreDelta >= 0,
        bad: scoreDelta != null && scoreDelta < 0,
        note: `当前得分 ${fmtNum(latest.composite_score, 1)} · 较基线 ${fmtSignedPct(latest.delta_vs_base_pct)}`,
      },
      {
        title: "E2E P95 延迟变化",
        val: fmtSignedPct(e2eDeltaPct),
        good: e2eDeltaPct != null && e2eDeltaPct <= 0,
        bad: e2eDeltaPct != null && e2eDeltaPct > 2,
        note: `${fmtNum(latest.e2e_p95_ms, 1, "ms")}（越低越好）`,
      },
      {
        title: "TTFT P95 延迟变化",
        val: fmtSignedPct(ttftDeltaPct),
        good: ttftDeltaPct != null && ttftDeltaPct <= 0,
        bad: ttftDeltaPct != null && ttftDeltaPct > 2,
        note: `${fmtNum(latest.ttft_p95_ms, 1, "ms")}（首字响应）`,
      },
      {
        title: "吞吐量变化",
        val: fmtSignedPct(tpsDeltaPct),
        good: tpsDeltaPct != null && tpsDeltaPct >= 0,
        bad: tpsDeltaPct != null && tpsDeltaPct < -2,
        note: `${fmtNum(latest.throughput_tok_s, 1, "tok/s")}（越高越好）`,
      },
    ];

    strip.replaceChildren(
      ...cards.map((c) =>
        el("div", { class: `delta-card${c.good ? " improved" : c.bad ? " regressed" : ""}` }, [
          el("span", { class: "delta-title", text: c.title }),
          el("span", { class: `delta-val${c.good ? " good" : c.bad ? " bad" : ""}`, text: c.val }),
          el("span", { class: "delta-note", text: c.note }),
        ])
      )
    );
  }

  function refreshMonitorTick(overview, { force = false } = {}) {
    if (!force && state.monitorRefresh) {
      return state.monitorRefresh;
    }
    const p = runMonitorTick(overview).finally(() => {
      if (state.monitorRefresh === p) state.monitorRefresh = null;
    });
    state.monitorRefresh = p;
    return p;
  }

  function evaluatePairOutputConsistency(pair, round = null) {
    const a = pair?.baseline;
    const b = pair?.candidate;
    const hasDigests = Boolean(a?.output_digest && b?.output_digest);
    const exactDigest = hasDigests && a.output_digest === b.output_digest;
    const exactLabel = a?.output_count > 0 && a.output_count === b?.output_count
      ? `${a.output_count} 对一致`
      : "一致";
    const consRate = toFiniteNum(pair?.output_consistency_rate);
    const simRate = toFiniteNum(pair?.output_similarity_rate);
    const formatPassRates = () => {
      const parts = [
        consRate !== null ? `一致率 ${fmtRatioPct(consRate, 1)}` : null,
        simRate !== null ? `相似度 ${fmtRatioPct(simRate, 1)}` : null,
      ].filter(Boolean);
      return parts.length ? `通过（${parts.join(" · ")}）` : "通过";
    };

    if (pair?.output_acceptable === false) {
      return { checked: true, acceptable: false, exact: false, label: "不一致" };
    }
    if (pair?.output_acceptable === true) {
      return {
        checked: true,
        acceptable: true,
        exact: exactDigest,
        label: exactDigest ? exactLabel : formatPassRates(),
      };
    }
    if (exactDigest) {
      return { checked: true, acceptable: true, exact: true, label: exactLabel };
    }
    const strictInvariant = Boolean(
      pair?.batch_invariant ||
      a?.config?.batch_invariant ||
      b?.config?.batch_invariant ||
      round?.baseline_config?.batch_invariant ||
      round?.candidate_config?.batch_invariant ||
      a?.output_completeness?.checked > 0 ||
      b?.output_completeness?.checked > 0
    );
    const wp9Pass = !strictInvariant && (
      (consRate !== null && consRate >= 0.80) ||
      (consRate !== null && consRate >= 0.65 && simRate !== null && simRate >= 0.77)
    );
    if (wp9Pass) {
      return { checked: true, acceptable: true, exact: false, label: formatPassRates() };
    }
    if (!hasDigests) {
      return { checked: false, acceptable: false, exact: false, label: a && b ? "缺少摘要" : "待核对" };
    }
    return { checked: true, acceptable: false, exact: false, label: "不一致" };
  }

  function resolveEndedTaskNotice(previous, { runs = [], comparisons = [], optimizations = [] } = {}) {
    if (!previous || !previous.id) return null;
    let ended = null;
    if (previous.kind === "optimization") {
      ended = optimizations.find((o) => o.optimization_id === previous.id) || null;
    } else if (previous.kind === "comparison") {
      ended = comparisons.find((c) => c.comparison_id === previous.id) || null;
    } else if (previous.kind === "run") {
      ended = runs.find((r) => r.run_id === previous.id) || null;
    }
    const status = String(ended?.status || "").toLowerCase();
    const labelMap = {
      completed: "已完成",
      failed: "执行失败",
      paused: "已暂停",
      cancelled: "已停止运行",
      interrupted: "已停止运行",
    };
    const statusText = labelMap[status] || "已停止运行";
    return {
      status,
      text: `任务${statusText} · ${previous.id}`,
    };
  }

  function buildDecisionSubText(activeRv, dec, decMeta) {
    const label = String(decMeta?.label || "").trim();
    const rawSummary = String(dec?.summary || "").trim();
    if (rawSummary && rawSummary !== label) return rawSummary;
    const basic = activeRv?.basic || {};
    const parts = [];
    const strat = cacheLabel(basic);
    if (strat && strat !== label) parts.push(strat);
    if (activeRv?.kind === "optimization") {
      const rp = activeRv.round_progress || {};
      if (rp.max_rounds) parts.push(`第 ${rp.current_round ?? 0}/${rp.max_rounds} 轮`);
      if (rp.total_runs) parts.push(`子实验 ${rp.completed_runs ?? 0}/${rp.total_runs}`);
      if (rp.stop_label && rp.stop_label !== label) parts.push(rp.stop_label);
      else if (rp.stop_reason && rp.stop_reason !== label) parts.push(`停止原因：${rp.stop_reason}`);
    } else if (activeRv?.kind === "comparison") {
      if (basic.total_rounds) parts.push(`完成 ${basic.completed_rounds ?? 0}/${basic.total_rounds} 轮对照`);
      if (basic.status && basic.status !== label) parts.push(`状态 ${basic.status}`);
    } else if (basic.status && basic.status !== label) {
      parts.push(`状态 ${basic.status}`);
    }
    return parts.length ? parts.join(" · ") : "最近一次闭环判定";
  }

  function handleMonitorSsePayload(data) {
    if (!data || typeof data !== "object") return false;
    const activeId = data.active_optimization_id || data.active_comparison_id || data.active_run_id || "";
    const hasActiveTask = Boolean(activeId);
    const hasValidTiming = hasValidTimingSummary(data.active_run_timing);
    const hasReusedFlag = typeof data.active_run_reused_server === "boolean";
    if (hasActiveTask) {
      const prev = state.sseLiveRun && state.sseLiveRun.activeId === activeId ? state.sseLiveRun : null;
      const nextPhase = data.active_run_phase || prev?.phase || "";
      const nextReused = hasReusedFlag ? data.active_run_reused_server : (prev?.reusedServer ?? null);
      const nextTiming = hasValidTiming ? data.active_run_timing : (prev?.timing || null);
      if (nextPhase || hasValidTiming || hasReusedFlag) {
        state.sseLiveRun = {
          activeId,
          phase: nextPhase,
          reusedServer: nextReused,
          timing: nextTiming,
        };
      }
      if (nextPhase) {
        setText("#home-run-phase", `正在运行 ${activeId} (${runPhaseLabel(nextPhase, "执行中")})`);
      }
      if (hasValidTiming || hasReusedFlag) {
        renderReuseBadge("#home-reuse-badge", state.sseLiveRun.timing, state.sseLiveRun.reusedServer);
        renderTimingSummary("#monitor-timing-strip", state.sseLiveRun.timing, {
          title: "当前运行阶段耗时",
          phase: state.sseLiveRun.phase,
          reusedServer: state.sseLiveRun.reusedServer,
        });
      }
      if (data.progress_pct != null) feedLoopSseHint(data);
    }
    return hasActiveTask;
  }

  function renderTrials(box, rv, latestOnly = false) {
    if (!box) return;
    box.hidden = rv?.kind !== "optimization";
    if (box.hidden) return;
    const rp = rv.round_progress || {};
    const threshold = rp.minimum_ttft_gain_pct;
    const rounds = rv.rounds || [];
    const running = rv.basic?.status === "running";
    const note = text => el("div", {class: "section-sub", text});
    const rows = [];
    const badge = box.querySelector("summary .pill");
    if (badge) {
      badge.textContent = rounds.length ? rounds.length + " 轮" : running ? "采集基线" : "未执行对照";
    }
    if (rv.run_budget?.limit) rows.push(note("子实验已用 " + rv.run_budget.used + " / " + rv.run_budget.limit + " 次"));
    const timing = normalizeTimingSummary(rv.timing_summary);
    if (timing && (timing.hasAnyTiming || timing.reusedRuns !== null || timing.coldStartRuns !== null)) {
      const timingParts = [
        "阶段耗时 · 模型初始化 " + fmtDurationSec(timing.startup),
        "策略切换 " + fmtDurationSec(timing.switchSec),
        "实际推理测量 " + fmtDurationSec(timing.measurement),
        timing.analysis !== null ? "分析 " + fmtDurationSec(timing.analysis) : null,
        timing.reusedRuns !== null ? "常驻复用 " + timing.reusedRuns + " 次" : null,
        timing.coldStartRuns !== null ? "冷启动 " + timing.coldStartRuns + " 次" : null,
      ].filter(Boolean);
      rows.push(note(timingParts.join(" · ")));
    }
    if (Array.isArray(rv.offline_replays) && rv.offline_replays.length) {
      rows.push(...renderOfflineReplays(rv.offline_replays));
    }
    for (const d of rv.diagnostics || []) if (d.note) rows.push(note(d.note));
    for (const group of rv.screens || []) {
      if (group.plan?.split) rows.push(note("检测到热点变化，连续试跑 " + group.plan.requests +
        " 条请求，按第 " + group.plan.split + " 条结束处分段核验。"));
      for (const t of group.trials) {
        const result = t.run_id && t.run_id === group.selected_run_id ? "进入正式对照" :
          t.reason === "eligible" ? "通过筛选" : t.reason_label || t.reason || (running ? "等待试跑完成" : "未完成");
        rows.push(note("第 " + group.round + " 轮试跑 · " + cacheLabel(t.config) +
          (t.config.cpu_kv_blocks ? " " + t.config.cpu_kv_blocks + " 块" : "") +
          (t.gain_pct != null ? " · 首 Token P95 改善 " + fmtSignedPct(t.gain_pct) : "") +
          (t.score_pct != null ? " · 综合 " + fmtSignedPct(t.score_pct) : "") +
          (t.phase_gains?.length ? " · 切换前 / 后 " + t.phase_gains.map(v => fmtSignedPct(v)).join(" / ") : "") +
          " · " + result));
      }
    }
    if (!rounds.length) rows.push(note(running ? (rv.screens?.length ? "试跑仅用于排序，等待正式验证。" : "正在采集或检查基线。") :
      decisionLabel(rv.basic?.final_decision?.decision, rv.basic?.final_decision?.label) || "未执行对照"));
    for (const r of latestOnly ? rounds.slice(-1) : rounds) {
      const s = r.selection || {}, m = s.metrics || {};
      const pairs = r.pairs || [];
      const completed = pairs.filter(p => p.baseline && p.candidate).length;
      const mismatch = r.reason === "output_mismatch";
      const pending = r.evaluated === false || r.outcome === "running";
      const label = pending ? (running ? "对照中" : "对照未完成") : mismatch ? "输出不一致，拒绝候选" :
        ({accept:"已采纳", provisional_accept:"探索暂优，待正式验证", rollback:"已回退", inconclusive:"证据不足", stop:"已停止"})[r.outcome] || "未评估";
      const config = cfg => cacheLabel(cfg) + (cfg.cpu_kv_blocks ? " (" + cfg.cpu_kv_blocks + " 块)" : "");
      const title = r.baseline_config && r.candidate_config ?
        config(r.baseline_config) + " → " + config(r.candidate_config) : s.selected?.id || "候选策略";
      const evidence = [
        s.samples != null && s.samples + " 次采样",
        s.preview?.id && "试算首选 " + s.preview.id,
        s.selected?.id && "实际选择 " + s.selected.id,
        m.prefix_hit_ratio != null && "本地命中率 " + fmtRatioPct(m.prefix_hit_ratio),
        m.total_hit_ratio != null && "总命中率 " + fmtRatioPct(m.total_hit_ratio),
        m.reload_ms_p95 != null && "回载 P95 " + fmtNum(m.reload_ms_p95,1,"ms"),
      ].filter(Boolean);
      if (latestOnly && badge) badge.textContent = "第 " + r.round + " 轮 · " + label;
      const card = el("div",{class:"glass-inset mb-3 break-all"},[
        el("div",{class:"flex-between flex-wrap mb-2"},[
          el("strong",{text:"第 " + r.round + " 轮 · " + title}),
          el("span",{class:"pill " + (pending ? "pill-info" : mismatch || r.outcome === "rollback" ?
            "pill-alert" : r.outcome === "accept" ? "pill-ok" : "pill-warn"),text:label}),
        ]),
        el("div",{text:s.reason || s.selected?.reason || r.candidate_label || r.candidate_reason}),
        evidence.length ? note(evidence.join(" · ")) : null,
        s.cost_warning || s.skipped?.length ? note([s.cost_warning, ...(s.skipped || []).map(c =>
          "跳过 " + c.id + "（" + c.skip + "）")].filter(Boolean).join(" · ")) : null,
      ]);
      if (pairs.length) {
        const head = ["组次","首 token P95 (ms)","改善率","输出核对","端到端 P95 (ms)","吞吐 (请求/s)"];
        const body = el("tbody");
        const isExploration = Boolean(
          rv.quick_explore || rv.exploration || r.evaluation_mode === "exploration" || r.exploration_metrics
        );
        const pairDetails = Array.isArray(r.pair_details)
          ? r.pair_details
          : Array.isArray(r.exploration_metrics?.pairs)
          ? r.exploration_metrics.pairs
          : [];
        let passed = 0;
        pairs.forEach((pair, idx) => {
          const { baseline: a, candidate: b, repeat } = pair;
          const before = a?.request_summary, after = b?.request_summary;
          const compare = (key, n=1) => [before,after].map(x=>x?.[key] == null ? "—" : fmtNum(x[key],n)).join(" → ");
          const x = toFiniteNum(before?.client_ttft_ms_p95);
          const y = toFiniteNum(after?.client_ttft_ms_p95);
          const gain = x !== null && x > 0 && y !== null ? ((x - y) / x) * 100 : null;
          const outCheck = evaluatePairOutputConsistency(pair, r);
          const detail = pairDetails.find((d) => d && d.repeat != null && d.repeat === repeat) || pairDetails[idx] || null;
          const scoreVal = toFiniteNum(pair?.components?.score);
          const pairPassed = (obj) =>
            typeof obj?.balanced_pass === "boolean" || typeof obj?.cache_hit_pass === "boolean"
              ? Boolean(obj?.balanced_pass || obj?.cache_hit_pass)
              : null;
          const pPass = pairPassed(pair);
          const dPass = pairPassed(detail);
          let ok = false;
          if (!mismatch && outCheck.acceptable) {
            if (pPass !== null) {
              ok = pPass;
            } else if (isExploration) {
              if (dPass !== null) ok = dPass;
              else if (r.outcome === "provisional_accept" || r.outcome === "accept") ok = Boolean(a && b);
              else ok = gain != null && threshold != null && gain > threshold;
            } else if (rp.minimum_score_pct != null || scoreVal !== null) {
              if (dPass !== null) ok = dPass;
              else if (scoreVal !== null) ok = scoreVal > 0;
              else ok = r.outcome === "accept" && Boolean(a && b);
            } else {
              ok = gain != null && threshold != null && gain > threshold;
            }
          }
          if (ok) passed++;
          const gainClass = gain == null || !outCheck.acceptable || mismatch ? "" : ok ? "text-ok" : "text-alert";
          const outClass = outCheck.checked && !outCheck.acceptable ? "text-alert" : outCheck.acceptable ? "text-ok" : "";
          body.append(el("tr",{},[
            el("th",{scope:"row",text:repeat || idx+1}),
            el("td",{class:"num",text:compare("client_ttft_ms_p95")}),
            el("td",{class:"num"},[el("span",{class:gainClass, text:gain == null ? "—" : fmtSignedPct(gain)})]),
            el("td",{class:"num"},[el("span",{class:outClass, text:outCheck.label})]),
            el("td",{class:"num",text:compare("client_e2e_ms_p95")}),
            el("td",{class:"num",text:compare("successful_requests_per_second",2)}),
          ]));
        });
        card.append(el("div",{class:"scroll-x mt-3 mb-2"},[el("table",{class:"glass-table nowrap"},[
          el("thead",{},[el("tr",{},head.map((text,i)=>el("th",{scope:"col",class:i ? "num" : "",text})))]),body])]));
        if (!isExploration && rp.minimum_score_pct != null) {
          card.append(note("首 Token P95、端到端 P95、吞吐各占 1/3。综合中位数须超过 " +
            rp.minimum_score_pct + "%，至少 2/3 组正收益。"));
          if (r.median_score_pct != null) card.append(note("各组综合 " +
            pairs.map(p => p.components ? fmtSignedPct(p.components.score) : "—").join(" / ") +
            " · 中位数 " + fmtSignedPct(r.median_score_pct) + " · 正收益 " + r.positive_pairs + "/" + pairs.length));
        }
        const modeSummary = mismatch
          ? " · 输出核对失败，性能数据仅供参考"
          : isExploration
          ? ` · 探索模式（均衡门槛 / 缓存命中联合达标），当前 ${passed}/${pairs.length} 组达标 · 仅更新暂优配置，正式采纳需另行验证`
          : rp.minimum_score_pct != null
          ? ` · 正式模式（综合得分门槛 > ${rp.minimum_score_pct}%），当前 ${passed}/${pairs.length} 组达标 · 采纳还需通过一致性与运行条件检查`
          : (threshold == null ? "" : ` · 正式模式（首 token P95 改善率须每组 > ${threshold}%），当前 ${passed} 组达标`) +
            " · 采纳还需通过一致性与运行条件检查";
        card.append(note("基线 → 候选 · 已完成 " + completed + "/" + pairs.length + " 组" + modeSummary));
      }
      if (r.reason_label) card.append(el("div",{class:"mt-2",text:r.reason_label}));
      if (!latestOnly) card.append(note([s.source_run_id || r.source_run_id,
        s.window_seconds && "回看 " + s.window_seconds + " 秒"].filter(Boolean).join(" · ")));
      rows.push(card);
    }
    if (rv.last_window?.reason) rows.push(note(["停止选型", rv.last_window.reason,
      ...(rv.last_window.skipped || []).map(c => "跳过 " + c.id + "（" + c.skip + "）")].join(" · ")));
    if (!running && rp.stop_label) rows.push(note("停止原因 · " + rp.stop_label));
    if (!running && rv.best_config) rows.push(note("正式保留 · " + cacheLabel(rv.best_config) +
      " · CPU " + rv.best_config.cpu_kv_blocks + " 块"));
    if (!latestOnly && rv.retained_run_ids?.length) rows.push(note("摘要指标来源 · " + rv.retained_run_ids.join("、")));
    const pending = [];
    for (const item of rv.unexecuted_actions || []) {
      if (item.kind === "round_budget_shortfall") rows.push(note("下一轮需要 " + item.needed_runs +
        " 次，剩余 " + item.remaining_runs + " 次，还差 " + item.missing_runs + " 次。"));
      else if (item.gpu_policy || item.policy) pending.push(item.gpu_policy || item.policy + " " + item.cpu_kv_blocks + " 块");
    }
    if (pending.length) rows.push(note("尚未正式验证 · " + pending.join("、")));
    if (latestOnly && rv.id) rows.push(el("a", {class:"text-xs text-strong",
      href:"/report?optimization_id=" + encodeURIComponent(rv.id) + "#rpt-window-selection", text:"查看完整闭环 →"}));
    box.querySelector(".collapse-body")?.replaceChildren(...rows);
    if (box.dataset.task !== (rv.id || "")) {
      box.dataset.task = rv.id || "";
      box.open = location.hash === "#" + box.id;
      if (box.open) box.scrollIntoView({block:"center"});
    }
  }

  async function runMonitorTick(overview) {
    const req = beginAbortableRequest("monitorTick");
    try {
      const data = overview || await apiJson("/api/v1/monitor/overview", { signal: req.signal });
      if (req.isStale()) return false;
      state.runs = data.runs || [];
      state.comparisons = data.comparisons || [];
      const optimizations = data.optimizations || [];
      const optionsKey = state.runs.map(r => r.run_id + "/" + r.status).join("|");
      if (state.monitorOptionsKey !== optionsKey) {
        populateRunSelect(qs("#run-context"), state.runs, false);
        state.monitorOptionsKey = optionsKey;
      }

      const runningOpt = optimizations.find((o) => o.status === "running");
      const resumableOpt = !runningOpt
        ? optimizations.find((o) => ["paused", "interrupted", "failed"].includes(o.status))
        : null;
      state.resumableOpt = resumableOpt || null;
      const runningRun = state.runs.find((r) => r.status === "running");
      const runningComp = state.comparisons.find((c) => c.status === "running");
      const previous = state.activeJob;
      if (runningOpt) state.activeJob = { kind: "optimization", id: runningOpt.optimization_id };
      else if (runningComp) state.activeJob = { kind: "comparison", id: runningComp.comparison_id };
      else if (runningRun) state.activeJob = { kind: "run", id: runningRun.run_id };
      else state.activeJob = null;

      const isRunning = Boolean(state.activeJob);
      if (previous && !isRunning) {
        state.caches.runHistory.delete(previous.id);
        state.caches.reportView.delete(`${previous.kind}:${previous.id}`);
        const notice = resolveEndedTaskNotice(previous, {
          runs: state.runs,
          comparisons: state.comparisons,
          optimizations,
        });
        showToast("#home-action-toast", [
          el("span", { text: `${notice?.text || `任务已停止运行 · ${previous.id}`} ` }),
          el("a", {
            href: `/report?${previous.kind}_id=${encodeURIComponent(previous.id)}`,
            class: "text-strong ml-2",
            text: "查看最新报告与收益变化 →",
          }),
        ], 8000);
      }

      const launchBtn = qs("#home-launch-btn");
      const pauseBtn = qs("#home-pause-btn");
      const resumeBtn = qs("#home-resume-btn");
      const stopBtn = qs("#home-stop-btn");
      if (stopBtn && stopBtn.dataset.busy !== "1") stopBtn.disabled = !isRunning;
      if (pauseBtn) pauseBtn.hidden = !runningOpt;
      if (resumeBtn) {
        resumeBtn.hidden = isRunning || !resumableOpt;
        if (resumableOpt) {
          resumeBtn.textContent = `继续闭环 (${resumableOpt.rounds || 0}轮·${resumableOpt.status})`;
          resumeBtn.title = `断点恢复任务 ${resumableOpt.optimization_id}`;
        }
      }
      if (launchBtn) {
        launchBtn.disabled = isRunning || !!state.capacityError;
        launchBtn.classList.toggle("is-running", isRunning);
        if (isRunning && runningOpt) {
          launchBtn.textContent = `闭环优化中 (第 ${Math.max(1, runningOpt.rounds || 1)} 轮)…`;
        } else if (isRunning && runningComp) {
          const members = Array.isArray(runningComp.members) ? runningComp.members : [];
          const done = runningComp.completed_runs ?? runningComp.completed_cells ??
            (members.length ? members.filter((m) => m?.status === "completed").length : 0);
          const total = runningComp.planned_runs ?? runningComp.total_runs ?? (members.length || "");
          launchBtn.textContent = total ? `正在对照 (${done}/${total})…` : "正在多轮优化…";
        } else {
          launchBtn.textContent = isRunning ? "正在优化…" : "启动优化";
        }
      }

      const dot = qs("#home-status-dot");
      const sideDot = qs("#sidebar-live-dot");
      [dot, sideDot].forEach((d) => {
        if (!d) return;
        d.className = `live-dot ${isRunning ? "running" : "ok"}`;
      });
      const presetBadge = qs("#home-preset-badge");
      if (presetBadge) {
        presetBadge.className = `pill ${isRunning ? "pill-running" : "pill-info"}`;
      }
      const activePhase = state.sseLiveRun?.phase || runningRun?.phase || runningComp?.phase || "";
      setText(
        "#home-run-phase",
        isRunning
          ? `正在运行 ${state.activeJob.id} (${runPhaseLabel(activePhase, "执行中")})`
          : state.runs.length
          ? `最近一次运行：${state.runs[0].run_id} (${state.runs[0].status})`
          : "系统待命中"
      );
      if (!isRunning) state.sseLiveRun = null;
      const liveTiming = isRunning ? (state.sseLiveRun?.timing || runningRun?.timing_summary || null) : null;
      const liveReused = isRunning ? (state.sseLiveRun?.reusedServer ?? runningRun?.reused_server ?? null) : null;
      const hasLiveTiming = isRunning && (hasValidTimingSummary(liveTiming) || typeof liveReused === "boolean");
      if (hasLiveTiming) {
        renderReuseBadge("#home-reuse-badge", liveTiming, liveReused);
        renderTimingSummary("#monitor-timing-strip", liveTiming, {
          title: "当前运行阶段耗时",
          phase: activePhase,
          reusedServer: liveReused,
        });
      }
      setText("#sidebar-live-text", isRunning ? `正在优化：${state.activeJob.id}` : "实时采样连接正常");

      const ctxRunId = qs("#run-context")?.value || runningRun?.run_id || "";
      const selectedRun = state.runs.find((r) => r.run_id === ctxRunId);
      const isImmutableHistory = Boolean(ctxRunId && selectedRun && isCacheableStatus(selectedRun.status));
      let hist = isImmutableHistory ? getCachedEntry(state.caches.runHistory, ctxRunId) : null;
      if (!hist) {
        const histUrl = ctxRunId ? `/api/v1/runs/${encodeURIComponent(ctxRunId)}/history` : "/api/v1/history";
        let histOk = true;
        hist = await apiJson(histUrl + "?compact=true", { signal: req.signal }).catch((err) => {
          if (isAbortError(err)) throw err;
          histOk = false;
          return { samples: [], source_status: {} };
        });
        if (req.isStale()) return isRunning;
        if (histOk && isImmutableHistory && Array.isArray(hist?.samples)) {
          setCachedEntry(state.caches.runHistory, ctxRunId, hist);
        }
      }
      const rawSamples = Array.isArray(hist.samples) ? hist.samples : [];
      const samples = rawSamples.slice(-MAX_CHART_SAMPLES);

      const liveChartsDetails = qs("#live-charts-panel");
      if (liveChartsDetails && isRunning && !liveChartsDetails.open) {
        liveChartsDetails.open = true;
      }
      setText("#sample-meta-badge", isRunning ? `实时采集中 · ${rawSamples.length} 点` : rawSamples.length ? `已缓存 ${rawSamples.length} 点` : "待命 · 自动展开");
      if (liveChartsDetails?.open) drawCharts(samples);

      const latestSample = samples[samples.length - 1];
      const m = extractSampleMetrics(latestSample);
      const intervalMs = latestSample?.window_ms || hist.interval_ms || 2000;
      if (latestSample) {
        setKpiWithUnit("#kpi-cpu", m.cpuPct, 1, "%");
        setText("#kpi-cpu-sub", m.load1m != null ? `Load1m ${fmtNum(m.load1m, 2)} · ${rawSamples.length} 点 (${intervalMs}ms)` : `采样 ${rawSamples.length} 点`);
        if (m.rssMb != null) {
          setKpiWithUnit("#kpi-mem", m.rssMb, 0, "MB");
          setText("#kpi-mem-sub", `目标进程 RSS · 主机 ${fmtNum(m.memUsedPct, 1, "%")}`);
        } else {
          if (m.memUsedPct != null) setKpiWithUnit("#kpi-mem", m.memUsedPct, 1, "%");
          else setKpiWithUnit("#kpi-mem", m.memUsedMb, 0, "MB");
          setText("#kpi-mem-sub", m.memUsedMb != null ? `主机已用 ${fmtNum(m.memUsedMb, 0, "MB")} · Swap ${fmtNum(m.swapUsedMb, 0, "MB")}` : "Swap 与页缓存监测");
        }
        if (m.kvPct != null) {
          setKpiWithUnit("#kpi-kv", m.kvPct, 1, "%");
          setText("#kpi-kv-sub", `抢占增量: ${m.preempt == null ? "--" : m.preempt}`);
        } else if (m.gpuMemPct != null) {
          setKpiWithUnit("#kpi-kv", m.gpuMemPct, 1, "%");
          setText("#kpi-kv-sub", `GPU 显存使用率 · 核心 ${fmtNum(m.gpuUtilPct, 0, "%")}`);
        } else {
          setText("#kpi-kv", "--");
          setText("#kpi-kv-sub", "暂无 KV / 显存采样");
        }
      } else {
        setText("#kpi-cpu", "--");
        setText("#kpi-cpu-sub", "暂无采样数据");
        setText("#kpi-mem", "--");
        setText("#kpi-mem-sub", "暂无采样数据");
        setText("#kpi-kv", "--");
        setText("#kpi-kv-sub", "暂无 KV / 显存采样");
      }

      const collector = selectedRun?.sources?.sched || hist.source_status?.sched;
      const srcBox = qs("#sources");
      if (srcBox) {
        const srcStatus = { ...(latestSample?.source_status || hist.source_status || {}) };
        if (collector) srcStatus.sched = collector;
        const badges = Object.entries(srcStatus).map(([k, v]) => {
          if (k === "sched" && v?.phase) {
            const labels = { checking: "检查环境", waiting_for_model: "等待模型", attaching: "挂载中",
              verifying: "等待目标事件", running: "采集中", stopping: "停止中", completed: "已完成",
              failed: "采集失败", cancelled: "已取消", not_started: "未开始" };
            const degraded = v.quality?.status === "degraded";
            const tone = degraded || v.status === "failed" ? "pill-warn" : v.status === "ok" ? "pill-ok" : "pill-running";
            const label = degraded ? "证据不足" : labels[v.phase] || v.phase;
            const count = v.event_count == null ? "" : " · " + v.event_count + " 条";
            const badge = el("span", { class: "pill " + tone, text: "eBPF " + (v.probe_set || "") + " · " + label + count });
            badge.title = v.error || v.quality?.issues?.join("、") || (v.probes || []).join(" / ");
            return badge;
          }
          const st = typeof v === "string" ? v : v?.status || "unknown";
          if (k === "kv" && !isRunning && !ctxRunId && (st === "unavailable" || st === "failed")) {
            const badge = el("span", { class: "pill pill-neutral", text: "kv: 未运行推理" });
            badge.title = "当前无运行中推理服务，KV 指标通道待命";
            return badge;
          }
          return el("span", { class: `pill ${st === "ok" || st === "active" ? "pill-ok" : ""}`.trim(), text: `${k}: ${st}` });
        });
        if (!badges.length) badges.push(el("span", { class: "pill", text: `样本 ${rawSamples.length}` }));
        srcBox.replaceChildren(...badges);
      }

      const targetRunId = ctxRunId || state.runs[0]?.run_id;
      const trackedOpt = runningOpt || (!ctxRunId && !isRunning && optimizations.find(
        o => o.optimization_id && o.optimization_id === state.runs[0]?.optimization_id));
      const loopReportUrl = trackedOpt
        ? `/api/v1/optimizations/${encodeURIComponent(trackedOpt.optimization_id)}/report-view`
        : runningComp
        ? `/api/v1/comparisons/${encodeURIComponent(runningComp.comparison_id)}/report-view`
        : targetRunId
        ? `/api/v1/runs/${encodeURIComponent(targetRunId)}/report-view`
        : null;
      const loopRunKey = trackedOpt ? `optimization:${trackedOpt.optimization_id}` : state.activeJob
        ? `${state.activeJob.kind}:${state.activeJob.id}`
        : targetRunId
        ? `run:${targetRunId}`
        : "";
      const trendKey = state.runs.filter((run) => run.status === "completed").slice(0, 10)
        .map((run) => run.run_id).join("|");
      const needsTrend = state.monitorTrendKey !== trendKey || (isRunning && Date.now() - state.monitorTrendAt >= 30000);
      const reportKey = [loopReportUrl, trackedOpt?.status, trackedOpt?.rounds, runningRun?.run_id,
        runningRun?.phase, runningRun?.recorded_requests, runningComp?.status, runningComp?.completed_runs, state.runs[0]?.status].join("|");
      const cachedReport = !isRunning && loopRunKey ? getCachedEntry(state.caches.reportView, loopRunKey) : null;
      const refreshReport = Boolean(loopReportUrl) && !cachedReport && (
        state.monitorReportKey !== reportKey || (isRunning && Date.now() - state.monitorReportAt >= 5000)
      );
      const [trendRes, rvRes] = await Promise.allSettled([
        needsTrend ? apiJson("/api/v1/reports/trend?limit=10", { signal: req.signal }) : Promise.resolve(null),
        refreshReport ? apiJson(loopReportUrl, { signal: req.signal }) : Promise.resolve(null),
      ]);
      if (req.isStale()) return isRunning;

      if (trendRes.status === "fulfilled" && trendRes.value) {
        state.monitorTrendKey = trendKey;
        state.monitorTrendAt = Date.now();
        const trend = trendRes.value;
        renderHomeDeltaStrip(trend);
        const histCount = (trend.items || []).length;
        setText("#home-history-count", `${histCount} 条记录`);
        renderCollapsedHistoryRows(qs("#monitor-history-rows"), qs("#home-detail-drawer"), trend.items || []);
      }

      const rv = cachedReport || (rvRes.status === "fulfilled" ? rvRes.value : null);
      if (rv) {
        state.lastReportView = rv;
        state.lastReportViewKey = loopRunKey;
        if (rvRes.status === "fulfilled" && rvRes.value) {
          state.monitorReportKey = reportKey;
          state.monitorReportAt = Date.now();
          if (!isRunning && loopRunKey && isCacheableStatus(rv.basic?.status)) {
            setCachedEntry(state.caches.reportView, loopRunKey, rv);
          }
        }
      }

      const activeRv = rv || (state.lastReportViewKey === loopRunKey ? state.lastReportView : null);
      if (!refreshReport && !cachedReport && !isRunning && state.monitorReportKey === reportKey) {
        if (activeRv) {
          if (hasValidTimingSummary(activeRv.timing_summary)) {
            renderReuseBadge("#home-reuse-badge", activeRv.timing_summary, null);
            renderTimingSummary("#monitor-timing-strip", activeRv.timing_summary, {
              title: "最近运行阶段耗时拆解",
              phase: "",
              reusedServer: null,
            });
          }
          if (m.kvPct == null && m.gpuMemPct == null && activeRv.basic?.e2e_p95_ms != null) {
            setKpiWithUnit("#kpi-kv", activeRv.basic.e2e_p95_ms, 1, "ms");
            setText("#kpi-kv-sub", `待命 · 最近 E2E P95 (TTFT ${fmtNum(activeRv.basic.ttft_p95_ms, 1, "ms")})`);
          }
        }
        return isRunning;
      }

      if (rv || !loopReportUrl) renderTrials(qs("#home-trial"), rv, true);
      if (activeRv) {
        const dec = activeRv.basic?.final_decision || {};
        const decMeta = decisionBadgeMeta(dec.decision, dec.label || activeRv.basic?.status || "已完成");
        const kpiDecEl = qs("#kpi-decision");
        if (kpiDecEl) {
          kpiDecEl.textContent = decMeta.label;
          kpiDecEl.classList.toggle("is-muted", decMeta.label === "待评估");
        }
        setText("#kpi-decision-sub", buildDecisionSubText(activeRv, dec, decMeta));
        const reportTiming = (isRunning && hasValidTimingSummary(liveTiming))
          ? liveTiming
          : (hasValidTimingSummary(activeRv.timing_summary) ? activeRv.timing_summary : (isRunning ? liveTiming : null));
        const effectiveReused = isRunning ? liveReused : null;
        if (hasValidTimingSummary(reportTiming) || typeof effectiveReused === "boolean") {
          renderReuseBadge("#home-reuse-badge", reportTiming, effectiveReused);
          renderTimingSummary("#monitor-timing-strip", reportTiming, {
            title: isRunning ? "当前运行阶段耗时" : "最近运行阶段耗时拆解",
            phase: isRunning ? activePhase : "",
            reusedServer: effectiveReused,
          });
        } else if (!isRunning) {
          renderReuseBadge("#home-reuse-badge", null, null);
          renderTimingSummary("#monitor-timing-strip", null);
        }
        if (m.kvPct == null && m.gpuMemPct == null && activeRv.basic?.e2e_p95_ms != null) {
          setKpiWithUnit("#kpi-kv", activeRv.basic.e2e_p95_ms, 1, "ms");
          setText("#kpi-kv-sub", `待命 · 最近 E2E P95 (TTFT ${fmtNum(activeRv.basic.ttft_p95_ms, 1, "ms")})`);
        }
        renderLoopStages(activeRv.loop_stages || {}, {
          mode: "live",
          runKey: loopRunKey,
          decisionCode: dec.decision,
          lastRoundDecisionCode: dec.last_round_decision,
          isRunning,
          isCompleted: String(activeRv.basic?.status).toLowerCase() === "completed",
          activePhase: runningRun?.phase || runningComp?.phase || "",
          progressPct: activeRv.progress_pct,
          activeNode: activeRv.progress?.active_node,
          recordedRequests: activeRv.progress?.recorded_requests ?? runningRun?.recorded_requests,
          plannedRequests: activeRv.progress?.planned_requests ?? runningRun?.config?.requests,
          round: activeRv.round_progress?.current_round ?? activeRv.progress?.current_round ?? activeRv.progress?.finished_members,
          maxRounds: activeRv.round_progress?.max_rounds ?? activeRv.progress?.max_rounds ?? activeRv.progress?.total_members,
          rounds: activeRv.rounds || [],
          collector: runningRun?.sources?.sched,
          liveSources: latestSample?.source_status || hist.source_status || null,
        });
      } else {
        renderLoopStages({}, {
          mode: "live",
          runKey: loopRunKey,
          isRunning,
          activePhase: runningComp?.phase || "",
          collector: runningRun?.sources?.sched,
          liveSources: latestSample?.source_status || hist.source_status || null,
        });
      }
      return isRunning;
    } catch (err) {
      if (isAbortError(err) || req.isStale()) return Boolean(state.activeJob);
      setText("#sidebar-live-text", `刷新异常：${err.message}`);
      return false;
    }
  }

  async function refreshHomeTimeline() {
    const details = qs("#timeline-panel");
    if (!details || !details.open) return;
    const targetId = qs("#run-context")?.value || state.runs[0]?.run_id;
    if (!targetId) return;
    const targetRun = state.runs.find((r) => r.run_id === targetId);
    const tlKey = `${targetId}|${state.timelineCursor ?? ""}`;
    if (targetRun && !isActiveStatus(targetRun.status) && state.timelineLoadedKey === tlKey) {
      return;
    }
    const req = beginAbortableRequest("timeline");
    try {
      const qsCursor = state.timelineCursor != null ? `&cursor=${encodeURIComponent(state.timelineCursor)}` : "";
      const data = await apiJson(`/api/v1/runs/${encodeURIComponent(targetId)}/timeline?limit=${MAX_TIMELINE_ROWS}${qsCursor}`, {
        signal: req.signal,
      });
      if (req.isStale()) return;
      const events = Array.isArray(data.events) ? data.events.slice(0, MAX_TIMELINE_ROWS) : [];
      drawEvents(events);
      setText("#timeline-meta", `运行 ${targetId} · 共 ${data.total_events ?? 0} 条融合事件`);
      const tbody = qs("#timeline-rows");
      if (tbody) {
        tbody.replaceChildren(
          ...events.map((ev) => {
            const safeEv = ev || {};
            const detailStr = JSON.stringify(safeEv.data || safeEv.payload || safeEv.summary || {});
            return el("tr", {}, [
              el("td", { class: "mono", text: String(safeEv.timestamp ?? safeEv.ts ?? safeEv.timestamp_ns ?? "-") }),
              el("td", { text: safeEv.layer || safeEv.source || "-" }),
              el("td", { class: "mono", text: safeEv.metric || safeEv.event_type || safeEv.kind || "-" }),
              el("td", { text: detailStr.length > 240 ? `${detailStr.slice(0, 239)}…` : detailStr }),
            ]);
          })
        );
      }
      state.timelineLoadedKey = tlKey;
      const prevBtn = qs("#timeline-prev-btn");
      if (prevBtn) {
        prevBtn.disabled = data.previous_cursor == null;
        prevBtn.onclick = () => {
          if (data.previous_cursor == null) return;
          state.timelineCursor = data.previous_cursor;
          state.timelineLoadedKey = "";
          refreshHomeTimeline();
        };
      }
      const nextBtn = qs("#timeline-next-btn");
      if (nextBtn) {
        nextBtn.disabled = data.next_cursor == null;
        nextBtn.onclick = () => {
          if (data.next_cursor == null) return;
          state.timelineCursor = data.next_cursor;
          state.timelineLoadedKey = "";
          refreshHomeTimeline();
        };
      }
    } catch (err) {
      if (isAbortError(err) || req.isStale()) return;
      setText("#timeline-meta", `加载时间线失败：${err.message}`);
    }
  }

  async function initMonitorHome() {
    try {
      const preset = await apiJson("/api/v1/launch-preset");
      state.preset = preset;
      setText("#home-preset-badge", mapPresetLabel(preset.mode));
      const cfg = preset.mode === "fixed_comparison" ? preset.comparison_config?.base_config || preset.run_config : preset.run_config;
      state.capacityError = capacityWarning(cfg, true);
      setText("#home-preset-summary", state.capacityError || summarizePreset(preset));
      if (state.capacityError) {
        qs("#home-launch-btn").disabled = true;
        qs("#home-preset-summary").className = "text-sm text-alert";
        qs("#home-preset-summary").title = capacityWarning(cfg);
      }
    } catch {
      setText("#home-preset-badge", "单次优化");
      setText("#home-preset-summary", "使用默认实验参数配置");
    }

    bindLoopInteractions(() => qs("#run-context")?.value || state.runs[0]?.run_id || "");

    qs("#home-launch-btn")?.addEventListener("click", async () => {
      if (state.activeJob) return;
      const btn = qs("#home-launch-btn");
      btn.disabled = true;
      try {
        const preset = state.preset || (await apiJson("/api/v1/launch-preset"));
        if (preset.mode === "long_auto_loop") {
          const opt = preset.optimization_options || {};
          const res = await apiJson("/api/v1/optimizations", {
            method: "POST",
            body: JSON.stringify({ config: preset.run_config || {}, options: opt }),
          });
          showToast("#home-action-toast", `已启动真实闭环自适应优化：${res.optimization_id}`);
        } else if (preset.mode === "fixed_comparison") {
          const body = { ...(preset.comparison_config || {}) };
          if (!body.base_config) body.base_config = preset.run_config || {};
          const comp = await apiJson("/api/v1/comparisons", { method: "POST", body: JSON.stringify(body) });
          showToast("#home-action-toast", `已按“${mapPresetLabel(preset.mode)}”启动对照实验：${comp.comparison_id}`);
        } else {
          const run = await apiJson("/api/v1/runs", {
            method: "POST",
            body: JSON.stringify(preset.run_config || {}),
          });
          showToast("#home-action-toast", `已启动实时实验：${run.run_id}`);
        }
        await refreshMonitorTick(null, { force: true });
      } catch (err) {
        showToast("#home-action-toast", `启动失败：${err.message}`);
        btn.disabled = false;
      }
    });

    qs("#home-pause-btn")?.addEventListener("click", (ev) => {
      if (!state.activeJob || state.activeJob.kind !== "optimization") return;
      withButtonBusy(ev.currentTarget, async () => {
        try {
          await apiJson(`/api/v1/optimizations/${encodeURIComponent(state.activeJob.id)}/pause`, { method: "POST" });
          showToast("#home-action-toast", `已请求暂停闭环（当前子实验完成后保存检查点）：${state.activeJob.id}`);
          await refreshMonitorTick(null, { force: true });
        } catch (err) {
          showToast("#home-action-toast", `暂停失败：${err.message}`);
        }
      });
    });

    qs("#home-resume-btn")?.addEventListener("click", (ev) => {
      if (!state.resumableOpt) return;
      const optId = state.resumableOpt.optimization_id;
      withButtonBusy(ev.currentTarget, async () => {
        try {
          const res = await apiJson(`/api/v1/optimizations/${encodeURIComponent(optId)}/resume`, { method: "POST" });
          state.caches.reportView.delete(`optimization:${optId}`);
          showToast("#home-action-toast", `已从检查点断点恢复闭环：${res.optimization_id}`);
          await refreshMonitorTick(null, { force: true });
        } catch (err) {
          showToast("#home-action-toast", `断点续跑失败：${err.message}`);
        }
      });
    });

    qs("#home-stop-btn")?.addEventListener("click", (ev) => {
      if (!state.activeJob) return;
      const btn = ev.currentTarget;
      withButtonBusy(btn, async () => {
        try {
          const url =
            state.activeJob.kind === "optimization"
              ? `/api/v1/optimizations/${encodeURIComponent(state.activeJob.id)}/cancel`
              : state.activeJob.kind === "comparison"
              ? `/api/v1/comparisons/${encodeURIComponent(state.activeJob.id)}/stop`
              : `/api/v1/runs/${encodeURIComponent(state.activeJob.id)}/stop`;
          await apiJson(url, { method: "POST" });
          showToast("#home-action-toast", `已发送停止请求：${state.activeJob.id}`);
          await refreshMonitorTick(null, { force: true });
        } catch (err) {
          showToast("#home-action-toast", `停止失败：${err.message}`);
        }
      }).finally(() => {
        if (btn) btn.disabled = !state.activeJob;
      });
    });

    qs("#run-context")?.addEventListener("change", () => {
      state.timelineCursor = null;
      state.timelineLoadedKey = "";
      refreshMonitorTick(null, { force: true });
      refreshHomeTimeline();
    });

    qs("#live-charts-panel")?.addEventListener("toggle", () => {
      if (qs("#live-charts-panel")?.open) refreshMonitorTick(null, { force: true });
    });

    qs("#timeline-panel")?.addEventListener("toggle", refreshHomeTimeline);

    let stream = null, lastIdleRefresh = 0, isConnected = false;
    function armFallback(delay) {
      window.clearTimeout(state.monitorTimer);
      state.monitorTimer = null;
      if (!document.hidden && isConnected) state.monitorTimer = window.setTimeout(poll, delay);
    }

    async function poll() {
      if (document.hidden || !isConnected) return;
      const running = await refreshMonitorTick();
      if (document.hidden || !isConnected) return;
      armFallback(stream?.readyState === 1 ? 7500 : running ? 1500 : 10000);
    }

    function disconnect() {
      isConnected = false;
      window.clearTimeout(state.monitorTimer);
      state.monitorTimer = null;
      abortRequestKey("monitorTick");
      stopLoopPacerTimer();
      stopCollectSubLoop();
      stream?.close();
      stream = null;
    }

    function connect() {
      if (document.hidden || isConnected) return;
      isConnected = true;
      window.clearTimeout(state.monitorTimer);
      state.monitorTimer = null;
      poll();
      syncCollectSubLoop();
      if (typeof window.EventSource !== "function") return;
      try {
        const es = new EventSource("/api/v1/events/stream?interval_ms=2500&dashboard=true");
        stream = es;
        es.onmessage = ev => {
          if (stream !== es || document.hidden || !isConnected) return;
          try {
            const data = JSON.parse(ev.data);
            if (!data.overview) return;
            armFallback(7500);
            const hasActiveSseTask = handleMonitorSsePayload(data);
            if (!hasActiveSseTask && !state.activeJob) {
              if (Date.now() - lastIdleRefresh < 10000) return;
              lastIdleRefresh = Date.now();
            }
            refreshMonitorTick(data.overview);
          } catch { /* The watchdog polls if valid events stop. */ }
        };
        es.onerror = () => { if (stream === es && isConnected) armFallback(1500); };
      } catch { /* Unsupported EventSource falls back to polling. */ }
    }

    document.addEventListener("visibilitychange", () => document.hidden ? disconnect() : connect());
    window.addEventListener("pagehide", disconnect);
    window.addEventListener("pageshow", ev => { if (ev.persisted) connect(); });
    connect();
  }

  // ---------- Trend & Report Page ----------

  function findComparabilityGroupForRun(groups, run, currentItems = []) {
    if (!Array.isArray(groups) || !groups.length || !run) return "";
    const runId = typeof run === "string" ? run : (run.run_id || run.id || "");
    if (runId && Array.isArray(currentItems) && currentItems.some((it) => it && it.run_id === runId)) {
      return "";
    }
    if (runId) {
      const direct = groups.find(
        (g) => g && (g.latest_run_id === runId || (Array.isArray(g.run_ids) && g.run_ids.includes(runId)))
      );
      if (direct?.key) return direct.key;
    }
    const cfg = typeof run === "object" ? (run.config || run) : null;
    if (!cfg || typeof cfg !== "object") return "";
    const baseName = (p) => String(p || "").replace(/[\\/]+$/, "").split(/[\\/]/).pop() || "";
    const modelName = baseName(cfg.model_path);
    const workloadName = baseName(cfg.workload_path);
    const req = cfg.requests ?? cfg.planned_requests;
    const conc = cfg.concurrency;
    const tok = cfg.max_tokens;
    const len = cfg.max_model_len;
    const gpu = cfg.gpu_kv_blocks;
    const thinkingOff = Boolean(cfg.disable_thinking);

    let bestKey = "";
    let bestScore = 0;
    for (const g of groups) {
      if (!g || !g.key) continue;
      const parts = String(g.key).split("|");
      const gModel = parts[0] || "";
      const gWorkload = parts[1] || "";
      const kv = {};
      for (const part of parts.slice(2)) {
        const eq = part.indexOf("=");
        if (eq > 0) kv[part.slice(0, eq)] = part.slice(eq + 1);
      }
      if (modelName && gModel && gModel !== modelName) continue;
      if (workloadName && gWorkload && gWorkload !== workloadName) continue;
      if (req != null && kv.req != null && String(kv.req) !== String(req)) continue;
      let score = 0;
      if (modelName && gModel === modelName) score += 6;
      if (workloadName && gWorkload === workloadName) score += 6;
      if (req != null && kv.req != null && String(kv.req) === String(req)) score += 10;
      if (conc != null && kv.conc != null && String(kv.conc) === String(conc)) score += 4;
      if (gpu != null && kv.gpu != null && String(kv.gpu) === String(gpu)) score += 4;
      if (tok != null && kv.tok != null && String(kv.tok) === String(tok)) score += 3;
      if (len != null && kv.len != null && String(kv.len) === String(len)) score += 3;
      if (Boolean(kv.thinking === "off") === thinkingOff) score += 2;
      if (score > bestScore) {
        bestScore = score;
        bestKey = g.key;
      }
    }
    return bestKey;
  }

  function normalizeManualDecisions(source) {
    if (!source || typeof source !== "object") return [];
    const raw = source.manual_decisions ?? source.summary?.manual_decisions ?? source.decision_record?.manual_decisions;
    const items = [];
    const pushItem = (rec, fallbackProfile = "") => {
      if (!rec || typeof rec !== "object") return;
      const profile = rec.trace_profile || rec.profile || fallbackProfile || "";
      if (!profile && !rec.outcome && !rec.reason) return;
      items.push({
        profile: profile || "-",
        outcome: rec.outcome || "-",
        reason: rec.reason || "",
        recorded_at_utc: rec.recorded_at_utc || "",
        candidate_policy: rec.candidate_policy || "",
        origin: rec.origin || "manual",
      });
    };
    if (Array.isArray(raw)) {
      raw.forEach((rec) => pushItem(rec));
    } else if (raw && typeof raw === "object") {
      Object.entries(raw).forEach(([profile, rec]) => pushItem(rec, profile));
    }
    const order = { off: 0, sampling: 1, ebpf: 2 };
    items.sort((a, b) => (order[a.profile] ?? 9) - (order[b.profile] ?? 9) || a.profile.localeCompare(b.profile));
    return items;
  }

  async function resolveManualDecisions(source, signal) {
    const direct = normalizeManualDecisions(source);
    if (direct.length) return direct;
    const links = source?.decisions;
    if (!links || typeof links !== "object") return [];
    const entries = Object.entries(links);
    if (!entries.length) return [];
    const fetched = await Promise.all(
      entries.map(async ([profile, val]) => {
        if (val && typeof val === "object") return [profile, val];
        if (typeof val !== "string" || !val) return [profile, null];
        try {
          const rec = await apiJson(val, { signal });
          return [profile, rec];
        } catch {
          return [profile, null];
        }
      })
    );
    const map = {};
    for (const [profile, rec] of fetched) {
      if (rec && typeof rec === "object") map[profile] = rec;
    }
    return normalizeManualDecisions({ manual_decisions: map });
  }

  function extractComparisonChoices(source) {
    const profiles = new Set();
    const candidates = new Set();
    const cfg = source?.manifest?.config || source?.config || {};
    if (Array.isArray(cfg.trace_profiles)) cfg.trace_profiles.forEach((p) => p && profiles.add(p));
    if (Array.isArray(cfg.policies)) cfg.policies.forEach((p) => p && p !== "gpu_only" && candidates.add(p));
    const basicTrace = source?.basic?.trace_profile;
    if (typeof basicTrace === "string" && basicTrace) {
      splitCsv(basicTrace).forEach((p) => profiles.add(p));
    }
    const cells = source?.summary?.cells || {};
    Object.values(cells).forEach((c) => {
      if (c?.trace_profile) profiles.add(c.trace_profile);
      if (c?.policy && c.policy !== "gpu_only") candidates.add(c.policy);
    });
    const members = source?.manifest?.members || [];
    members.forEach((m) => {
      if (m?.trace_profile) profiles.add(m.trace_profile);
      if (m?.policy && m.policy !== "gpu_only") candidates.add(m.policy);
    });
    return {
      profiles: profiles.size ? Array.from(profiles) : ["off", "sampling", "ebpf"],
      candidatePolicies: Array.from(candidates),
    };
  }

  function formatManualOutcomeMeta(outcome) {
    const o = String(outcome || "").toLowerCase();
    if (o === "adopt" || o === "accept") return { text: `采纳 (${o})`, pillClass: "pill-ok" };
    if (o === "rollback") return { text: "回退 (rollback)", pillClass: "pill-alert" };
    if (o === "inconclusive") return { text: "暂缓/待定 (inconclusive)", pillClass: "pill-warn" };
    return { text: outcome || "-", pillClass: "pill-neutral" };
  }

  function renderManualDecisionsPanel(container, { comparisonId, decisions = [], profiles = [], candidatePolicies = [], onSaved, countSelector = null } = {}) {
    if (!container) return;
    if (!comparisonId) {
      container.hidden = true;
      container.replaceChildren?.();
      if (countSelector) setText(countSelector, "0 条");
      return;
    }
    container.hidden = false;
    if (countSelector) setText(countSelector, `${decisions.length} 条`);

    const profileList = profiles.length ? profiles : ["off", "sampling", "ebpf"];
    const listEl = el("div", { class: "manual-decision-list" },
      decisions.length
        ? decisions.map((d) => {
            const meta = formatManualOutcomeMeta(d.outcome);
            return el("div", { class: "manual-decision-item" }, [
              el("div", { class: "flex-between flex-wrap" }, [
                el("div", { class: "flex-row gap-sm" }, [
                  el("span", { class: "pill pill-neutral mono", text: d.profile }),
                  el("span", { class: `pill ${meta.pillClass}`, text: meta.text }),
                  d.candidate_policy ? el("span", { class: "pill", text: d.candidate_policy }) : null,
                ].filter(Boolean)),
                el("span", { class: "text-xs text-muted mono", text: d.recorded_at_utc || "" }),
              ]),
              el("div", { class: "text-sm", text: d.reason || "—" }),
            ]);
          })
        : [el("div", { class: "section-sub", text: "暂无已保存的人工决策记录，可在下方录入。" })]
    );

    const profileSelect = el("select", { class: "glass-select", "aria-label": "Trace 规格", "data-role": "md-profile" },
      profileList.map((p) => el("option", { value: p, text: p }))
    );
    const candidateSelect = candidatePolicies.length > 1
      ? el("select", { class: "glass-select", "aria-label": "候选策略", "data-role": "md-candidate" },
          candidatePolicies.map((p) => el("option", { value: p, text: p })))
      : null;
    const outcomeSelect = el("select", { class: "glass-select", "aria-label": "人工决策结论", "data-role": "md-outcome" }, [
      el("option", { value: "adopt", text: "采纳候选 (adopt)" }),
      el("option", { value: "rollback", text: "回退基线 (rollback)" }),
      el("option", { value: "inconclusive", text: "暂缓/待定 (inconclusive)" }),
    ]);
    const reasonInput = el("input", {
      type: "text",
      class: "glass-input manual-decision-reason",
      placeholder: "填写人工决策原因（必填）…",
      "aria-label": "人工决策原因",
      "data-role": "md-reason",
    });
    const submitBtn = el("button", { type: "submit", class: "btn btn-sm btn-primary", text: "保存人工决策" });
    const statusEl = el("div", { class: "manual-decision-status text-xs", role: "status", hidden: true });

    const formEl = el("form", { class: "manual-decision-form" }, [
      profileSelect,
      candidateSelect,
      outcomeSelect,
      reasonInput,
      submitBtn,
    ].filter(Boolean));

    formEl.addEventListener("submit", (ev) => {
      ev.preventDefault();
      const profile = profileSelect.value || profileList[0] || "sampling";
      const outcome = outcomeSelect.value || "adopt";
      const reason = String(reasonInput.value || "").trim();
      const candidatePolicy = candidateSelect ? candidateSelect.value : (candidatePolicies.length === 1 ? candidatePolicies[0] : undefined);
      if (!reason) {
        statusEl.hidden = false;
        statusEl.className = "manual-decision-status text-xs text-alert";
        statusEl.textContent = "请先填写人工决策原因。";
        reasonInput.focus?.();
        return;
      }
      withButtonBusy(submitBtn, async () => {
        statusEl.hidden = false;
        statusEl.className = "manual-decision-status text-xs text-muted";
        statusEl.textContent = `正在保存 ${profile} 人工决策…`;
        const body = { outcome, reason, ...(candidatePolicy ? { candidate_policy: candidatePolicy } : {}) };
        const putUrl = `/api/v1/comparisons/${encodeURIComponent(comparisonId)}/decisions/${encodeURIComponent(profile)}`;
        try {
          let saved;
          try {
            saved = await apiJson(putUrl, { method: "PUT", body: JSON.stringify(body) });
          } catch (err) {
            if (outcome === "adopt" && /accept|literal|outcome|422/i.test(String(err?.message || ""))) {
              saved = await apiJson(putUrl, { method: "PUT", body: JSON.stringify({ ...body, outcome: "accept" }) });
            } else {
              throw err;
            }
          }
          state.caches.comparison.delete(comparisonId);
          state.caches.reportView.delete(`comparison:${comparisonId}`);
          reasonInput.value = "";
          statusEl.className = "manual-decision-status text-xs text-ok";
          statusEl.textContent = `已保存 ${profile} 人工决策（${saved?.outcome || outcome}）。`;
          if (typeof onSaved === "function") await onSaved(saved);
        } catch (err) {
          statusEl.className = "manual-decision-status text-xs text-alert";
          statusEl.textContent = `保存失败：${err.message}`;
        }
      });
    });

    const headerEl = countSelector
      ? null
      : el("div", { class: "flex-between flex-wrap" }, [
          el("strong", { class: "text-sm", text: `人工决策记录 · ${comparisonId}` }),
          el("span", { class: "pill pill-neutral", text: `${decisions.length} 条` }),
        ]);

    container.replaceChildren(...[headerEl, listEl, formEl, statusEl].filter(Boolean));
  }

  async function loadTrendSection(opts = {}) {
    const req = beginAbortableRequest("trend");
    const limit = Number(qs("#trend-limit")?.value || 10);
    const groupBy = qs("#trend-group-by")?.value || "";
    const compSelect = qs("#trend-comparability-group");
    const compGroup = opts.forceGroup !== undefined ? opts.forceGroup : (compSelect?.value || "");
    const qsGroup = groupBy ? `&group_by=${encodeURIComponent(groupBy)}` : "";
    const qsComp = compGroup ? `&comparability_group=${encodeURIComponent(compGroup)}` : "";
    const task = state.reportKind === "optimization" ? state.selectedOptimizationId : "";
    const qsTask = task ? `&optimization_id=${encodeURIComponent(task)}` : "";
    let trend;
    try {
      trend = await apiJson(`/api/v1/reports/trend?limit=${limit}${qsGroup}${qsComp}${qsTask}`, { signal: req.signal });
    } catch (err) {
      if (isAbortError(err) || req.isStale()) return;
      throw err;
    }
    if (req.isStale()) return;

    if (
      !opts.skipAutoAlign &&
      !state.userPickedTrendGroup &&
      state.reportKind === "run" &&
      state.selectedRunId &&
      Array.isArray(trend.comparability_groups) &&
      trend.comparability_groups.length
    ) {
      const selectedRunObj = state.runs.find((r) => r.run_id === state.selectedRunId) || { run_id: state.selectedRunId };
      const matchedKey = findComparabilityGroupForRun(trend.comparability_groups, selectedRunObj, trend.items || []);
      if (matchedKey && matchedKey !== trend.comparability_group) {
        if (compSelect) {
          compSelect.replaceChildren(
            ...trend.comparability_groups.map((g) => {
              const opt = el("option", { value: g.key, text: `${g.label} (${g.count}次)` });
              if (g.key === matchedKey) opt.selected = true;
              return opt;
            })
          );
          compSelect.value = matchedKey;
        }
        return loadTrendSection({ skipAutoAlign: true, forceGroup: matchedKey });
      }
    }

    state.trendData = trend;
    if (compSelect && Array.isArray(trend.comparability_groups)) {
      const currentKey = trend.comparability_group || "";
      compSelect.replaceChildren(
        ...trend.comparability_groups.map((g) => {
          const opt = el("option", { value: g.key, text: `${g.label} (${g.count}次)` });
          if (g.key === currentKey) opt.selected = true;
          return opt;
        })
      );
      if (!trend.comparability_groups.length) {
        compSelect.replaceChildren(el("option", { value: "", text: "暂无已完成分组" }));
      }
      compSelect.title = compSelect.options[compSelect.selectedIndex]?.textContent || "";
    }
    setText("#trend-formula", trend.formula || "由 E2E P95、TTFT P95 与吞吐量量化合成综合得分");

    const badges = qs("#trend-badges");
    if (badges) {
      const prevPct = trend.latest_vs_previous_pct;
      const basePct = trend.latest_vs_baseline_pct;
      const badgeNodes = [
        trend.comparability_label ? el("span", { class: "pill pill-info", text: `同条件分组：${trend.comparability_label}` }) : null,
        el("span", { class: "pill", text: `同组样本 ${trend.count ?? 0}` }),
        trend.other_groups_count ? el("span", { class: "pill", text: `已隔离其他条件 ${trend.other_groups_count} 次` }) : null,
        trend.excluded_count
          ? el("a", {
              class: "pill",
              href: "/runs",
              title: JSON.stringify(trend.excluded_reasons || {}),
              text: `已过滤 ${trend.excluded_count} 条未完成`,
            })
          : null,
        el("span", {
          class: `pill ${prevPct == null ? "pill-neutral" : prevPct >= 0 ? "pill-ok" : "pill-alert"}`,
          text: `较上次 ${fmtSignedPct(prevPct)}`,
        }),
        el("span", {
          class: `pill ${basePct == null ? "pill-neutral" : basePct >= 0 ? "pill-ok" : "pill-warn"}`,
          text: `较基线 ${fmtSignedPct(basePct)}`,
        }),
        trend.best_run_id ? el("span", { class: "pill pill-info", text: `历史最佳 ${trend.best_run_id}` }) : null,
      ].filter(Boolean);
      badges.replaceChildren(...badgeNodes);
    }

    const groupBox = qs("#trend-group-summary");
    if (groupBox) {
      const grpList = Array.isArray(trend.grouped_summary) ? trend.grouped_summary : [];
      if (trend.group_by && grpList.length) {
        groupBox.hidden = false;
        groupBox.replaceChildren(
          el("div", { class: "field-label mb-2", text: `参数敏感度聚合 (${trend.group_by})` }),
          el("div", { class: "grid-4" }, grpList.slice(0, 8).map((g) =>
            el("div", { class: "kpi-tile" }, [
              el("span", { class: "kpi-label", text: `${trend.group_by} = ${g.value ?? "-"}` }),
              el("span", { class: "kpi-value kpi-value--text", text: `均分 ${fmtNum(g.avg_score, 1)}` }),
              el("span", { class: "kpi-sub", text: `${g.count} 次 · E2E ${fmtNum(g.avg_e2e_p95_ms, 0, "ms")} · ${fmtNum(g.avg_throughput_tok_s, 1)} tok/s` }),
            ])
          ))
        );
      } else {
        groupBox.hidden = true;
      }
    }

    drawTrendChart(trend);
    bindTrendInteractions();
    setText("#rpt-history-count", `${(trend.items || []).length} 条记录`);
    renderCollapsedHistoryRows(qs("#rpt-history-rows"), qs("#rpt-row-drawer"), trend.items || [], state.selectedRunId);
  }

  async function loadSelectedReportView(kind, id) {
    if (!id) return;
    const req = beginAbortableRequest("report");
    const cacheKey = `${kind}:${id}`;
    const cachedBundle = getCachedEntry(state.caches.reportView, cacheKey);
    const url =
      kind === "comparison"
        ? `/api/v1/comparisons/${encodeURIComponent(id)}/report-view`
        : kind === "optimization"
        ? `/api/v1/optimizations/${encodeURIComponent(id)}/report-view`
        : `/api/v1/runs/${encodeURIComponent(id)}/report-view`;
    let rv = cachedBundle?.rv || null;
    if (!rv) {
      try {
        rv = await apiJson(url, { signal: req.signal });
      } catch (err) {
        if (isAbortError(err) || req.isStale()) return;
        throw err;
      }
      if (req.isStale()) return;
    }
    const basic = rv.basic || {};
    const decision = basic.final_decision || {};

    setText("#rpt-strategy", cacheLabel(basic));
    const gpu = basic.gpu_cache;
    const blocks = gpu?.evicted_blocks == null ? "" : ` · GPU 命中 ${gpu.prefix_block_hits} 块 · 淘汰 ${gpu.evicted_blocks} 块`;
    const kindLabel = rv.kind === "comparison" ? "对照批次" : rv.kind === "optimization" ? "闭环优化" : "单次运行";
    setText("#rpt-context-sub", `${kindLabel} · ${basic.trace_profile || "-"} · 状态 ${basic.status || "-"}${blocks}`);
    setKpiWithUnit("#rpt-e2e", basic.e2e_p95_ms, 1, "ms");
    setText("#rpt-ttft-sub", `TTFT P95: ${fmtNum(basic.ttft_p95_ms, 1, "ms")}`);
    setKpiWithUnit("#rpt-tps", basic.throughput_tok_s, 1, "tok/s");
    if (rv.kind === "optimization") {
      const rp = rv.round_progress || {};
      setText("#rpt-req-sub", `子实验 ${rp.completed_runs ?? 0} / ${rp.total_runs ?? 0} · 轮次 ${rp.current_round ?? 0}/${rp.max_rounds ?? 0}`);
    } else {
      setText("#rpt-req-sub", `成功 ${basic.successful_requests ?? "--"} / 计划 ${basic.planned_requests ?? "--"}`);
    }
    applyDecisionBadge("#rpt-decision-badge", decision.decision, decision.label || "");
    setText("#rpt-decision-summary", decision.summary || "--");
    renderReportMetricsPanel(rv);
    renderTrials(qs("#rpt-window-selection"), rv);

    const mdSection = qs("#rpt-manual-decisions-section");
    const mdBox = qs("#rpt-manual-decisions");
    if (mdSection && mdBox) {
      if (kind === "comparison") {
        mdSection.hidden = false;
        let compMeta = state.comparisons.find((c) => c.comparison_id === id) || null;
        let manualSource = rv;
        if (rv.manual_decisions === undefined) {
          const fetchedComp = await apiJson(`/api/v1/comparisons/${encodeURIComponent(id)}`, { signal: req.signal }).catch(() => null);
          if (req.isStale()) return;
          if (fetchedComp) {
            compMeta = fetchedComp;
            manualSource = fetchedComp;
          }
        }
        const manualList = await resolveManualDecisions(manualSource, req.signal);
        if (req.isStale()) return;
        const choices = extractComparisonChoices(compMeta || rv);
        renderManualDecisionsPanel(mdBox, {
          comparisonId: id,
          decisions: manualList,
          profiles: choices.profiles,
          candidatePolicies: choices.candidatePolicies,
          countSelector: "#rpt-manual-decisions-count",
          onSaved: async () => {
            state.caches.reportView.delete(`comparison:${id}`);
            await loadSelectedReportView("comparison", id);
          },
        });
      } else {
        mdSection.hidden = true;
        mdBox.replaceChildren?.();
      }
    }

    const openHtml = qs("#rpt-open-html");
    if (openHtml) {
      const htmlUrl = rv.urls?.report_html;
      const htmlAvail = Boolean(htmlUrl) && rv.urls?.report_html_available !== false;
      openHtml.hidden = !htmlAvail;
      if (htmlAvail) {
        openHtml.href = htmlUrl;
        openHtml.removeAttribute("aria-disabled");
      } else {
        openHtml.href = "#";
        openHtml.setAttribute("aria-disabled", "true");
      }
    }
    if (rv.urls) {
      const dlMd = qs("#rpt-dl-md");
      const dlJson = qs("#rpt-dl-json");
      if (dlMd && rv.urls.report_md) dlMd.href = rv.urls.report_md;
      if (dlJson && rv.urls.decision_json) dlJson.href = rv.urls.decision_json;
    }

    const issues = Array.isArray(rv.issues) ? rv.issues.map(formatIssue) : [];
    setText("#rpt-issue-count", `${issues.length} 项`);
    const issueBox = qs("#rpt-issues");
    if (issueBox) {
      issueBox.replaceChildren(
        ...(issues.length
          ? issues.map((iss) =>
              el("div", { class: `issue-item ${iss.severity || "info"}` }, [
                el("div", { class: "flex-between" }, [
                  el("strong", { class: "text-sm text-strong", title: iss.diagnosisCode, text: iss.title || "问题" }),
                  iss.diagnosisCode ? null : el("span", { class: "mono section-sub", text: fmtCompactVal(iss.value ?? iss.source ?? "") }),
                ]),
                el("span", { class: "section-sub", text: iss.detail || "" }),
              ])
            )
          : [el("div", { class: "issue-item info", text: "未检测到性能异常、SLO 越限或退化告警。" })])
      );
    }

    drawReportChart(rv);

    const diffBox = qs("#rpt-diff-box");
    if (diffBox) {
      const changed = (rv.config_diff || []).filter((d) => d.changed);
      const children = [el("div", { class: "field-label mb-2", text: "参数变更与收益摘要" })];
      if (changed.length) {
        children.push(
          el("div", { class: "flex-wrap gap-sm" }, changed.map((d) =>
            el("span", { class: "pill", text: `${d.label || d.field}: ${fmtCompactVal(d.baseline)} → ${fmtCompactVal(d.current)}` })
          ))
        );
      } else {
        const cfgPrefix = rv.kind === "optimization" && rv.exploration ? "当前探索暂优配置" : "当前最佳配置";
        children.push(
          el("span", { class: "section-sub", text: rv.kind === "optimization" ? `${cfgPrefix}：${cacheLabel(basic)} (并发 ${basic.concurrency ?? 1} · GPU ${basic.gpu_kv_blocks ?? "-"} / CPU ${basic.cpu_kv_blocks ?? "-"})` : "与对照基线参数配置完全一致。" })
        );
      }
      if (rv.kind === "optimization" && Array.isArray(rv.rounds) && rv.rounds.length) {
        const lr = rv.rounds[rv.rounds.length - 1];
        const deltaPills = [];
        if (lr.vs_baseline) {
          const t = fmtSignedPct(lr.vs_baseline.ttft_p95_gain_pct, 2, null);
          const th = fmtSignedPct(lr.vs_baseline.throughput_gain_pct, 2, null);
          if (t || th) deltaPills.push(`相对本轮基线：TTFT ${t ?? "--"} · 吞吐 ${th ?? "--"}`);
        }
        if (lr.vs_initial) {
          const t = fmtSignedPct(lr.vs_initial.ttft_p95_gain_pct, 2, null);
          const th = fmtSignedPct(lr.vs_initial.throughput_gain_pct, 2, null);
          if (t || th) deltaPills.push(`相对初始配置：TTFT ${t ?? "--"} · 吞吐 ${th ?? "--"}`);
        }
        if (deltaPills.length) {
          children.push(el("div", { class: "flex-wrap gap-sm mt-2" }, deltaPills.map((txt) => el("span", { class: "pill", text: txt }))));
        }
        if (lr.sample_limitation) {
          children.push(el("div", { class: "section-sub mt-2", text: lr.sample_limitation }));
        }
      }
      if (rv.kind === "optimization" && Array.isArray(rv.diagnostics) && rv.diagnostics.length) {
        children.push(
          el("div", { class: "flex-wrap gap-sm mt-2" }, rv.diagnostics.slice(-3).map((d) =>
            el("span", { class: "pill", text: `诊断动作：${d.note || d.action || d.kind}` })
          ))
        );
      }
      diffBox.replaceChildren(...children);
    }

    renderLoopStages(rv.loop_stages || {}, {
      mode: "static",
      progressPct: rv.progress_pct,
      decisionCode: decision.decision,
      isRunning: String(basic.status).toLowerCase() === "running",
      isCompleted: String(basic.status).toLowerCase() === "completed",
      round: rv.round_progress?.current_round ?? rv.progress?.finished_members,
      maxRounds: rv.round_progress?.max_rounds ?? rv.progress?.total_members,
      rounds: rv.rounds || [],
    });

    let decRecord = cachedBundle?.decRecord;
    if (kind === "optimization") {
      decRecord = {
        record_id: id,
        strategy_id: basic.strategy_id,
        strategy_name: basic.strategy_name,
        gpu_policy: basic.gpu_policy,
        final_decision: decision,
        config_diff: rv.config_diff || [],
        metric_changes: rv.metric_changes || [],
      };
      renderDecisionCard(qs("#rpt-decision-card"), decRecord);
    } else if (decRecord !== undefined) {
      renderDecisionCard(qs("#rpt-decision-card"), decRecord);
    } else {
      const decUrl =
        kind === "comparison"
          ? `/api/v1/comparisons/${encodeURIComponent(id)}/decision`
          : `/api/v1/runs/${encodeURIComponent(id)}/decision`;
      try {
        const decPayload = await apiJson(decUrl, { signal: req.signal });
        if (req.isStale()) return;
        decRecord = decPayload.decision_record || decPayload;
        renderDecisionCard(qs("#rpt-decision-card"), decRecord);
      } catch (err) {
        if (isAbortError(err) || req.isStale()) return;
        decRecord = null;
        renderDecisionCard(qs("#rpt-decision-card"), null);
      }
    }

    let mdText = cachedBundle?.mdText;
    if (mdText !== undefined) {
      setText("#rpt-markdown-body", mdText);
    } else if (rv.urls?.report_md && rv.urls?.report_md_available !== false) {
      try {
        const mdRes = await fetch(rv.urls.report_md, { signal: req.signal });
        if (req.isStale()) return;
        mdText = mdRes.ok ? await mdRes.text() : "暂无 report.md 内容";
        if (req.isStale()) return;
        setText("#rpt-markdown-body", mdText);
      } catch (err) {
        if (isAbortError(err) || req.isStale()) return;
        setText("#rpt-markdown-body", "读取 report.md 失败");
      }
    } else {
      mdText = "暂无 report.md 内容";
      setText("#rpt-markdown-body", mdText);
    }

    if (!cachedBundle && isCacheableStatus(basic.status) && mdText !== undefined) {
      setCachedEntry(state.caches.reportView, cacheKey, { rv, decRecord, mdText });
    }
  }

  function switchReportKind(kind) {
    state.reportKind = kind;
    qsa("#report-kind-switcher .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.reportKind === kind));
    const runSelect = qs("#run-context");
    const compSelect = qs("#report-comparison");
    const optSelect = qs("#report-optimization");
    if (runSelect) runSelect.hidden = kind !== "run";
    if (compSelect) compSelect.hidden = kind !== "comparison";
    if (optSelect) optSelect.hidden = kind !== "optimization";
  }

  async function initReportPage() {
    const params = new URLSearchParams(window.location.search);
    const qRun = params.get("run_id") || "";
    const qComp = params.get("comparison_id") || "";
    const qOpt = params.get("optimization_id") || "";

    const [runsPayload, compsPayload, optsPayload] = await Promise.all([
      apiJson("/api/v1/runs"),
      apiJson("/api/v1/comparisons"),
      apiJson("/api/v1/optimizations").catch(() => ({ optimizations: [] })),
    ]);
    state.runs = runsPayload.runs || [];
    state.comparisons = compsPayload.comparisons || [];
    state.optimizations = optsPayload.optimizations || [];

    const runSelect = qs("#run-context");
    const compSelect = qs("#report-comparison");
    const optSelect = qs("#report-optimization");
    populateRunSelect(runSelect, state.runs, false);

    if (compSelect) {
      state.comparisons.forEach((c) => {
        compSelect.appendChild(el("option", { value: c.comparison_id, title: c.comparison_id, text: fmtShortCompOption(c) }));
      });
    }
    if (optSelect) {
      state.optimizations.forEach((o) => {
        const oid = o.optimization_id;
        optSelect.appendChild(el("option", {
          value: oid,
          title: oid,
          text: `${oid} · ${o.status || "-"} (${o.rounds ?? 0}轮)`,
        }));
      });
    }

    bindLoopInteractions(() => state.selectedRunId || state.runs[0]?.run_id || "");

    const safeLoadReportView = async (kind, id) => {
      try {
        const drawer = qs("#rpt-row-drawer");
        if (drawer) drawer.hidden = true;
        await Promise.all([loadSelectedReportView(kind, id), loadTrendSection()]);
      } catch (err) {
        if (isAbortError(err)) return;
        setText("#rpt-context-sub", `加载报告失败：${err.message || err}`);
        setText("#rpt-markdown-body", `无法加载 ${kind} 报告 (${id})：${err.message || err}`);
      }
    };

    qsa("#report-kind-switcher .seg-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const kind = btn.dataset.reportKind || "run";
        switchReportKind(kind);
        if (kind === "comparison" && compSelect) {
          const cid = compSelect.value || state.comparisons[0]?.comparison_id || "";
          if (cid) {
            compSelect.value = cid;
            state.selectedComparisonId = cid;
            await safeLoadReportView("comparison", cid);
          }
        } else if (kind === "optimization" && optSelect) {
          const oid = optSelect.value || state.optimizations[0]?.optimization_id || "";
          if (oid) {
            optSelect.value = oid;
            state.selectedOptimizationId = oid;
            await safeLoadReportView("optimization", oid);
          }
        } else if (kind === "run" && runSelect) {
          const rid = runSelect.value || state.runs[0]?.run_id || "";
          if (rid) {
            runSelect.value = rid;
            state.selectedRunId = rid;
            state.trendSelectedRunId = rid;
            state.userPickedTrendGroup = false;
            if (qs("#trend-comparability-group")) qs("#trend-comparability-group").value = "";
            drawTrendChart(state.trendData);
            await safeLoadReportView("run", rid);
          }
        }
      });
    });

    runSelect?.addEventListener("change", async () => {
      if (!runSelect.value) return;
      state.selectedRunId = runSelect.value;
      state.trendSelectedRunId = runSelect.value;
      state.userPickedTrendGroup = false;
      if (qs("#trend-comparability-group")) qs("#trend-comparability-group").value = "";
      drawTrendChart(state.trendData);
      await safeLoadReportView("run", runSelect.value);
    });

    compSelect?.addEventListener("change", async () => {
      if (!compSelect.value) return;
      state.selectedComparisonId = compSelect.value;
      await safeLoadReportView("comparison", compSelect.value);
    });

    optSelect?.addEventListener("change", async () => {
      if (!optSelect.value) return;
      state.selectedOptimizationId = optSelect.value;
      await safeLoadReportView("optimization", optSelect.value);
    });

    qs("#trend-comparability-group")?.addEventListener("change", () => {
      state.userPickedTrendGroup = true;
      loadTrendSection({ skipAutoAlign: true });
    });
    qs("#trend-limit")?.addEventListener("change", () => loadTrendSection({ skipAutoAlign: state.userPickedTrendGroup }));
    qs("#trend-group-by")?.addEventListener("change", () => loadTrendSection({ skipAutoAlign: state.userPickedTrendGroup }));
    let resizeRaf = 0;
    window.addEventListener("resize", () => {
      if (resizeRaf) window.cancelAnimationFrame(resizeRaf);
      resizeRaf = window.requestAnimationFrame(() => {
        resizeRaf = 0;
        if (state.trendData) drawTrendChart(state.trendData);
      });
    });

    if (qOpt && optSelect) {
      switchReportKind("optimization");
      if (!Array.from(optSelect.options).some((o) => o.value === qOpt)) {
        optSelect.appendChild(el("option", { value: qOpt, title: qOpt, text: qOpt }));
      }
      optSelect.value = qOpt;
      state.selectedOptimizationId = qOpt;
      await safeLoadReportView("optimization", qOpt);
    } else if (qComp && compSelect) {
      switchReportKind("comparison");
      compSelect.value = qComp;
      state.selectedComparisonId = qComp;
      await safeLoadReportView("comparison", qComp);
    } else {
      switchReportKind("run");
      const initialRun = qRun || state.runs[0]?.run_id || "";
      if (initialRun && runSelect) {
        runSelect.value = initialRun;
        state.selectedRunId = initialRun;
        state.trendSelectedRunId = initialRun;
        await safeLoadReportView("run", initialRun);
      }
    }

    if (!state.trendData) await loadTrendSection();
  }

  // ---------- Runs Archive Page ----------

  async function selectRunArchive(runId) {
    state.selectedRunId = runId;
    qsa(".run-item", qs("#run-list")).forEach((b) => b.classList.toggle("active", b.dataset.runId === runId));
    const link = qs("#open-in-report-link");
    if (link) link.href = `/report?run_id=${encodeURIComponent(runId)}`;

    const req = beginAbortableRequest("runArchive");
    const cached = getCachedEntry(state.caches.runArchive, runId);
    let runData = cached?.runData || null;
    let decData = cached?.decData;
    if (!runData) {
      try {
        [runData, decData] = await Promise.all([
          apiJson(`/api/v1/runs/${encodeURIComponent(runId)}`, { signal: req.signal }),
          apiJson(`/api/v1/runs/${encodeURIComponent(runId)}/decision`, { signal: req.signal }).catch((err) => {
            if (isAbortError(err)) throw err;
            return null;
          }),
        ]);
      } catch (err) {
        if (isAbortError(err) || req.isStale()) return;
        setText("#detail-sub", `加载失败：${err.message}`);
        return;
      }
      if (req.isStale()) return;
      if (isCacheableStatus(runData?.manifest?.status)) {
        setCachedEntry(state.caches.runArchive, runId, { runData, decData });
      }
    }

    const m = runData.manifest || {};
    const cfg = m.config || {};
    setText("#detail-title", `运行详情 · ${runId}`);
    setText("#detail-sub", `状态 ${m.status || "-"} · ${cacheLabel(cfg)} · Trace ${cfg.trace_profile || "-"}`);

    const detailBox = qs("#detail");
    if (detailBox) {
      detailBox.replaceChildren(
        el("dl", { class: "kv-dl" }, [
          el("dt", { text: "模型路径" }),
          el("dd", { text: cfg.model_path || "-" }),
          el("dt", { text: "负载文件" }),
          el("dd", { text: cfg.workload_path || "-" }),
          el("dt", { text: "请求 / 并发" }),
          el("dd", { text: `${cfg.requests ?? "-"} / ${cfg.concurrency ?? "-"}` }),
          el("dt", { text: isGguf(cfg.model_path) ? "每槽上下文长度" : "GPU / CPU KV" }),
          el("dd", { text: isGguf(cfg.model_path) ? cfg.max_model_len : `${cfg.gpu_kv_blocks ?? "-"} / ${cfg.cpu_kv_blocks ?? "-"}` }),
        ])
      );
    }

    renderDecisionCard(qs("#decision-panel"), decData?.decision_record || runData.decision_record);
    setText("#diagnosis", JSON.stringify(runData.diagnosis || runData.analysis || {}, null, 2));
    setText("#telemetry-detail", JSON.stringify(runData.telemetry || runData.summary || {}, null, 2));

    const artBox = qs("#artifacts");
    if (artBox) {
      const files = Array.isArray(runData.artifacts) ? runData.artifacts : [];
      artBox.replaceChildren(
        ...(files.length
          ? files.map((f) => {
              const name = typeof f === "string" ? f : f.name || f.filename || "file";
              const safePath = String(name).split("/").map(encodeURIComponent).join("/");
              return el("a", {
                class: "btn btn-sm",
                href: `/api/v1/runs/${encodeURIComponent(runId)}/files/${safePath}`,
                target: "_blank",
                text: name,
              });
            })
          : [el("span", { class: "section-sub", text: "无产物文件" })])
      );
    }
  }

  function renderRunsList() {
    const listBox = qs("#run-list");
    if (!listBox) return;
    const query = (qs("#run-search")?.value || "").trim().toLowerCase();
    const filtered = state.runs.filter((r) => {
      if (!query) return true;
      const cfg = r.config || {};
      return `${r.run_id} ${cfg.policy || ""} ${cfg.gpu_policy || "gpu_lru"} ${cacheLabel(cfg)} ${cfg.trace_profile || ""} ${cfg.workload_path || ""}`.toLowerCase().includes(query);
    });
    setText("#runs-count-pill", `${filtered.length} 条`);

    if (!filtered.length) {
      listBox.replaceChildren(el("div", { class: "glass-inset", text: "未找到匹配的运行记录。" }));
      return;
    }

    listBox.replaceChildren(
      ...filtered.map((r) => {
        const cfg = r.config || {};
        const statusStr = String(r.status || "").toLowerCase();
        const statusEl = statusStr === "completed"
          ? el("span", { class: "live-dot ok", title: "completed" })
          : el("span", { class: `pill ${toneForDecision(r.status)}`.trim(), text: r.status || "-" });
        return el(
          "button",
          {
            type: "button",
            class: `run-item${r.run_id === state.selectedRunId ? " active" : ""}`,
            "data-run-id": r.run_id,
            onclick: () => selectRunArchive(r.run_id),
          },
          [
            el("div", { class: "flex-between" }, [
              el("span", { class: "run-item-id truncate", title: r.run_id, text: r.run_id }),
              statusEl,
            ]),
            el("span", {
              class: "run-item-meta truncate",
              text: `${cacheLabel(cfg)} · ${cfg.trace_profile || "-"} · ${cfg.requests ?? "-"} req`,
            }),
          ]
        );
      })
    );
  }

  async function initRunsPage() {
    async function selectComparisonArchive(comparisonId) {
      const req = beginAbortableRequest("comparison");
      let d = getCachedEntry(state.caches.comparison, comparisonId);
      if (!d) {
        setText("#comparison-detail", `正在加载 ${comparisonId}…`);
        try {
          d = await apiJson(`/api/v1/comparisons/${encodeURIComponent(comparisonId)}`, { signal: req.signal });
        } catch (err) {
          if (isAbortError(err) || req.isStale()) return;
          setText("#comparison-detail", `加载对照批次失败：${err.message}`);
          return;
        }
        if (req.isStale()) return;
        if (isCacheableStatus(d?.manifest?.status || d?.status)) {
          setCachedEntry(state.caches.comparison, comparisonId, d);
        }
      }
      setText("#comparison-detail", JSON.stringify(d.summary || d, null, 2));
      const mdBox = qs("#runs-manual-decisions");
      if (mdBox) {
        const manualList = await resolveManualDecisions(d, req.signal);
        if (req.isStale()) return;
        const choices = extractComparisonChoices(d);
        renderManualDecisionsPanel(mdBox, {
          comparisonId,
          decisions: manualList,
          profiles: choices.profiles,
          candidatePolicies: choices.candidatePolicies,
          onSaved: async () => {
            state.caches.comparison.delete(comparisonId);
            await selectComparisonArchive(comparisonId);
          },
        });
      }
    }

    async function loadAll(forceRefresh = false) {
      if (forceRefresh) clearRunCaches();
      const req = beginAbortableRequest("runsList");
      let runsPayload;
      let compsPayload;
      try {
        [runsPayload, compsPayload] = await Promise.all([
          apiJson("/api/v1/runs", { signal: req.signal }),
          apiJson("/api/v1/comparisons", { signal: req.signal }),
        ]);
      } catch (err) {
        if (isAbortError(err) || req.isStale()) return;
        setText("#detail-sub", `刷新列表失败：${err.message}`);
        return;
      }
      if (req.isStale()) return;
      state.runs = runsPayload.runs || [];
      state.comparisons = compsPayload.comparisons || [];
      renderRunsList();
      if (state.runs.length && !state.selectedRunId) {
        await selectRunArchive(state.runs[0].run_id);
      }

      const compList = qs("#comparison-list");
      if (compList) {
        compList.replaceChildren(
          ...(state.comparisons.length
            ? state.comparisons.map((c) =>
                el(
                  "button",
                  {
                    type: "button",
                    class: "run-item",
                    onclick: () => selectComparisonArchive(c.comparison_id),
                  },
                  [
                    el("strong", { class: "mono", text: c.comparison_id }),
                    el("span", { class: "section-sub", text: `状态 ${c.status || "-"} · 轮次 ${c.config?.repetitions ?? c.repetitions ?? "-"}` }),
                  ]
                )
              )
            : [el("div", { class: "glass-inset", text: "暂无对照批次。" })])
        );
      }
    }

    qs("#run-search")?.addEventListener("input", renderRunsList);
    qs("#refresh-runs-btn")?.addEventListener("click", (ev) => {
      withButtonBusy(ev.currentTarget, () => loadAll(true));
    });
    qs("#reanalyze-button")?.addEventListener("click", (ev) => {
      if (!state.selectedRunId) return;
      withButtonBusy(ev.currentTarget, async () => {
        try {
          await apiJson(`/api/v1/runs/${encodeURIComponent(state.selectedRunId)}/analyze`, { method: "POST" });
          state.caches.runArchive.delete(state.selectedRunId);
          state.caches.drawer.clear();
          await selectRunArchive(state.selectedRunId);
        } catch (err) {
          setText("#detail-sub", `重新诊断失败：${err.message}`);
        }
      });
    });

    await loadAll();
  }

  // ---------- Experiments Workbench Page ----------

  function applyEnvironmentCapabilities(env) {
    const unavailable = env?.c_compiler_available === false;
    state.cCompilerAvailable = !unavailable;
    const cb = qs("#batch-invariant");
    const hint = qs("#batch-invariant-hint");
    if (!cb) return;
    if (unavailable) {
      cb.checked = false;
      cb.disabled = true;
      cb.title = "未检测到 C 编译器（gcc/cc），无法启用 batch_invariant";
      if (hint) {
        hint.textContent = "未检测到 C 编译器（gcc/cc），无法启用 batch_invariant";
        hint.classList?.add("text-alert");
        hint.hidden = false;
      }
    } else {
      cb.title = "";
      if (hint) {
        hint.textContent = "";
        hint.classList?.remove("text-alert");
        hint.hidden = true;
      }
    }
  }

  function collectRunFormConfig() {
    const optNum = (sel) => toFiniteNum(qs(sel)?.value);
    const numOr = (sel, fb) => toFiniteNum(qs(sel)?.value) ?? fb;
    let monitoringProfile = undefined;
    const rawProfile = qs("#monitoring-profile")?.value?.trim();
    if (rawProfile) {
      try {
        monitoringProfile = JSON.parse(rawProfile);
      } catch {
        throw new Error("监控规则 JSON 格式有误，请检查括号与引号。");
      }
    }

    const policy = qs("#policy")?.value || "gpu_only";
    const cpuBlocksRaw = numOr("#cpu-kv-blocks", 0);
    return {
      model_path: qs("#model-path")?.value?.trim() || "",
      workload_path: qs("#workload-path")?.value || "",
      policy,
      gpu_policy: qs("#gpu-policy")?.value || "gpu_lru",
      trace_profile: qs("#trace-profile")?.value || "sampling",
      ebpf: { probe_set: qs("#probe-set")?.value || "full" },
      gpu_kv_blocks: numOr("#gpu-kv-blocks", 64),
      cpu_kv_blocks: policy === "gpu_only" ? 0 : Math.max(1, cpuBlocksRaw || 72),
      requests: numOr("#requests", 6),
      concurrency: numOr("#concurrency", 1),
      max_tokens: numOr("#max-tokens", 32),
      max_model_len: numOr("#max-model-len", 1024),
      max_num_seqs: numOr("#max-num-seqs", 4),
      warmup: numOr("#warmup", 1),
      sample_interval_ms: numOr("#sample-interval-ms", 1000),
      seed: numOr("#seed", 0),
      batch_invariant: (qs("#batch-invariant")?.disabled || state.cCompilerAvailable === false)
        ? false
        : (qs("#batch-invariant")?.checked ?? false),
      ...(!qs("#thinking-row")?.hidden && qs("#disable-thinking")?.checked ? {disable_thinking:true} : {}),
      slo_ttft_ms: optNum("#slo-ttft-ms"),
      slo_e2e_ms: optNum("#slo-e2e-ms"),
      slo_tpot_ms: optNum("#slo-tpot-ms"),
      monitoring_profile: monitoringProfile,
    };
  }

  function collectBatchConfig() {
    const rawCpu = Number(qs("#batch-cpu-blocks")?.value);
    return {
      policies: splitCsv(qs("#batch-policies")?.value || "gpu_only,cpu_lru"),
      trace_profiles: splitCsv(qs("#batch-traces")?.value || "off,sampling"),
      repetitions: toFiniteNum(qs("#batch-repetitions")?.value) ?? 3,
      cpu_kv_blocks: Number.isInteger(rawCpu) && rawCpu >= 1 ? rawCpu : 72,
      order_seed: toFiniteNum(qs("#seed")?.value) ?? 42,
    };
  }

  function collectOptimizationOptions() {
    const mode = qs("#opt-strategy")?.value || "adaptive_lru";
    const search = {};
    if (mode !== "adaptive_lru") {
      search.window_seconds = Number(qs("#opt-window")?.value);
      if (!Number.isInteger(search.window_seconds) || search.window_seconds < 1 || search.window_seconds > 3600)
        throw new Error("回看时长应为 1 到 3600 秒的整数");
    }
    if (mode === "gpu_multi" || mode === "adaptive_multi") {
      search.gpu_policies = splitCsv(qs("#gpu-candidates")?.value);
      if (!search.gpu_policies.length) throw new Error("请填写 GPU 候选算法");
    }
    if (mode === "gpu_multi") {
      search.policies = [];
    } else if (mode === "adaptive_multi" || mode === "live_multi") {
      const selected = splitCsv(qs("#cpu-candidates")?.value);
      search.policies = selected.length ? selected :
        Array.from(qs("#policy")?.options || [], option => option.value).filter(name => name.startsWith("cpu_"));
    }
    const parsedBudgets = splitCsv(qs("#opt-budgets")?.value || "72,96")
      .map((s) => Number(s))
      .filter((n) => Number.isFinite(n) && n >= 1);
    let budgets;
    if (mode === "live_multi") {
      const currentCpu = toFiniteNum(qs("#cpu-kv-blocks")?.value);
      const locked = currentCpu !== null && currentCpu >= 1
        ? Math.round(currentCpu)
        : (parsedBudgets[0] || 72);
      budgets = [locked];
    } else {
      budgets = parsedBudgets.length ? parsedBudgets : [72, 96];
    }
    const quickExplore = Boolean(qs("#opt-exploration")?.checked);
    const integer = (id, fallback, min, max) => {
      const raw = qs(id)?.value;
      if (raw == null || raw.trim() === "") return fallback;
      const n = Number(raw);
      if (!Number.isSafeInteger(n) || n < min || n > max) throw new Error("请核对实验次数、时限与生成上限");
      return n;
    };
    const liveEl = qs("#opt-live");
    const replayEl = qs("#opt-offline-replay");
    const decisionModeEl = qs("#opt-decision-mode");
    const decisionMode = decisionModeEl?.value === "conservative" ? "conservative" : "active_explore";
    const liveEnabled = mode === "adaptive_lru" ? false : (liveEl ? Boolean(liveEl.checked) : true);
    const useOfflineReplay = replayEl ? Boolean(replayEl.checked) : true;
    return {
      max_runs: integer("#opt-max-runs", 12, 1, 1000),
      max_seconds: integer("#opt-max-seconds", null, 1, Number.MAX_SAFE_INTEGER),
      screen_candidates: integer("#opt-screen", 2, 0, 4),
      auto_token_limit: integer("#opt-token-limit", 0, 0, 512),
      max_rounds: toFiniteNum(qs("#opt-max-rounds")?.value) ?? 3,
      repetitions: quickExplore ? 1 : (toFiniteNum(qs("#opt-repetitions")?.value) ?? 3),
      budgets: budgets.length ? budgets : [72, 96],
      threshold: toFiniteNum(qs("#opt-threshold")?.value) ?? 5,
      live: liveEnabled,
      decision_mode: decisionMode,
      use_offline_replay: useOfflineReplay,
      quick_explore: quickExplore,
      strategy: mode === "adaptive_lru" ? mode : "adaptive_multi",
      ...search,
    };
  }

  function syncBatchSummary(mode) {
    const activeMode = mode || qs("#mode-switcher .seg-btn.active")?.dataset?.mode || "single";
    if (activeMode === "long_auto_loop") {
      const maxRounds = Math.max(1, toFiniteNum(qs("#opt-max-rounds")?.value) ?? 3);
      const threshold = toFiniteNum(qs("#opt-threshold")?.value) ?? 5;
      const optStrat = qs("#opt-strategy")?.value || "adaptive_multi";
      const quickExplore = Boolean(qs("#opt-exploration")?.checked);
      const liveHint = qs("#opt-live")?.checked === false ? "冷启动独立进程。" : "常驻复用（模型仅加载一次，运行时切换策略并隔离缓存）。";
      const decModeHint = qs("#opt-decision-mode")?.value === "conservative" ? "保守运行模式。" : "主动探索模式。";
      const replayHint = qs("#opt-offline-replay")?.checked === false ? "" : "已启用离线轨迹回放预筛。";
      const windowHint = optStrat === "adaptive_lru" ? "" : `每轮回看 ${qs("#opt-window")?.value || 60} 秒，按监测结果选型。`;
      const ruleText = quickExplore
        ? `快速探索模式：每轮 1 对、最多 ${maxRounds} 轮，按 ≥${threshold}% 均衡条件更新暂优配置，正式采纳另行验证。`
        : optStrat === "adaptive_lru" ? `最多 ${maxRounds} 轮，各组首 token P95 改善均超过 ${threshold}% 且通过校验才采纳。`
        : `最多 ${maxRounds} 轮，首 Token、端到端延迟和吞吐等权，综合中位数超过 ${threshold}%、至少 2/3 组改善且通过校验才采纳。`;
      const reps = quickExplore ? 1 : Math.max(3, Number(qs("#opt-repetitions")?.value) || 3);
      const limit = Number(qs("#opt-max-runs")?.value) || 12;
      const count = !quickExplore && ["gpu_multi","adaptive_multi"].includes(optStrat) ?
        Math.min(Number(qs("#opt-screen")?.value ?? 2), Math.max(0, Math.floor((limit-1-2*reps)/2))) : 0;
      const budget = limit < 1 + 2 * reps ? `次数不足，至少需要 ${1+2*reps} 次。` :
        `上限 ${limit} 次。首轮含基线 1 次、试跑最多 ${2*count} 次、配对 ${2*reps} 次。重建或补采另占次数。`;
      setText("#batch-result", liveHint + decModeHint + replayHint + windowHint + ruleText + budget);
    } else if (activeMode === "fixed_comparison") {
      const policies = splitCsv(qs("#batch-policies")?.value);
      const traces = splitCsv(qs("#batch-traces")?.value);
      const reps = Math.max(1, toFiniteNum(qs("#batch-repetitions")?.value) ?? 3);
      setText("#batch-result", `对照预设：${Math.max(1, policies.length)}×${Math.max(1, traces.length)}×${reps} 组。`);
    } else {
      setText("#batch-result", "批次预设：切换到对照或闭环模式后生效。");
    }
  }

  function syncWorkbenchModeUi(mode) {
    const singleCard = qs("#single-config-card");
    const batchCard = qs("#batch-config-card");
    const batchHint = qs("#batch-mode-hint");
    const batchPill = qs("#batch-mode-pill");
    const optRow = qs("#opt-options-row");
    const startBtn = qs("#start-button");
    const batchLaunchBtn = qs("#batch-launch-btn");
    if (batchLaunchBtn) {
      batchLaunchBtn.textContent = mode === "long_auto_loop" ? "立即启动闭环" : "立即启动批次对照";
      batchLaunchBtn.hidden = mode === "single";
    }
    if (startBtn) {
      startBtn.textContent =
        mode === "long_auto_loop"
          ? "立即启动闭环"
          : mode === "fixed_comparison"
          ? "立即启动批次对照"
          : "立即运行单次实验";
    }
    for (const id of ["#batch-policies", "#batch-traces", "#batch-cpu-blocks", "#batch-repetitions"]) {
      const labelEl = qs(id)?.closest("label");
      if (labelEl) labelEl.hidden = mode === "long_auto_loop";
    }

    if (mode === "single") {
      singleCard?.classList.add("highlighted-section");
      singleCard?.classList.remove("dimmed-section");
      batchCard?.classList.remove("highlighted-section");
      batchCard?.classList.remove("dimmed-section");
      if (batchCard && "open" in batchCard) batchCard.open = false;
      if (batchPill) {
        batchPill.className = "pill pill-neutral";
        batchPill.textContent = "切换对照模式后生效";
      }
      if (optRow) optRow.hidden = true;
      setText(batchHint, "当前为主页“单次优化”模式；以下多轮对照配置仅在切换为对照模式后由主页一键触发");
    } else if (mode === "long_auto_loop") {
      singleCard?.classList.remove("highlighted-section", "dimmed-section");
      batchCard?.classList.add("highlighted-section");
      batchCard?.classList.remove("dimmed-section");
      if (batchCard && "open" in batchCard) batchCard.open = true;
      if (batchPill) {
        batchPill.className = "pill pill-info";
        batchPill.textContent = "长时间自动优化";
      }
      if (optRow) optRow.hidden = false;
      setText(batchHint, "每轮至少重复 3 组。默认启用常驻复用与离线回放预筛，模型输出保护已锁定。");
    } else {
      singleCard?.classList.remove("highlighted-section", "dimmed-section");
      batchCard?.classList.add("highlighted-section");
      batchCard?.classList.remove("dimmed-section");
      if (batchCard && "open" in batchCard) batchCard.open = true;
      if (batchPill) {
        batchPill.className = "pill pill-info";
        batchPill.textContent = "固定多次对照";
      }
      if (optRow) optRow.hidden = true;
      setText(batchHint, "当前为主页“固定多次对照”模式：主页将按下方策略矩阵与固定轮次依次对照，以上基础参数作为公共基线");
    }
    syncBatchSummary(mode);
  }

  function capacityWarning(cfg, compact = false) {
    if (!/\/qwen3-8b-awq\/?$/i.test(cfg?.model_path || "")) return "";
    const length = Number(cfg.max_model_len), blocks = Number(cfg.gpu_kv_blocks);
    const required = Math.ceil(length / 16) + 1;
    if (!length || !Number.isFinite(blocks) || blocks >= required) return "";
    if (compact) return `GPU KV 容量不足 · 当前 ${blocks} 块，至少需要 ${required} 块`;
    return `当前 ${blocks} 块不足。上下文 ${length} 至少需要 ${required} 块（含 1 个保留块）。请调整预设，8 GB 显存可用 512 上下文、33 块。`;
  }

  let capacityTimer, capacityRevision = 0;
  function syncQwen3BlockWarning() {
    const warning = qs("#qwen3-block-warning");
    if (!warning) return "";
    const input = qs("#gpu-kv-blocks");
    const message = capacityWarning({model_path: qs("#model-path")?.value.trim() || "",
      max_model_len: qs("#max-model-len")?.value, gpu_kv_blocks: input?.value});
    warning.hidden = !message;
    warning.textContent = message;
    warning.classList.add("text-alert");
    input?.setCustomValidity(message);
    const revision = ++capacityRevision;
    clearTimeout(capacityTimer);
    abortRequestKey("kvCapacity");
    const hint = qs("#parallel-warning");
    if (hint) hint.hidden = true;
    if (!message && !qs("#thinking-row")?.hidden && Number(qs("#concurrency")?.value) > 1) {
      capacityTimer = setTimeout(async () => {
        const req = beginAbortableRequest("kvCapacity");
        try {
          const config = collectRunFormConfig();
          const result = await apiJson("/api/v1/kv-capacity", {method:"POST", body:JSON.stringify(config), signal: req.signal});
          if (revision !== capacityRevision || req.isStale() || !hint) return;
          hint.textContent = result.warning || "";
          hint.hidden = !result.warning;
        } catch (err) {
          if (isAbortError(err) || revision !== capacityRevision || req.isStale() || !hint) return;
          hint.textContent = "容量预检提示 · " + err.message;
          hint.hidden = false;
        }
      }, 400);
    }
    return message;
  }

  function applyPresetToForm(preset) {
    if (!preset) return;
    if (preset.mode) {
      const mode = preset.mode;
      qsa("#mode-switcher .seg-btn").forEach((btn) => btn.classList.toggle("active", btn.dataset.mode === mode));
      syncWorkbenchModeUi(mode);
    }

    const rc = preset.run_config || {};
    const setVal = (sel, val) => {
      const node = qs(sel);
      if (!node || val === undefined || val === null || val === "") return;
      const strVal = String(val);
      if (node.tagName === "SELECT") {
        const hasOption = Array.from(node.options).some((o) => o.value === strVal);
        if (!hasOption) {
          if (sel !== "#workload-path") return;
          const displayText = strVal.split("/").pop() || strVal;
          node.appendChild(el("option", { value: strVal, text: displayText, title: strVal }));
        }
      }
      node.value = strVal;
      if (sel === "#workload-path") node.title = strVal;
    };
    setVal("#model-path", rc.model_path);
    setVal("#workload-path", rc.workload_path);
    setVal("#policy", rc.policy);
    setVal("#gpu-policy", rc.gpu_policy || "gpu_lru");
    setVal("#trace-profile", rc.trace_profile);
    setVal("#probe-set", rc.ebpf?.probe_set || "full");
    setVal("#gpu-kv-blocks", rc.gpu_kv_blocks);
    setVal("#cpu-kv-blocks", rc.cpu_kv_blocks);
    setVal("#requests", rc.requests);
    setVal("#concurrency", rc.concurrency);
    setVal("#max-tokens", rc.max_tokens);
    setVal("#max-model-len", rc.max_model_len ?? 1024);
    setVal("#max-num-seqs", rc.max_num_seqs ?? 4);
    setVal("#warmup", rc.warmup);
    setVal("#sample-interval-ms", rc.sample_interval_ms);
    setVal("#seed", rc.seed);
    if (qs("#batch-invariant")) {
      qs("#batch-invariant").checked = state.cCompilerAvailable === false ? false : rc.batch_invariant === true;
    }
    if (qs("#disable-thinking")) qs("#disable-thinking").checked = rc.disable_thinking === true;
    setVal("#slo-ttft-ms", rc.slo_ttft_ms);
    setVal("#slo-e2e-ms", rc.slo_e2e_ms);
    setVal("#slo-tpot-ms", rc.slo_tpot_ms);

    const cc = preset.comparison_config || {};
    if (Array.isArray(cc.policies)) setVal("#batch-policies", cc.policies.join(","));
    if (Array.isArray(cc.trace_profiles)) setVal("#batch-traces", cc.trace_profiles.join(","));
    if (cc.repetitions != null) setVal("#batch-repetitions", cc.repetitions);
    if (Array.isArray(cc.cpu_kv_blocks)) setVal("#batch-cpu-blocks", cc.cpu_kv_blocks[0]);
    else if (cc.cpu_kv_blocks != null) setVal("#batch-cpu-blocks", cc.cpu_kv_blocks);

    const opt = preset.optimization_options || {};
    if (preset.optimization_options) {
      setVal("#opt-window", opt.window_seconds ?? 60);
      setVal("#advice-window", opt.window_seconds ?? 60);
      const expEl = qs("#opt-exploration");
      const reqCount = Number(rc.requests ?? qs("#requests")?.value ?? 100);
      const isQuick = opt.quick_explore ?? opt.exploration ?? (reqCount < 100 && !opt.live && (opt.strategy || "adaptive_multi") === "adaptive_multi");
      if (expEl) {
        expEl.checked = Boolean(isQuick);
        delete expEl.dataset.userToggled;
      }
      setVal("#opt-max-runs", opt.max_runs ?? 12);
      if (qs("#opt-max-seconds")) qs("#opt-max-seconds").value = opt.max_seconds ?? "";
      setVal("#opt-screen", opt.screen_candidates ?? 2);
      setVal("#opt-token-limit", 0);
      if (qs("#opt-live")) qs("#opt-live").checked = opt.live !== false;
      if (qs("#opt-offline-replay")) qs("#opt-offline-replay").checked = opt.use_offline_replay !== false;
      setVal("#opt-decision-mode", opt.decision_mode === "conservative" ? "conservative" : "active_explore");
      setVal("#opt-repetitions", isQuick ? 1 : (opt.repetitions ?? Math.max(3, cc.repetitions ?? 3)));
      if (qs("#cpu-candidates")) qs("#cpu-candidates").value = (opt.policies || []).join(",");
    }
    if (opt.max_rounds != null) setVal("#opt-max-rounds", opt.max_rounds);
    if (Array.isArray(opt.budgets)) setVal("#opt-budgets", opt.budgets.join(","));
    if (opt.threshold != null) setVal("#opt-threshold", opt.threshold);
    const gpuOnly = opt.gpu_policies?.length && !opt.policies?.length;
    if (opt.strategy) {
      const targetStrat = gpuOnly
        ? "gpu_multi"
        : opt.strategy === "live_multi"
        ? "live_multi"
        : opt.strategy;
      setVal("#opt-strategy", targetStrat);
    }
    if (opt.gpu_policies?.length) setVal("#gpu-candidates", opt.gpu_policies.join(","));
    syncBatchSummary(preset.mode);
    syncQwen3BlockWarning();
  }

  const applyLaunchPreset = applyPresetToForm;

  async function saveWorkbenchPreset(redirectHome = false) {
    if (syncQwen3BlockWarning()) throw new Error(qs("#qwen3-block-warning").textContent);
    const mode = qs("#mode-switcher .seg-btn.active")?.dataset?.mode || "single";
    let optimizationOptions;
    if (mode === "long_auto_loop") {
      optimizationOptions = collectOptimizationOptions();
    } else {
      try {
        optimizationOptions = collectOptimizationOptions();
      } catch {
        optimizationOptions = state.preset?.optimization_options || {
          max_rounds: 3,
          repetitions: 3,
          budgets: [72, 96],
          threshold: 5,
          live: false,
          strategy: "adaptive_lru",
        };
      }
    }
    const body = {
      mode,
      run_config: collectRunFormConfig(),
      comparison_config: {
        base_config: collectRunFormConfig(),
        ...collectBatchConfig(),
      },
      optimization_options: optimizationOptions,
    };
    const saved = await apiJson("/api/v1/launch-preset", { method: "PUT", body: JSON.stringify(body) });
    state.preset = saved;
    if (redirectHome) {
      window.location.href = "/monitor";
      return;
    }
    showToast("#exp-toast", `已保存主页启动预设：${mapPresetLabel(saved.mode)}。现在可直接回到实时监测页点击“启动优化”。`);
  }

  async function initExperimentsPage() {
    let activeTask = null;
    let ebpf = {};

    const syncProbes = () => {
      const traceSel = qs("#trace-profile");
      const probeRow = qs("#probe-set-row");
      const select = qs("#probe-set");
      if (!traceSel || !probeRow || !select) return;
      const batch = qs("#mode-switcher .seg-btn.active")?.dataset.mode === "fixed_comparison";
      const enabled = traceSel.value === "ebpf" ||
        (batch && collectBatchConfig().trace_profiles.includes("ebpf"));
      probeRow.hidden = !enabled;
      const available = ebpf.probe_sets || ["full"];
      for (const option of select.options) option.disabled = !available.includes(option.value);
      const missing = ebpf.missing_tracepoints?.[select.value] || [];
      const hint = !ebpf.can_attempt ? (ebpf.message || "") : ebpf.protocol_version === 1 ?
        "旧版服务仅支持全量采集。更新请执行 sudo sh collector/ebpf/install.sh" :
        missing.length ? "当前内核缺少 " + missing.join("、") : "同组对照使用相同探针，预热结束后开始采集。";
      setText("#probe-hint", hint);
    };

    // Bind mode switcher immediately before any async fetch so switching modes can never be blocked
    qsa("#mode-switcher .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        qsa("#mode-switcher .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        syncWorkbenchModeUi(btn.dataset.mode || "single");
        syncProbes();
      });
    });

    const [env, strategies, integ, monStrat, preset] = await Promise.all([
      apiJson("/api/v1/environment").catch(() => ({ models: [], workloads: [] })),
      apiJson("/api/v1/strategies").catch(() => ({ strategies: [], gpu_strategies: [] })),
      apiJson("/api/v1/integrations").catch(() => ({ ebpf: {} })),
      apiJson("/api/v1/monitoring/strategies").catch(() => ({})),
      apiJson("/api/v1/launch-preset").catch(() => ({ mode: "single", run_config: {}, comparison_config: {} })),
    ]);

    const fillSelect = (sel, list, valKey, labelKey) => {
      const node = qs(sel);
      if (!node) return;
      node.replaceChildren(
        ...(list || []).map((item) => {
          const val = typeof item === "string" ? item : item[valKey];
          const label = typeof item === "string" ? item : item[labelKey] || val;
          const opt = el("option", { value: val, text: label });
          if (typeof item === "object" && item !== null && item.available === false) {
            opt.disabled = true;
          }
          return opt;
        })
      );
    };

    const syncCpuBlocksState = (resetVal = false) => {
      const pol = qs("#policy")?.value || "gpu_only";
      const cpuInput = qs("#cpu-kv-blocks");
      const cpuHelp = qs("#cpu-blocks-help");
      if (!cpuInput) return;
      const enabled = pol !== "gpu_only";
      cpuInput.disabled = !enabled;
      cpuInput.min = enabled ? "1" : "0";
      if (cpuHelp) cpuHelp.hidden = enabled;
      if (resetVal) cpuInput.value = enabled ? "72" : "0";
    };

    const modelInput = qs("#model-path");
    const modelSelect = qs("#model-path-options");
    for (const item of env.models || []) {
      const path = typeof item === "string" ? item : item.path;
      const file = path.split("/").pop();
      const name = file.replace(/^gemma-4-e4b[_-]?/i, "Gemma 4 E4B · ").replace(/\.gguf$/i, "");
      const engine = isGguf(path) ? "llama.cpp" : "vLLM";
      modelSelect.append(el("option", { value: path, text: name + " · " + engine, title: path }));
    }
    modelSelect.append(el("option", { value: "", text: "手动输入模型路径…" }));
    modelInput.value = modelSelect.value;
    const workloadSelect = qs("#workload-path");
    if (workloadSelect) {
      workloadSelect.replaceChildren(
        ...(env.workloads || []).map((item) => {
          const val = typeof item === "string" ? item : item.path;
          const baseName = String(val || "").split("/").pop() || (typeof item === "object" ? item.name : val);
          return el("option", { value: val, text: baseName, title: val });
        })
      );
      workloadSelect.addEventListener("change", () => {
        workloadSelect.title = workloadSelect.value || "";
      });
    }
    fillSelect("#policy", strategies.strategies?.length ? strategies.strategies : [
      { id: "gpu_only", name: "GPU-only" },
      { id: "cpu_lru", name: "CPU LRU" },
    ], "id", "name");
    const gpuStrategies = strategies.gpu_strategies?.length ? strategies.gpu_strategies : [
      { id: "gpu_lru", name: "GPU LRU" },
    ];
    fillSelect("#gpu-policy", gpuStrategies, "id", "name");
    if (qs("#gpu-candidates") && gpuStrategies.length) {
      qs("#gpu-candidates").value = gpuStrategies.map((entry) => entry.id).join(",");
    }
    qs("#policy")?.addEventListener("change", () => {
      syncCpuBlocksState(true);
      syncGpuSearch();
    });
    qs("#cpu-kv-blocks")?.addEventListener("input", () => syncGpuSearch());
    qs("#cpu-kv-blocks")?.addEventListener("change", () => syncGpuSearch());

    if (modelInput && !(env.models || []).length && env.model_root_hint) {
      modelInput.placeholder = env.model_root_hint;
    }
    const envMeta = qs("#environment-meta");
    if (envMeta) {
      const mCount = (env.models || []).length;
      const wCount = (env.workloads || []).length;
      const envOk = mCount > 0 && wCount > 0;
      envMeta.replaceChildren(
        el("span", { class: `live-dot ${envOk ? "ok" : "warn"}` }),
        document.createTextNode(`模型 ${mCount} 个 · 负载 ${wCount} 个`)
      );
      if (env.model_root_hint) envMeta.title = env.model_root_hint;
    }
    ebpf = integ.ebpf || {};
    const ebpfBadge = qs("#ebpf-meta");
    if (ebpfBadge) {
      const ebpfText = ebpf.busy ? "eBPF 使用中" : ebpf.can_attempt ? "eBPF 入口就绪" : "eBPF 受限";
      const ebpfDot = ebpf.busy ? "running" : ebpf.can_attempt ? "ok" : "warn";
      ebpfBadge.replaceChildren(
        el("span", { class: `live-dot ${ebpfDot}` }),
        document.createTextNode(ebpfText)
      );
      const cmdHint = ebpf.suggested_command ? ` | 建议命令: ${ebpf.suggested_command}` : "";
      ebpfBadge.title = `${ebpf.message || ""}${cmdHint}`;
    }
    setText("#status-line", "工作台就绪，调优后保存为主页预设即可日常一键运行。");

    const monInput = qs("#monitoring-profile");
    if (monInput && monStrat.default_profile) {
      monInput.value = JSON.stringify(monStrat.default_profile, null, 2);
    }

    state.preset = preset;
    applyEnvironmentCapabilities(env);
    applyPresetToForm({ mode: "single", ...preset });
    applyEnvironmentCapabilities(env);
    syncCpuBlocksState(false);
    // Retain the current vLLM form while trying a GGUF model, including unsaved edits.
    const ggufDefaults = {
      "#policy": "gpu_only", "#gpu-policy": "gpu_lru", "#cpu-kv-blocks": "0",
      "#workload-path": "workloads/smoke.jsonl", "#trace-profile": "sampling",
      "#requests": "6", "#max-tokens": "32", "#concurrency": "1", "#max-model-len": "1024",
    };
    let previousForm = null;
    const syncModel = (initial = false) => {
      const path = modelInput.value.trim();
      const gguf = isGguf(path);
      modelSelect.title = path;
      if (gguf && !previousForm) {
        if (!initial) {
          const mode = qs("#mode-switcher .active")?.dataset.mode || "single";
          const invariant = qs("#batch-invariant").checked;
          const fields = Object.keys(ggufDefaults).map((id) => [id, qs(id).value]);
          previousForm = { mode, invariant, fields };
          for (const [id, value] of Object.entries(ggufDefaults)) qs(id).value = value;
        }
        qs("#policy").value = "gpu_only";
        qs("#gpu-policy").value = "gpu_lru";
        qs("#batch-invariant").checked = false;
        qs('#mode-switcher [data-mode="single"]').click();
      } else if (!gguf && previousForm) {
        for (const [id, value] of previousForm.fields) qs(id).value = value;
        qs("#batch-invariant").checked = state.cCompilerAvailable === false ? false : previousForm.invariant;
      }
      for (const node of qsa('#mode-switcher [data-mode]:not([data-mode="single"]), #policy, #gpu-policy, #gpu-kv-blocks, #batch-invariant, #max-num-seqs, #preset-gpu-pressure-btn, #evaluate-advice-btn')) {
        node.disabled = gguf;
      }
      if (state.cCompilerAvailable === false) {
        const bi = qs("#batch-invariant");
        if (bi) {
          bi.checked = false;
          bi.disabled = true;
        }
      }
      if (!gguf && previousForm) {
        qs('#mode-switcher [data-mode="' + previousForm.mode + '"]').click();
        previousForm = null;
      }
      qs("#batch-config-card").hidden = gguf;
      const qwen3 = /\/qwen3-8b-awq\/?$/i.test(path);
      qs("#thinking-row").hidden = gguf || !/qwen3(?:[-_.\/]|$)/i.test(path);
      const qwenPreset = qs("#qwen3-live-preset");
      if (qwenPreset) qwenPreset.hidden = !qwen3;
      syncQwen3BlockWarning();
      syncCpuBlocksState();
      syncProbes();
      setText("#model-hint", gguf
        ? "llama.cpp 单次实验 · 按上下文长度和并发数分配缓存，不使用 vLLM 块预算或淘汰策略。"
        : qwen3 ? "vLLM · 8 GB 显存建议从 512 上下文、单并发、33 个 GPU 块开始。"
        : path ? "vLLM · 支持单次实验、策略对照和自动优化。" : env.model_root_hint || "");
    };
    modelSelect.value = modelInput.value;
    modelInput.hidden = !!modelSelect.value;
    modelSelect.addEventListener("change", () => {
      modelInput.hidden = !!modelSelect.value;
      if (modelSelect.value) modelInput.value = modelSelect.value;
      else modelInput.select();
      syncModel();
    });
    modelInput.addEventListener("input", () => syncModel());
    for (const id of ["#max-model-len", "#gpu-kv-blocks", "#max-tokens", "#concurrency",
                      "#max-num-seqs", "#workload-path", "#disable-thinking", "#requests", "#warmup"]) {
      qs(id).addEventListener("input", syncQwen3BlockWarning);
    }
    qs("#trace-profile").addEventListener("change", syncProbes);
    qs("#probe-set").addEventListener("change", syncProbes);
    qs("#batch-traces")?.addEventListener("input", syncProbes);
    const syncGpuSearch = () => {
      const stratEl = qs("#opt-strategy");
      const budgetsEl = qs("#opt-budgets");
      const gpuRow = qs("#gpu-candidates-row");
      if (!stratEl || !budgetsEl) return;
      const mode = stratEl.value;
      if (gpuRow) gpuRow.hidden = !["gpu_multi", "adaptive_multi"].includes(mode);
      qs("#opt-window-row").hidden = mode === "adaptive_lru";
      qs("#cpu-candidates-row").hidden = !["live_multi", "adaptive_multi"].includes(mode);
      const disabled = ["gpu_multi", "live_multi"].includes(mode);
      budgetsEl.disabled = disabled;
      const liveToggle = qs("#opt-live");
      if (liveToggle) {
        // adaptive_lru restarts per round; the backend rejects live=true (422) for it.
        if (mode === "adaptive_lru") {
          liveToggle.checked = false;
          liveToggle.disabled = true;
        } else {
          liveToggle.disabled = false;
        }
      }
      const help = qs("#opt-budgets-help");
      if (help) {
        help.hidden = !disabled;
        if (mode === "live_multi") {
          const curCpu = toFiniteNum(qs("#cpu-kv-blocks")?.value);
          const lockedVal = curCpu !== null && curCpu >= 1
            ? Math.round(curCpu)
            : (splitCsv(budgetsEl.value).map(Number).find((n) => Number.isFinite(n) && n >= 1) || 72);
          help.textContent = `已锁定当前 CPU 块数 [${lockedVal}]，热切换仅比较同容量 CPU 算法，不触发冷重启`;
        } else {
          help.textContent = "策略为“只比较 GPU 算法”时不使用";
        }
      }
    };
    syncGpuSearch();
    syncBatchSummary();
    const syncQuickExploreDefault = () => {
      const expEl = qs("#opt-exploration");
      const repEl = qs("#opt-repetitions");
      const row = qs("#opt-quick-explore-row");
      if (row) row.hidden = false;
      const reqVal = Number(qs("#requests")?.value || 0);
      if (expEl && reqVal > 0 && !expEl.dataset.userToggled) {
        expEl.checked = reqVal < 100;
      }
      const exp = Boolean(expEl?.checked);
      if (repEl) {
        repEl.min = exp ? "1" : "3";
        if (exp) repEl.value = "1";
        else if (Number(repEl.value) < 3) repEl.value = "3";
      }
      syncBatchSummary();
    };
    qs("#opt-exploration")?.addEventListener("change", (ev) => {
      ev.currentTarget.dataset.userToggled = "1";
      syncQuickExploreDefault();
    });
    qs("#requests")?.addEventListener("change", syncQuickExploreDefault);
    qs("#opt-strategy")?.addEventListener("change", () => {
      syncQuickExploreDefault();
      syncGpuSearch();
      const rounds = qs("#opt-max-rounds");
      if (qs("#opt-strategy")?.value === "adaptive_multi" && rounds && rounds.value === "3") rounds.value = "6";
      syncBatchSummary();
    });
    for (const id of ["#opt-window", "#opt-max-rounds", "#opt-max-runs", "#opt-screen", "#opt-repetitions", "#opt-threshold", "#batch-policies", "#batch-traces", "#batch-repetitions"]) {
      qs(id)?.addEventListener("input", () => syncBatchSummary());
    }
    for (const id of ["#opt-live", "#opt-decision-mode", "#opt-offline-replay"]) {
      qs(id)?.addEventListener("change", () => syncBatchSummary());
    }

    syncModel(true);
    syncQuickExploreDefault();

    qs("#qwen3-live-preset")?.addEventListener("click", () => {
      applyPresetToForm({
        mode: "long_auto_loop",
        run_config: {
          model_path: modelInput.value.trim(), workload_path: "workloads/kv-hotspot-revisit.jsonl",
          policy: "gpu_only", gpu_policy: "gpu_lru", gpu_kv_blocks: 33, cpu_kv_blocks: 0,
          requests: 100, concurrency: 1, max_tokens: 64, max_model_len: 512, max_num_seqs: 1,
          disable_thinking: true,
          warmup: 1, seed: 42, trace_profile: "sampling", sample_interval_ms: 250, batch_invariant: false,
        },
        optimization_options: { strategy: "adaptive_multi", live: true, decision_mode: "active_explore", use_offline_replay: true, auto_token_limit: 0, repetitions: 3, gpu_policies: gpuStrategies.map(s => s.id),
          policies: (strategies.strategies || []).filter(s => s.id.startsWith("cpu_")).map(s => s.id),
          max_rounds: 2, threshold: 5, budgets: [72], window_seconds: 60 },
      });
      syncCpuBlocksState(false);
      syncGpuSearch();
      syncBatchSummary();
      syncProbes();
      showToast("#exp-toast", "已填入 Qwen3 8GB 演示预设（kv-hotspot-revisit · 常驻复用 · 离线回放预筛 · 64 token）。主页预设未修改。");
    });

    qs("#preset-gpu-pressure-btn")?.addEventListener("click", () => {
      const currentModel = qs("#model-path")?.value?.trim() || "";
      const currentMode = qs("#mode-switcher .seg-btn.active")?.dataset?.mode || "single";
      const isQwen3 = /qwen3(?:[-_.\/]|$)/i.test(currentModel);
      const presetReqs = currentMode === "long_auto_loop" ? 100 : 48;
      applyPresetToForm({
        mode: currentMode,
        run_config: {
          model_path: currentModel,
          workload_path: "workloads/kv-hotspot-revisit.jsonl",
          policy: "gpu_only",
          gpu_policy: "gpu_lru",
          trace_profile: "sampling",
          gpu_kv_blocks: 33,
          cpu_kv_blocks: 0,
          requests: presetReqs,
          concurrency: 1,
          max_tokens: 64,
          max_model_len: 512,
          max_num_seqs: 1,
          disable_thinking: isQwen3,
          warmup: 1,
          sample_interval_ms: 250,
          seed: 42,
          batch_invariant: false,
        },
      });
      syncCpuBlocksState(false);
      syncProbes();
      showToast("#exp-toast", `已加载 GPU 淘汰压力预设（33 GPU块 · 512上下文 · ${presetReqs} 请求 · kv-hotspot-revisit · sampling）`);
    });

    qs("#preset-ebpf-smoke-btn")?.addEventListener("click", () => {
      const currentModel = qs("#model-path")?.value?.trim() || "";
      const currentMode = qs("#mode-switcher .seg-btn.active")?.dataset?.mode || "single";
      applyPresetToForm({
        mode: currentMode,
        run_config: {
          model_path: currentModel,
          workload_path: "workloads/smoke.jsonl",
          policy: "gpu_only",
          gpu_policy: "gpu_lru",
          trace_profile: "ebpf",
          ebpf: { probe_set: "light" },
          gpu_kv_blocks: 65,
          cpu_kv_blocks: 0,
          requests: 10,
          concurrency: 1,
          max_tokens: 32,
          max_model_len: 1024,
          max_num_seqs: 4,
          warmup: 1,
          sample_interval_ms: 250,
          seed: 42,
          batch_invariant: false,
        },
      });
      syncCpuBlocksState(false);
      syncProbes();
      showToast("#exp-toast", "已加载最小 eBPF 冒烟预设（10请求 · smoke.jsonl · ebpf/light）");
    });

    qs("#save-preset-btn")?.addEventListener("click", (ev) => {
      withButtonBusy(ev.currentTarget, async () => {
        try {
          await saveWorkbenchPreset(false);
        } catch (err) {
          showToast("#exp-toast", `保存预设失败：${err.message}`);
        }
      });
    });

    qs("#save-and-home-btn")?.addEventListener("click", (ev) => {
      withButtonBusy(ev.currentTarget, async () => {
        try {
          await saveWorkbenchPreset(true);
        } catch (err) {
          showToast("#exp-toast", `保存预设失败：${err.message}`);
        }
      });
    });

    let trackTimer = null;
    let trackErrors = 0;
    const stopTrackTimer = () => {
      if (trackTimer !== null) {
        window.clearTimeout(trackTimer);
        trackTimer = null;
      }
      abortRequestKey("expTrack");
    };
    window.addEventListener("pagehide", () => {
      stopTrackTimer();
      clearTimeout(capacityTimer);
      abortRequestKey("kvCapacity");
    });
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        stopTrackTimer();
      } else if (activeTask) {
        trackTask(activeTask);
      }
    });

    async function trackTask(task) {
      if (!task || !activeTask || task.kind !== activeTask.kind || task.id !== activeTask.id || document.hidden) return;
      stopTrackTimer();
      const req = beginAbortableRequest("expTrack");
      try {
        const endpoint = task.kind === "comparison"
          ? "/api/v1/comparisons/" + encodeURIComponent(task.id)
          : task.kind === "optimization"
          ? "/api/v1/optimizations/" + encodeURIComponent(task.id)
          : "/api/v1/runs/" + encodeURIComponent(task.id);
        const payload = await apiJson(endpoint, { signal: req.signal });
        if (!activeTask || task.kind !== activeTask.kind || task.id !== activeTask.id || req.isStale()) return;
        trackErrors = 0;
        const manifest = payload.manifest || payload;
        const st = String(manifest.status || "").toLowerCase();
        if (st !== "running") {
          activeTask = null;
          const stopBtn = qs("#stop-button");
          if (stopBtn) {
            stopBtn.disabled = true;
            stopBtn.textContent = "停止当前实验";
          }
          const kindName = task.kind === "comparison" ? "固定对照批次" : task.kind === "optimization" ? "闭环优化任务" : "单次实验";
          const reportParam = task.kind === "comparison" ? "comparison_id" : task.kind === "optimization" ? "optimization_id" : "run_id";
          const message = st === "completed"
            ? `${kindName}已完成`
            : st === "interrupted" || st === "cancelled"
            ? `${kindName}已停止`
            : `${kindName}失败 · ${manifest.error || "请查看运行记录"}`;
          qs("#status-line")?.replaceChildren(message + " · ",
            el("a", { href: `/report?${reportParam}=${encodeURIComponent(task.id)}`, text: "查看实验报告" }));
          return;
        }
        if (task.kind === "comparison") {
          const members = Array.isArray(manifest.members) ? manifest.members : [];
          const done = members.filter((m) => m?.status === "completed").length;
          setText("#status-line", `对照批次运行中 (${done}/${members.length || "--"}) · ${task.id}`);
        } else if (task.kind === "optimization") {
          const rCount = Array.isArray(manifest.rounds) ? manifest.rounds.length : (manifest.rounds || 0);
          setText("#status-line", `闭环优化运行中 (第 ${Math.max(1, rCount)} 轮) · ${task.id}`);
        } else {
          const done = manifest.recorded_requests || 0;
          const progress =
            manifest.phase === "measuring"
              ? `${runPhaseLabel("measuring")} ${done}/${manifest.config?.requests ?? "--"}`
              : runPhaseLabel(manifest.phase, "正在准备模型和负载");
          setText("#status-line", progress + " · " + task.id);
        }
      } catch (err) {
        if (isAbortError(err) || req.isStale() || document.hidden) return;
        trackErrors += 1;
        if (trackErrors >= 10) {
          setText("#status-line", "多次获取进度失败，已停止自动轮询，请刷新或查看运行记录。");
          return;
        }
        setText("#status-line", "暂时无法获取进度，正在重试…");
      }
      if (!document.hidden && activeTask && task.kind === activeTask.kind && task.id === activeTask.id) {
        trackTimer = window.setTimeout(() => trackTask(task), 2000);
      }
    }

    const launchBatchOrOptimization = async () => {
      try {
        if (syncQwen3BlockWarning()) throw new Error(qs("#qwen3-block-warning").textContent);
        const base_config = collectRunFormConfig();
        if (qs("#mode-switcher .seg-btn.active")?.dataset.mode === "long_auto_loop") {
          const task = await apiJson("/api/v1/optimizations", {
            method: "POST",
            body: JSON.stringify({ config: base_config, options: collectOptimizationOptions() }),
          });
          activeTask = { kind: "optimization", id: task.optimization_id };
          const stopBtn = qs("#stop-button");
          if (stopBtn) {
            stopBtn.disabled = false;
            stopBtn.textContent = "停止当前闭环";
          }
          trackTask(activeTask);
          setText("#status-line", `正在运行闭环任务 ${task.optimization_id}…`);
          setText("#batch-result", `已启动闭环任务 ${task.optimization_id}，可在实时监测主页查看或暂停。`);
          showToast("#exp-toast", `长时间自动优化已启动：${task.optimization_id}`);
          return;
        }
        const batch = collectBatchConfig();
        const comp = await apiJson("/api/v1/comparisons", {
          method: "POST",
          body: JSON.stringify({ base_config, ...batch }),
        });
        activeTask = { kind: "comparison", id: comp.comparison_id };
        const stopBtn = qs("#stop-button");
        if (stopBtn) {
          stopBtn.disabled = false;
          stopBtn.textContent = "停止当前对照";
        }
        trackTask(activeTask);
        setText("#status-line", `正在运行对照批次 ${comp.comparison_id}…`);
        setText("#batch-result", `已创建对照批次 ${comp.comparison_id}（状态：${comp.status || "running"}）`);
        showToast("#exp-toast", `批次对照已启动：${comp.comparison_id}`);
      } catch (err) {
        showToast("#exp-toast", `启动对照失败：${err.message}`);
      }
    };

    qs("#run-form")?.addEventListener("submit", (ev) => {
      ev.preventDefault();
      withButtonBusy(qs("#start-button"), async () => {
        const activeMode = qs("#mode-switcher .seg-btn.active")?.dataset?.mode || "single";
        if (activeMode !== "single") {
          await launchBatchOrOptimization();
          return;
        }
        try {
          const runCfg = collectRunFormConfig();
          const run = await apiJson("/api/v1/runs", { method: "POST", body: JSON.stringify(runCfg) });
          activeTask = { kind: "run", id: run.run_id };
          trackTask(activeTask);
          const stopBtn = qs("#stop-button");
          if (stopBtn) {
            stopBtn.disabled = false;
            stopBtn.textContent = "停止当前实验";
          }
          setText("#status-line", `正在运行 ${run.run_id}…`);
          showToast("#exp-toast", `单次实验已启动：${run.run_id}`);
        } catch (err) {
          showToast("#exp-toast", `启动实验失败：${err.message}`);
        }
      });
    });

    qs("#stop-button")?.addEventListener("click", (ev) => {
      if (!activeTask) return;
      const btn = ev.currentTarget;
      const stopping = activeTask;
      withButtonBusy(btn, async () => {
        try {
          const stopUrl = stopping.kind === "comparison"
            ? `/api/v1/comparisons/${encodeURIComponent(stopping.id)}/stop`
            : stopping.kind === "optimization"
            ? `/api/v1/optimizations/${encodeURIComponent(stopping.id)}/cancel`
            : `/api/v1/runs/${encodeURIComponent(stopping.id)}/stop`;
          await apiJson(stopUrl, { method: "POST" });
          setText("#status-line", `已发送停止请求：${stopping.id}`);
          showToast("#exp-toast", `已请求停止 ${stopping.id}`);
        } catch (err) {
          showToast("#exp-toast", `停止失败：${err.message}`);
        }
      }).finally(() => {
        if (btn) btn.disabled = !activeTask;
      });
    });

    qs("#batch-launch-btn")?.addEventListener("click", (ev) => {
      withButtonBusy(ev.currentTarget, launchBatchOrOptimization);
    });

    const source = qs("#advice-source");
    const duration = qs("#advice-window");
    const budget = qs("#advice-budget");
    const preview = qs("#advice-preview");
    const evaluateButton = qs("#evaluate-advice-btn");
    const useWindow = qs("#use-advice-window");
    useWindow.addEventListener("click", () => {
      if (isGguf(modelInput.value.trim()) || !budget.reportValidity()) return;
      qs('#mode-switcher [data-mode="long_auto_loop"]').click();
      qs("#opt-strategy").value = "adaptive_multi";
      qs("#opt-window").value = duration.value;
      qs("#opt-budgets").value = budget.value;
      syncGpuSearch();
      syncBatchSummary();
      qs("#opt-window").focus();
      showToast("#exp-toast", "已带入窗口和预算。启动后按表单基线重新测量，保留候选范围，不直接套用历史结论。");
    });
    budget.value = qs("#batch-cpu-blocks")?.value || "72";
    const controls = [source, duration, budget, evaluateButton];
    const setAdviceBusy = (busy) => {
      controls.forEach(node => node.disabled = busy);
      evaluateButton.disabled = busy || isGguf(modelInput.value.trim());
    };
    setAdviceBusy(true);
    try {
      const { runs } = await apiJson("/api/v1/runs");
      for (const run of runs) {
        const cfg = run.config || {};
        if (run.status !== "completed" || !run.measurement_finished_at_utc ||
            cfg.trace_profile === "off" || cfg.backend === "llama_cpp" || isGguf(cfg.model_path)) continue;
        source.append(el("option", { value: run.run_id, text: cacheLabel(cfg) + " · " + run.run_id }));
      }
      if (source.options.length > 1) source.selectedIndex = 1;
    } catch {
      preview.textContent = "未能获取实验列表，仍可使用实时监测。";
    } finally {
      setAdviceBusy(false);
    }
    for (const control of [source, duration, budget]) {
      control.addEventListener("input", () => {
        useWindow.hidden = true;
        preview.textContent = "参数已更新，请重新试算。";
      });
    }
    evaluateButton.addEventListener("click", async () => {
      if (!budget.reportValidity()) return;
      useWindow.hidden = true;
      setAdviceBusy(true);
      preview.textContent = "正在分析监测窗口…";
      try {
        const body = { window_seconds: Number(duration.value), candidate_cpu_kv_blocks: Number(budget.value) };
        if (source.value) {
          body.run_id = source.value;
        } else {
          const { model_path, policy, gpu_policy, gpu_kv_blocks, cpu_kv_blocks } = collectRunFormConfig();
          if (isGguf(model_path)) throw new Error("实时试算仅支持 vLLM 缓存策略。");
          body.current_config = { policy, gpu_policy, gpu_kv_blocks, cpu_kv_blocks };
        }
        const advice = await apiJson("/api/v1/strategies/evaluate-window", {
          method: "POST", body: JSON.stringify(body),
        });
        renderWindowAdvice(preview, advice);
        useWindow.hidden = Array.isArray(advice.reason_codes) && advice.reason_codes.includes("INSUFFICIENT_DATA");
      } catch (err) {
        preview.textContent = "策略评估失败：" + err.message;
      } finally {
        setAdviceBusy(false);
      }
    });
  }

  function renderWindowAdvice(box, advice) {
    if (!box || !advice) return;
    const e = advice.evidence || {};
    const base = e.current_config || {};
    const next = advice.config_patch || {};
    const metric = key => e.metrics?.[key]?.value;
    const seconds = (Date.parse(e.end) - Date.parse(e.start)) / 1000;
    const secText = Number.isFinite(seconds) ? seconds.toFixed(1) : "--";
    const changed = next.policy !== base.policy || next.gpu_policy !== base.gpu_policy;
    const isInsufficient = Array.isArray(advice.reason_codes) && advice.reason_codes.includes("INSUFFICIENT_DATA");
    const label = isInsufficient ? "证据不足，保留" : changed ? "建议对照" : "建议保留";
    const blocks = e.block_reuse || {};
    const facts = [
      ["本地前缀命中率", fmtRatioPct(metric("prefix_hit_ratio"))],
      ["连续高占用", fmtNum(metric("kv_high_usage_streak"), 0, "次")],
      ["最低可用内存", fmtNum(metric("host_available_mb_min"), 0, "MB")],
      ["KV 占用峰值", fmtRatioPct(metric("kv_usage_peak"))],
      ["总前缀命中率", fmtRatioPct(metric("total_hit_ratio"))],
      ["回载 P95", fmtNum(metric("reload_ms_p95"), 1, "ms")],
    ];
    if (e.case_reuse?.requests) facts.push(["重复输入前缀", e.case_reuse.repeats + " / " + e.case_reuse.requests]);
    if (blocks.loads != null) facts.push(["块加载次数", blocks.loads], ["淘汰前未加载", fmtRatioPct(blocks.unused_eviction_fraction)],
      ["稳定热点加载占比", fmtRatioPct(blocks.stable_hot_load_fraction)], ["短间隔复用占比", fmtRatioPct(blocks.recent_repeat_fraction)]);
    const matches = (e.ranked || []).slice(1);
    box.replaceChildren(
      el("strong", { text: label + " " + cacheLabel(next) }),
      el("div", { class: "mt-2", text: advice.reason || "--" }),
      el("div", { class: "section-sub mt-2", text: "基线 " + cacheLabel(base) + " · GPU " + (next.gpu_kv_blocks ?? "-") +
        " 块 · CPU " + (base.cpu_kv_blocks ?? "-") + " → " + (next.cpu_kv_blocks ?? "-") + " 块" }),
      el("div", { class: "section-sub", text: (e.source === "live" ? "实时监测" : (e.run_id || "--")) +
        " · 实际覆盖 " + secText + " 秒 · " + (e.samples ?? 0) + " 次采样" }),
      el("div", { class: "decision-meta mt-3" }, facts.map(([name, value]) =>
        el("div", { class: "decision-meta-item" }, [
          el("span", { class: "decision-meta-label", text: name }),
          el("span", { class: "decision-meta-val", text: value }),
        ]))),
      ...matches.map(c => el("div", { class: "section-sub mt-2", text: "备选 · " + c.id + "　" + c.reason })),
      ...(e.cost_warning ? [el("div", { class: "section-sub mt-2", text: e.cost_warning })] : []),
      el("div", { class: "field-help mt-2", text: (blocks.loads == null ? "无 CPU 块事件，无法判断具体的块淘汰规律。" : "") +
        " 用例重复不等同于块命中。请在相同负载下重复对照，核实首字延迟与吞吐量。" })
    );
  }

  // ---------- Bootstrap ----------

  document.addEventListener("DOMContentLoaded", () => {
    if (PAGE === "monitor") initMonitorHome();
    else if (PAGE === "report") initReportPage();
    else if (PAGE === "runs") initRunsPage();
    else if (PAGE === "experiments") initExperimentsPage();
  });
})();
