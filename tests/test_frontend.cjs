// Run with node --test tests/test_frontend.cjs. No browser dependencies.
const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");

function renderers(events = [], custom = {}) {
  function node(tag = "div") {
    return {
      tagName: String(tag).toUpperCase(),
      children: [],
      options: [],
      classList: {
        _set: new Set(),
        add(...cls) { cls.forEach(c => this._set.add(c)); },
        remove(...cls) { cls.forEach(c => this._set.delete(c)); },
        toggle(c, force) {
          if (force === undefined) {
            if (this._set.has(c)) { this._set.delete(c); return false; }
            this._set.add(c); return true;
          }
          if (force) this._set.add(c); else this._set.delete(c);
          return Boolean(force);
        },
        contains(c) { return this._set.has(c); },
      },
      style: {},
      dataset: {},
      appendChild(child) {
        this.children.push(child);
        if (this.tagName === "SELECT" && child?.tagName === "OPTION") this.options.push(child);
      },
      append(...children) { children.forEach(c => this.appendChild(c)); },
      setAttribute(key, value) { this[key] = value; },
      getAttribute(key) { return this[key]; },
      querySelectorAll() { return []; },
      querySelector() { return null; },
      cloneNode() { return { ...this, children: [], options: [] }; },
      addEventListener(type, fn) {
        if (!this._listeners) this._listeners = {};
        if (!this._listeners[type]) this._listeners[type] = [];
        this._listeners[type].push(fn);
      },
      replaceChildren(...children) {
        this.children = children;
        if (this.tagName === "SELECT") this.options = children.filter(c => c?.tagName === "OPTION");
      },
    };
  }
  const nodes = {
    "#report-chart": node(), "#home-delta-strip": node(), "#timeline-rows": node(),
    "#timeline-panel": { open: true }, "#run-context": Object.assign(node("select"), { value: "sample" }),
    ...(custom.nodes || {}),
  };
  const context = {
    document: {
      hidden: Boolean(custom.hidden),
      documentElement: {},
      querySelector: id => nodes[id] || null,
      querySelectorAll: () => [],
      createElement: node,
      createTextNode: text => ({ textContent: text }),
      addEventListener(type, fn) {
        if (!this._listeners) this._listeners = {};
        if (!this._listeners[type]) this._listeners[type] = [];
        this._listeners[type].push(fn);
      },
    },
    window: {
      devicePixelRatio: 1,
      setTimeout,
      clearTimeout,
      setInterval,
      clearInterval,
      matchMedia: () => ({ matches: false }),
      addEventListener(type, fn) {
        if (!this._listeners) this._listeners = {};
        if (!this._listeners[type]) this._listeners[type] = [];
        this._listeners[type].push(fn);
      },
    },
    getComputedStyle: () => ({ getPropertyValue: () => "" }),
    AbortController,
    setTimeout,
    clearTimeout,
    fetch: custom.fetch || (async () => ({ ok: true, text: async () => JSON.stringify({ events }) })),
  };
  const app = fs.readFileSync(path.join(__dirname, "../app/static/app.js"), "utf8");
  vm.runInNewContext(app.replace("// ---------- Bootstrap ----------",
    "globalThis.render = { state, collectRunFormConfig, collectOptimizationOptions, applyPresetToForm, applyLaunchPreset, applyEnvironmentCapabilities, syncWorkbenchModeUi, renderTrials, evaluatePairOutputConsistency, resolveEndedTaskNotice, buildDecisionSubText, handleMonitorSsePayload, findComparabilityGroupForRun, normalizeManualDecisions, renderManualDecisionsPanel, renderLoopStages, drawReportChart, renderHomeDeltaStrip, refreshHomeTimeline, cacheLabel, fmtNum, fmtSignedPct, fmtDurationSec, drawLineSeriesChart, drawEvents, drawTrendChart, enqueueLoopSteps, runMonitorTick, openRunDetailDrawer, isCacheableStatus, withButtonBusy, runPhaseLabel, decisionBadgeMeta, decisionLabel, toneForDecision, applyDecisionBadge, renderTimingSummary, renderReuseBadge, renderOfflineReplays, renderReportMetricsPanel };"), context);
  return { nodes, context, ...context.render };
}

test("workbench passes budget limits and preserves zero opt-outs", () => {
  const r = renderers([], {nodes: {
    "#opt-strategy": {value:"gpu_multi"}, "#opt-window": {value:"60"},
    "#gpu-candidates": {value:"gpu_lru,gpu_lfu"}, "#opt-max-runs": {value:"9"},
    "#opt-max-seconds": {value:"600"}, "#opt-screen": {value:"0"}, "#opt-token-limit": {value:"0"}
  }});
  const o = r.collectOptimizationOptions();
  assert.equal(o.max_runs,9);
  assert.equal(o.max_seconds,600);
  assert.equal(o.screen_candidates,0);
  assert.equal(o.auto_token_limit,0);
  r.nodes["#opt-max-runs"].value = "1.5";
  assert.throws(r.collectOptimizationOptions);
});

test("trial summary distinguishes screening, insufficient budget and retained policy", () => {
  const r = renderers();
  const body = {replaceChildren(...nodes) { this.text = nodes.map(n => n.textContent).join(" "); }};
  const box = {dataset:{task:"t"},querySelector:sel=>sel===".collapse-body"?body:null};
  r.renderTrials(box, {kind:"optimization",id:"t",basic:{status:"completed"},
    best_config:{policy:"gpu_only",gpu_policy:"gpu_lru",cpu_kv_blocks:0},
    run_budget:{used:3,limit:8}, screens:[{plan:{requests:100,split:50},
       trials:[{config:{gpu_policy:"gpu_lfu"}, gain_pct:7,phase_gains:[9,6],reason:"eligible"}],round:1}],
    unexecuted_actions:[{kind:"round_budget_shortfall",needed_runs:6,remaining_runs:5,missing_runs:1},
                        {kind:"cpu_policy",policy:"cpu_lru",cpu_kv_blocks:72}]});
  assert.match(body.text,/还差 1 次/);
  assert.match(body.text,/正式保留 · GPU-LRU/);
  assert.match(body.text,/试跑 · GPU-LFU/);
  assert.match(body.text,/连续试跑 100 条/);
  assert.match(body.text,/切换前 \/ 后/);
  assert.match(body.text,/cpu_lru 72 块/);
});

test("report uses API metric names, with no gain for missing values", () => {
  const { nodes, drawReportChart } = renderers();
  drawReportChart({
    basic: { ttft_p95_ms: 80, e2e_p95_ms: null, throughput_tok_s: 110 },
    metric_changes: ["client_ttft_ms_p95", "client_e2e_ms_p95", "successful_output_tokens_per_second"]
      .map(metric => ({ metric, baseline: 100 })),
  });
  const cards = nodes["#report-chart"].children;
  assert.match(JSON.stringify(cards[0]), /-20\.0%/);
  assert.match(JSON.stringify(cards[1]), /未采集/);
  assert.doesNotMatch(JSON.stringify(cards[1]), /-100\.0%|当前 0/);
  assert.match(JSON.stringify(cards[2]), /\+10\.0%/);
  assert.equal(cards.filter(card => JSON.stringify(card).includes("metric-bar-fill baseline")).length, 3);
});

test("missing E2E versus actual zero", () => {
  const { nodes, renderHomeDeltaStrip } = renderers();
  for (const [value, label] of [[null, "--"], [0, "-100.0%"]]) {
    renderHomeDeltaStrip({ items: [{ e2e_p95_ms: 100 }, { e2e_p95_ms: value }] });
    assert.equal(nodes["#home-delta-strip"].children[1].children[1].textContent, label);
  }
});

test("timeline uses timestamp and metric", async () => {
  const { nodes, refreshHomeTimeline } = renderers([{ timestamp: "12:30", metric: "blocked", source: "ebpf" }]);
  await refreshHomeTimeline();
  const cells = nodes["#timeline-rows"].children[0].children;
  assert.equal(cells[0].textContent, "12:30");
  assert.equal(cells[2].textContent, "blocked");
});

test("cacheLabel distinguishes gpu_only from CPU policies on optimization reports", () => {
  const { cacheLabel } = renderers();
  assert.equal(cacheLabel({ policy: "gpu_only", strategy_id: "adaptive_multi", gpu_policy: "gpu_lru" }), "GPU-LRU");
  assert.match(cacheLabel({ policy: "cpu_lru", strategy_id: "adaptive_multi", gpu_policy: "gpu_lru" }), /GPU-LRU \+ CPU-LRU/);
  assert.equal(cacheLabel(null), "GPU-LRU");
  assert.equal(cacheLabel({ policy: "cpu_lfu", gpu_policy: "gpu_priority_lru" }), "GPU-PRIORITY-LRU + CPU-LFU");
});

test("fmtNum and fmtSignedPct guard empty, NaN, Infinity, and zero cleanly", () => {
  const { fmtNum, fmtSignedPct } = renderers();
  for (const bad of [null, undefined, "", "  ", NaN, Infinity, -Infinity, false]) {
    assert.equal(fmtNum(bad, 1), "--");
    assert.equal(fmtSignedPct(bad), "--");
  }
  assert.equal(fmtNum(0, 1, "ms"), "0.0 ms");
  assert.equal(fmtSignedPct(0), "0.0%");
  assert.equal(fmtSignedPct(12.34, 1), "+12.3%");
});

test("canvas charts skip redundant full redraws when data and dimensions are unchanged", () => {
  let clears = 0;
  function mockCanvas(w, h) {
    const ctx = {
      setTransform() {},
      clearRect() { clears++; },
      beginPath() {},
      moveTo() {},
      lineTo() {},
      stroke() {},
      arc() {},
      fill() {},
      fillText() {},
      measureText: (t) => ({ width: String(t || "").length * 6 }),
      createLinearGradient: () => ({ addColorStop() {} }),
      save() {},
      restore() {},
      setLineDash() {},
      closePath() {},
    };
    return {
      clientWidth: w,
      clientHeight: h,
      width: w,
      height: h,
      getAttribute: () => null,
      getContext: () => ctx,
    };
  }
  const resCanvas = mockCanvas(640, 220);
  const evtCanvas = mockCanvas(900, 160);
  const trendCanvas = mockCanvas(980, 320);
  const { drawLineSeriesChart, drawEvents, drawTrendChart } = renderers([], {
    nodes: { "#resource-chart": resCanvas, "#events-chart": evtCanvas, "#trend-chart": trendCanvas },
  });

  const series = [{ label: "CPU %", color: "#2563EB", values: [10, 20, 30] }];
  drawLineSeriesChart(resCanvas, series);
  drawLineSeriesChart(resCanvas, series);
  assert.equal(clears, 1);
  drawLineSeriesChart(resCanvas, [{ label: "CPU %", color: "#2563EB", values: [10, 20, 35] }]);
  assert.equal(clears, 2);

  clears = 0;
  const evs = [{ timestamp: "12:00", layer: "ebpf", metric: "sched" }];
  drawEvents(evs);
  drawEvents(evs);
  assert.equal(clears, 1);

  clears = 0;
  const trend = {
    best_run_id: "r2",
    items: [
      { run_id: "r1", composite_score: 50, delta_vs_prev_pct: 0, decision_code: "keep" },
      { run_id: "r2", composite_score: 60, delta_vs_prev_pct: 20, decision_code: "accept" },
    ],
  };
  drawTrendChart(trend);
  drawTrendChart(trend);
  assert.equal(clears, 1);
  trendCanvas.clientWidth = 1020;
  drawTrendChart(trend);
  assert.equal(clears, 2);
});

test("loopPacer.history stays bounded as a Set across repeated ticks", () => {
  const { state, enqueueLoopSteps } = renderers([], { hidden: true });
  for (let i = 0; i < 50; i++) {
    enqueueLoopSteps({
      stageMap: { collect: { status: "running" } },
      decisionKind: "",
      isRunning: true,
      isCompleted: false,
      activeNode: i % 2 === 0 ? "collect" : "vllm_exp",
      pct: 30,
      round: 1,
      maxRounds: 3,
      rounds: [],
    }, "optimization:opt-1");
  }
  assert.equal(Object.prototype.toString.call(state.loopPacer.history), "[object Set]");
  assert.equal(state.loopPacer.history.size, 2);
});

test("runMonitorTick caches immutable completed run history and report without re-fetching", async () => {
  const hits = new Map();
  const overview = {
    runs: [{ run_id: "run-done-1", status: "completed", config: { policy: "gpu_only" } }],
    comparisons: [],
    optimizations: [],
  };
  const { nodes, runMonitorTick } = renderers([], {
    hidden: true,
    fetch: async (url) => {
      hits.set(url, (hits.get(url) || 0) + 1);
      if (url.includes("/history")) return { ok: true, text: async () => JSON.stringify({ samples: [{ system: { cpu: { utilization_pct: 12 } } }], source_status: {} }) };
      if (url.includes("/reports/trend")) return { ok: true, text: async () => JSON.stringify({ items: [] }) };
      if (url.includes("/report-view")) return { ok: true, text: async () => JSON.stringify({ kind: "run", basic: { status: "completed", final_decision: { label: "保持" } }, loop_stages: {} }) };
      return { ok: true, text: async () => JSON.stringify(overview) };
    },
  });
  nodes["#run-context"].value = "run-done-1";
  await runMonitorTick(overview);
  await runMonitorTick(overview);
  await runMonitorTick(overview);

  assert.equal(hits.get("/api/v1/runs/run-done-1/history?compact=true"), 1);
  assert.equal(hits.get("/api/v1/runs/run-done-1/report-view"), 1);
  assert.equal(hits.get("/api/v1/reports/trend?limit=10"), 1);
});

test("openRunDetailDrawer aborts stale request so slower response does not overwrite newer run", async () => {
  let resolveFirst;
  const drawer = {
    hidden: true,
    children: [],
    replaceChildren(...c) { this.children = c; },
  };
  const { openRunDetailDrawer } = renderers([], {
    fetch: (url, opts = {}) => {
      if (url.includes("run-slow")) {
        return new Promise((resolve, reject) => {
          resolveFirst = () => resolve({
            ok: true,
            text: async () => JSON.stringify({ basic: { status: "completed", final_decision: { summary: "STALE_SLOW" } } }),
          });
          opts.signal?.addEventListener("abort", () => {
            const err = new Error("Aborted");
            err.name = "AbortError";
            reject(err);
          });
        });
      }
      return Promise.resolve({
        ok: true,
        text: async () => JSON.stringify({ basic: { status: "completed", final_decision: { summary: "FRESH_FAST" } } }),
      });
    },
  });

  const p1 = openRunDetailDrawer(drawer, "run-slow");
  const p2 = openRunDetailDrawer(drawer, "run-fast");
  await p2;
  resolveFirst?.();
  await p1;

  const rendered = JSON.stringify(drawer.children);
  assert.match(rendered, /run-fast/);
  assert.match(rendered, /FRESH_FAST/);
  assert.doesNotMatch(rendered, /STALE_SLOW/);
});

test("optimization drawer separates adoption from the individual run advice", async () => {
  const drawer = {replaceChildren(...children) { this.children = children; }};
  const { openRunDetailDrawer } = renderers([], {
    fetch: async () => ({ ok: true, text: async () => JSON.stringify({
      basic: { status: "completed", final_decision: {label: "维持当前基线配置", summary: "建议观察"} },
    }) }),
  });
  await openRunDetailDrawer(drawer, "candidate", {
    policy: "gpu_only", gpu_policy: "gpu_slru",
    optimization: {id: "opt-demo", label: "已采纳", code: "accept", round: 1, repeat: 2, gain_pct: 72.1},
  });
  const content = JSON.stringify(drawer.children);
  assert.match(content, /已采纳/);
  assert.match(content, /第 2 组/);
  assert.match(content, /\+72.1%/);
  assert.match(content, /单次观测建议/);
  assert.doesNotMatch(content, /维持当前基线配置/);
});

test("openRunDetailDrawer renders up to 4 issues without ReferenceError", async () => {
  const drawer = {
    hidden: true,
    children: [],
    replaceChildren(...c) { this.children = c; },
  };
  const issues = Array.from({ length: 6 }, (_, i) => ({
    severity: "warn",
    title: `ISSUE_${i + 1}`,
    detail: `DETAIL_${i + 1}`,
  }));
  const { openRunDetailDrawer } = renderers([], {
    fetch: async () => ({
      ok: true,
      text: async () => JSON.stringify({
        basic: { status: "completed", policy: "gpu_only", final_decision: { summary: "OK" } },
        issues,
      }),
    }),
  });

  await openRunDetailDrawer(drawer, "run-with-issues");
  const rendered = JSON.stringify(drawer.children);
  assert.doesNotMatch(rendered, /加载详情失败/);
  assert.match(rendered, /ISSUE_1/);
  assert.match(rendered, /ISSUE_4/);
  assert.doesNotMatch(rendered, /ISSUE_5/);
});

test("runMonitorTick does not cache transient history fetch errors and recovers on retry", async () => {
  let historyCalls = 0;
  const overview = {
    runs: [{ run_id: "run-retry-1", status: "completed", config: { policy: "gpu_only" } }],
    comparisons: [],
    optimizations: [],
  };
  const { nodes, state, runMonitorTick } = renderers([], {
    hidden: true,
    fetch: async (url) => {
      if (url.includes("/history")) {
        historyCalls += 1;
        if (historyCalls === 1) return { ok: false, status: 500, text: async () => JSON.stringify({ detail: "boom" }) };
        return { ok: true, text: async () => JSON.stringify({ samples: [{ system: { cpu: { utilization_pct: 42 } } }], source_status: {} }) };
      }
      if (url.includes("/reports/trend")) return { ok: true, text: async () => JSON.stringify({ items: [] }) };
      if (url.includes("/report-view")) return { ok: true, text: async () => JSON.stringify({ kind: "run", basic: { status: "completed", final_decision: { label: "保持" } }, loop_stages: {} }) };
      return { ok: true, text: async () => JSON.stringify(overview) };
    },
  });
  nodes["#run-context"].value = "run-retry-1";
  await runMonitorTick(overview);
  assert.equal(state.caches.runHistory.has("run-retry-1"), false);
  await runMonitorTick(overview);
  assert.equal(historyCalls, 2);
  assert.equal(state.caches.runHistory.has("run-retry-1"), true);
  await runMonitorTick(overview);
  assert.equal(historyCalls, 2);
});

test("isCacheableStatus only caches terminal immutable statuses and withButtonBusy always unlocks", async () => {
  const { isCacheableStatus, withButtonBusy } = renderers();
  for (const s of ["running", "queued", "stopping", "pending", "external_running", "starting", "pausing", "paused", "", null, undefined]) {
    assert.equal(isCacheableStatus(s), false, `expected ${String(s)} not cacheable`);
  }
  for (const s of ["completed", "failed", "interrupted", "cancelled"]) {
    assert.equal(isCacheableStatus(s), true, `expected ${s} cacheable`);
  }

  const btn = { disabled: false, dataset: {} };
  await assert.rejects(
    withButtonBusy(btn, async () => {
      assert.equal(btn.disabled, true);
      assert.equal(btn.dataset.busy, "1");
      throw new Error("boom");
    }),
    /boom/
  );
  assert.equal(btn.disabled, false);
  assert.equal(btn.dataset.busy, undefined);
});

test("collectOptimizationOptions collects live, decision_mode, use_offline_replay and defaults auto_token_limit to 0", () => {
  const r = renderers([], {
    nodes: {
      "#opt-strategy": { value: "adaptive_multi" },
      "#opt-window": { value: "60" },
      "#gpu-candidates": { value: "gpu_lru,gpu_lfu" },
      "#cpu-candidates": { value: "cpu_lru" },
      "#opt-live": { checked: true },
      "#opt-decision-mode": { value: "conservative" },
      "#opt-offline-replay": { checked: true },
      "#opt-token-limit": { value: "" },
    },
  });
  const o = r.collectOptimizationOptions();
  assert.equal(o.live, true);
  assert.equal(o.decision_mode, "conservative");
  assert.equal(o.use_offline_replay, true);
  assert.equal(o.auto_token_limit, 0);

  r.applyLaunchPreset({
    mode: "long_auto_loop",
    optimization_options: {
      strategy: "adaptive_multi",
      gpu_policies: ["gpu_lru", "gpu_lfu"],
      policies: ["cpu_lru"],
      live: true,
      decision_mode: "active_explore",
      use_offline_replay: false,
      auto_token_limit: 128,
    },
  });
  assert.equal(r.nodes["#opt-live"].checked, true);
  assert.equal(r.nodes["#opt-decision-mode"].value, "active_explore");
  assert.equal(r.nodes["#opt-offline-replay"].checked, false);
  assert.equal(r.nodes["#opt-token-limit"].value, "0");
  assert.equal(r.nodes["#opt-strategy"].value, "adaptive_multi");
});

test("collectOptimizationOptions forces live=false for adaptive_lru even when #opt-live is checked", () => {
  const r = renderers([], {
    nodes: {
      "#opt-strategy": { value: "adaptive_lru" },
      "#opt-live": { checked: true },
      "#opt-token-limit": { value: "" },
    },
  });
  const o = r.collectOptimizationOptions();
  assert.equal(o.strategy, "adaptive_lru");
  assert.equal(o.live, false);
  r.nodes["#opt-strategy"].value = "adaptive_multi";
  r.nodes["#gpu-candidates"] = { value: "gpu_lru,gpu_lfu" };
  r.nodes["#opt-window"] = { value: "60" };
  assert.equal(r.collectOptimizationOptions().live, true);
});

test("three baseline conclusions render distinct labels and pill classes", () => {
  const { decisionBadgeMeta, toneForDecision, applyDecisionBadge, runPhaseLabel } = renderers();
  const best = decisionBadgeMeta("baseline_verified_best");
  const noGain = decisionBadgeMeta("no_significant_gain");
  const uncompared = decisionBadgeMeta("insufficient_evidence_uncompared");
  const provisional = decisionBadgeMeta("provisional_adopt");

  assert.notEqual(best.label, noGain.label);
  assert.notEqual(noGain.label, uncompared.label);
  assert.notEqual(best.label, uncompared.label);
  assert.notEqual(best.pillClass, noGain.pillClass);
  assert.notEqual(noGain.pillClass, uncompared.pillClass);
  assert.notEqual(best.pillClass, uncompared.pillClass);
  assert.equal(toneForDecision("baseline_verified_best"), "pill-info");
  assert.equal(toneForDecision("no_significant_gain"), "pill-indigo");
  assert.equal(toneForDecision("insufficient_evidence_uncompared"), "pill-warn");
  assert.equal(provisional.pillClass, "pill-teal");
  assert.equal(runPhaseLabel("switching_policy"), "切换策略与隔离缓存");

  const target = { dataset: {}, children: [], replaceChildren(...c) { this.children = c; } };
  applyDecisionBadge(target, "baseline_verified_best");
  assert.equal(target.dataset.decision, "baseline_verified_best");
  assert.match(JSON.stringify(target.children), /pill-info/);
  assert.match(JSON.stringify(target.children), /当前基线表现最佳/);
});

test("renderTrials renders offline_replays ranking summary and timing_summary with reuse counts", () => {
  const r = renderers();
  const body = {
    nodes: [],
    replaceChildren(...nodes) {
      this.nodes = nodes;
      this.serialized = JSON.stringify(nodes);
    },
  };
  const box = { dataset: { task: "opt-replay" }, querySelector: (sel) => (sel === ".collapse-body" ? body : null) };
  r.renderTrials(box, {
    kind: "optimization",
    id: "opt-replay",
    basic: { status: "completed", final_decision: { decision: "baseline_verified_best" } },
    timing_summary: {
      total_server_startup_seconds: 18.4,
      total_policy_switch_seconds: 1.2,
      total_warmup_seconds: 3.0,
      total_measurement_seconds: 42.5,
      total_analysis_seconds: 0.9,
      reused_server_runs: 5,
      cold_start_runs: 1,
    },
    offline_replays: [
      {
        source_run_id: "run-base-1",
        status: "completed",
        trace_source: "vllm_kv_trace",
        total_accesses: 1200,
        unique_blocks: 180,
        elapsed_ms: 14.6,
        recommended_gpu: "gpu_lfu",
        recommended_cpu: "cpu_lru",
        gpu_results: [
          { policy: "gpu_lru", hit_rate: 0.62, hit_rate_delta_vs_incumbent: 0, evicted_blocks: 45 },
          { policy: "gpu_lfu", hit_rate: 0.71, hit_rate_delta_vs_incumbent: 0.09, evicted_blocks: 31 },
        ],
        cpu_results: [
          { policy: "cpu_lru", hit_rate: 0.84, hit_rate_delta_vs_incumbent: 0.13, evicted_blocks: 12 },
        ],
        limitations: "离线回放不计入显存带宽抖动",
      },
    ],
  });

  assert.match(body.serialized, /离线 KV 轨迹回放预筛/);
  assert.match(body.serialized, /零推理预筛，最终以真实推理验证为准/);
  assert.match(body.serialized, /vllm_kv_trace/);
  assert.match(body.serialized, /14\.6 ms/);
  assert.match(body.serialized, /gpu_lfu/);
  assert.match(body.serialized, /71\.0%/);
  assert.match(body.serialized, /\+9\.0%/);
  assert.match(body.serialized, /模型初始化 18\.4s/);
  assert.match(body.serialized, /实际推理测量 42\.5s/);
  assert.match(body.serialized, /常驻复用 5 次/);
});

test("renderReportMetricsPanel handles short_probe badge and missing/null metrics without throwing", () => {
  const makeBox = () => ({
    hidden: false,
    children: [],
    textContent: "",
    replaceChildren(...c) { this.children = c; },
  });
  const nodes = {
    "#rpt-metrics-badges": makeBox(),
    "#rpt-short-probe-badge": makeBox(),
    "#rpt-metrics-grid": makeBox(),
    "#rpt-timing-strip": makeBox(),
    "#rpt-comparison-summary": makeBox(),
  };
  const { renderReportMetricsPanel } = renderers([], { nodes });

  // Null / legacy payload must render "--" safely without throwing
  renderReportMetricsPanel({
    basic: {
      ttft_p50_ms: null,
      ttft_p95_ms: undefined,
      e2e_p50_ms: null,
      e2e_p95_ms: null,
      tpot_p50_ms: null,
      tpot_p95_ms: null,
      throughput_tok_s: null,
      avg_prompt_tokens: null,
      avg_completion_tokens: null,
      output_completeness_rate: null,
      output_consistency_rate: null,
      is_short_probe_like: false,
    },
    timing_summary: null,
  });
  assert.equal(nodes["#rpt-short-probe-badge"].hidden, true);
  assert.equal(nodes["#rpt-timing-strip"].hidden, true);
  assert.match(JSON.stringify(nodes["#rpt-metrics-grid"].children), /-- \/ --/);

  // Short-probe workload triggers the soft notice badge
  renderReportMetricsPanel({
    decision_mode: "active_explore",
    output_protection: { enforced: true, auto_mutation_disabled: true },
    basic: {
      ttft_p50_ms: 42.3,
      ttft_p95_ms: 68.5,
      e2e_p50_ms: 120.0,
      e2e_p95_ms: 185.2,
      tpot_p50_ms: 12.1,
      tpot_p95_ms: 15.4,
      throughput_tok_s: 88.6,
      throughput_req_s: 4.2,
      avg_prompt_tokens: 256,
      avg_completion_tokens: 16,
      output_completeness_rate: 1.0,
      output_consistency_rate: 0.98,
      is_short_probe_like: true,
      workload_category: "short_probe",
    },
    timing_summary: {
      reused_server: true,
      server_startup_seconds: 0,
      policy_switch_seconds: 0.6,
      warmup_seconds: 1.2,
      measurement_seconds: 15.4,
      analysis_seconds: 0.3,
    },
  });
  assert.equal(nodes["#rpt-short-probe-badge"].hidden, false);
  assert.match(nodes["#rpt-short-probe-badge"].textContent, /短输出探测负载/);
  assert.equal(nodes["#rpt-timing-strip"].hidden, false);
  assert.match(JSON.stringify(nodes["#rpt-metrics-badges"].children), /模型输出保护已生效/);
  assert.match(JSON.stringify(nodes["#rpt-metrics-badges"].children), /常驻复用 · 免重载/);
});

test("BUG-UI-01: SSE null heartbeat does not hide timing strip or reuse badge and fmtDurationSec renders ms", () => {
  let stripRebuilds = 0;
  const makeTrackedBox = () => ({
    hidden: true,
    dataset: {},
    className: "",
    textContent: "",
    children: [],
    replaceChildren(...c) { stripRebuilds++; this.children = c; },
  });
  const strip = makeTrackedBox();
  const badge = { hidden: true, dataset: {}, className: "", textContent: "" };
  const phaseEl = { textContent: "" };
  const { renderTimingSummary, renderReuseBadge, handleMonitorSsePayload, fmtDurationSec } = renderers([], {
    nodes: { "#monitor-timing-strip": strip, "#home-reuse-badge": badge, "#home-run-phase": phaseEl },
  });

  // Millisecond formatting for 0 < val < 0.1
  assert.equal(fmtDurationSec(0.0008), "0.8ms");
  assert.equal(fmtDurationSec(0.013), "13ms");
  assert.equal(fmtDurationSec(0.0054), "5.4ms");
  assert.equal(fmtDurationSec(0), "0.0s");
  assert.equal(fmtDurationSec(0.6), "0.6s");

  // Render completed run timing summary & reuse badge
  const doneTiming = {
    total_server_startup_seconds: 12.4,
    total_policy_switch_seconds: 0.0008,
    total_warmup_seconds: 1.5,
    total_measurement_seconds: 24.0,
    total_analysis_seconds: 0.013,
    reused_server_runs: 3,
    cold_start_runs: 1,
  };
  renderReuseBadge("#home-reuse-badge", doneTiming, null);
  renderTimingSummary("#monitor-timing-strip", doneTiming, { title: "最近运行阶段耗时拆解" });
  assert.equal(strip.hidden, false);
  assert.equal(badge.hidden, false);
  assert.equal(stripRebuilds, 1);
  assert.match(JSON.stringify(strip.children), /0\.8ms/);
  assert.match(JSON.stringify(strip.children), /13ms/);

  // Re-rendering identical timing skips redundant DOM rebuild (zero jitter)
  renderTimingSummary("#monitor-timing-strip", doneTiming, { title: "最近运行阶段耗时拆解" });
  assert.equal(stripRebuilds, 1);

  // Idle SSE heartbeat with explicit null timing MUST NOT hide or clear strip/badge
  const hadActive = handleMonitorSsePayload({
    overview: { runs: [], comparisons: [], optimizations: [] },
    active_run_id: null,
    active_comparison_id: null,
    active_optimization_id: null,
    active_run_phase: null,
    active_run_reused_server: null,
    active_run_timing: null,
  });
  assert.equal(hadActive, false);
  assert.equal(strip.hidden, false);
  assert.equal(badge.hidden, false);
  assert.equal(stripRebuilds, 1);
  assert.match(badge.textContent, /常驻复用 3 次/);

  // Active SSE payload with valid timing updates live strip; subsequent null timing keeps it visible
  handleMonitorSsePayload({
    active_run_id: "run-live-1",
    active_run_phase: "measuring",
    active_run_reused_server: true,
    active_run_timing: { server_startup_seconds: 0, policy_switch_seconds: 0.002, measurement_seconds: 5.2, reused_server: true },
  });
  assert.equal(strip.hidden, false);
  assert.equal(badge.hidden, false);
  assert.match(badge.textContent, /常驻复用 · 免重载/);
  const rebuildsBeforeNull = stripRebuilds;
  handleMonitorSsePayload({
    active_run_id: "run-live-1",
    active_run_phase: "measuring",
    active_run_reused_server: null,
    active_run_timing: null,
  });
  assert.equal(strip.hidden, false);
  assert.equal(badge.hidden, false);
  assert.equal(stripRebuilds, rebuildsBeforeNull);
});

test("BUG-B-07: completed loop status forces 100% progress bar and pill", () => {
  const pill = { textContent: "" };
  const bar = { style: {}, classList: { toggle() {} } };
  const svg = {
    setAttribute() {},
    querySelectorAll: () => [],
    querySelector: () => null,
    classList: { toggle() {}, add() {}, remove() {} },
  };
  const { renderLoopStages } = renderers([], {
    nodes: { "#loop-flow": svg, "#loop-progress-pill": pill, "#loop-progress-bar": bar },
  });
  renderLoopStages({}, {
    mode: "static",
    isRunning: false,
    isCompleted: true,
    decisionCode: "provisional_adopt",
    progressPct: 98,
    round: 1,
    maxRounds: 1,
  });
  assert.equal(pill.textContent, "100% 完成");
  assert.equal(bar.style.width, "100.0%");
});

test("BUG-B-01: WP-9 pair output consistency and exploration balanced criteria render without false mismatch", () => {
  const { evaluatePairOutputConsistency, renderTrials } = renderers();

  // Direct backend output_acceptable flag wins even with differing digests
  const accepted = evaluatePairOutputConsistency({
    baseline: { output_digest: "aaa", output_count: 48 },
    candidate: { output_digest: "bbb", output_count: 48 },
    output_acceptable: true,
    output_consistency_rate: 0.875,
    output_similarity_rate: 0.981,
  });
  assert.equal(accepted.acceptable, true);
  assert.match(accepted.label, /通过（一致率 87\.5% · 相似度 98\.1%）/);

  // Free-text fallback: >=80% exact, or >=65% exact and >=77% similarity
  const wp9Pass = evaluatePairOutputConsistency({
    baseline: { output_digest: "aaa", config: { batch_invariant: false } },
    candidate: { output_digest: "bbb", config: { batch_invariant: false } },
    output_consistency_rate: 0.875,
    output_similarity_rate: 0.981,
  });
  assert.equal(wp9Pass.acceptable, true);
  for (const [rate, sim, expected] of [[0.80, 0.10, true], [0.799, 0.76, false], [0.65, 0.77, true], [0.65, 0.769, false], [0.649, 1, false]]) {
    assert.equal(evaluatePairOutputConsistency({
      baseline: { output_digest: 'a' }, candidate: { output_digest: 'b' },
      output_consistency_rate: rate, output_similarity_rate: sim,
    }).acceptable, expected);
  }

  // Strict batch_invariant still rejects mismatched digests
  const strictFail = evaluatePairOutputConsistency({
    baseline: { output_digest: "aaa", config: { batch_invariant: true } },
    candidate: { output_digest: "bbb", config: { batch_invariant: true } },
    output_consistency_rate: 0.875,
    output_similarity_rate: 0.981,
  });
  assert.equal(strictFail.acceptable, false);
  assert.equal(strictFail.label, "不一致");

  // renderTrials in exploration mode uses balanced_pass and shows 1/1 passed without false mismatch
  const body = { replaceChildren(...n) { this.serialized = JSON.stringify(n); } };
  const box = { dataset: { task: "opt-wp9" }, querySelector: (sel) => (sel === ".collapse-body" ? body : null) };
  renderTrials(box, {
    kind: "optimization",
    id: "opt-wp9",
    quick_explore: true,
    basic: { status: "completed", final_decision: { decision: "provisional_adopt" } },
    round_progress: { minimum_ttft_gain_pct: 5 },
    rounds: [{
      round: 1,
      evaluated: true,
      outcome: "provisional_accept",
      evaluation_mode: "exploration",
      baseline_config: { policy: "gpu_only", gpu_policy: "gpu_lru", batch_invariant: false },
      candidate_config: { policy: "gpu_only", gpu_policy: "gpu_lfu", batch_invariant: false },
      exploration_metrics: { pairs: [{ repeat: 1, balanced_pass: true }] },
      pairs: [{
        repeat: 1,
        output_consistency_rate: 0.875,
        output_similarity_rate: 0.981,
        baseline: { output_digest: "d1", request_summary: { client_ttft_ms_p95: 25.0, client_e2e_ms_p95: 200.0, successful_requests_per_second: 5.0 } },
        candidate: { output_digest: "d2", request_summary: { client_ttft_ms_p95: 24.5, client_e2e_ms_p95: 195.0, successful_requests_per_second: 5.3 } },
      }],
    }],
  });
  assert.match(body.serialized, /通过（一致率 87\.5% · 相似度 98\.1%）/);
  assert.match(body.serialized, /探索模式（均衡门槛 \/ 缓存命中联合达标），当前 1\/1 组达标/);
  assert.doesNotMatch(body.serialized, /首 token P95 改善率须每组 > 5%/);
});

test("BUG-B-04 & BUG-B-05: live_multi and adaptive_lru allow quick_explore and live_multi locks single CPU budget", () => {
  const r = renderers([], {
    nodes: {
      "#opt-strategy": { value: "live_multi" },
      "#opt-window": { value: "60" },
      "#cpu-candidates": { value: "cpu_lru,cpu_sieve,cpu_lfu" },
      "#cpu-kv-blocks": { value: "72" },
      "#opt-budgets": { value: "72,96" },
      "#opt-exploration": { checked: true },
      "#opt-repetitions": { value: "3" },
      "#opt-live": { checked: true },
      "#opt-token-limit": { value: "0" },
    },
  });
  const liveOpt = r.collectOptimizationOptions();
  assert.equal(liveOpt.quick_explore, true);
  assert.equal(liveOpt.repetitions, 1);
  assert.deepEqual(Array.from(liveOpt.budgets), [72]);

  // adaptive_lru also supports quick_explore while keeping live=false
  r.nodes["#opt-strategy"].value = "adaptive_lru";
  const lruOpt = r.collectOptimizationOptions();
  assert.equal(lruOpt.strategy, "adaptive_lru");
  assert.equal(lruOpt.quick_explore, true);
  assert.equal(lruOpt.repetitions, 1);
  assert.equal(lruOpt.live, false);
  assert.deepEqual(Array.from(lruOpt.budgets), [72, 96]);
});

test("BUG-B-03: buildDecisionSubText avoids duplicating identical decision label and summary", () => {
  const { buildDecisionSubText } = renderers();
  const sub = buildDecisionSubText(
    {
      kind: "optimization",
      basic: { policy: "gpu_only", gpu_policy: "gpu_lru", status: "completed" },
      round_progress: { current_round: 0, max_rounds: 1, completed_runs: 5, total_runs: 5, stop_reason: "screen_no_gain", stop_label: "试跑综合得分未超过零，保留基线" },
    },
    { summary: "试跑综合得分未超过零，保留基线" },
    { label: "试跑综合得分未超过零，保留基线" }
  );
  assert.notEqual(sub, "试跑综合得分未超过零，保留基线");
  assert.match(sub, /GPU-LRU/);
  assert.match(sub, /第 0\/1 轮/);
  assert.match(sub, /screen_no_gain/);
});

test("BUG-A-02 & BUG-A-07: missing C compiler disables batch_invariant and fixed_comparison reveals batch launch button", () => {
  const cb = { checked: true, disabled: false, title: "" };
  const hint = { hidden: true, textContent: "", classList: { add() {}, remove() {} } };
  const launchBtn = { hidden: true, textContent: "" };
  const r = renderers([], {
    nodes: {
      "#batch-invariant": cb,
      "#batch-invariant-hint": hint,
      "#batch-launch-btn": launchBtn,
      "#start-button": { textContent: "" },
    },
  });

  // Missing C compiler unchecks, disables, and displays clear alert hint
  r.applyEnvironmentCapabilities({ c_compiler_available: false });
  assert.equal(cb.checked, false);
  assert.equal(cb.disabled, true);
  assert.equal(hint.hidden, false);
  assert.match(hint.textContent, /未检测到 C 编译器/);
  assert.equal(r.collectRunFormConfig().batch_invariant, false);

  // Undefined c_compiler_available preserves compatibility (enabled)
  cb.disabled = false;
  cb.checked = true;
  r.applyEnvironmentCapabilities({});
  assert.equal(cb.disabled, false);
  assert.equal(cb.checked, true);
  assert.equal(hint.hidden, true);
  assert.equal(r.collectRunFormConfig().batch_invariant, true);

  // BUG-A-07: fixed_comparison unhides #batch-launch-btn; single hides it
  r.syncWorkbenchModeUi("fixed_comparison");
  assert.equal(launchBtn.hidden, false);
  assert.equal(launchBtn.textContent, "立即启动批次对照");
  r.syncWorkbenchModeUi("single");
  assert.equal(launchBtn.hidden, true);
});

test("BUG-A-06: resolveEndedTaskNotice distinguishes completed, failed, and cancelled across run/comparison/optimization", () => {
  const { resolveEndedTaskNotice } = renderers();
  const lists = {
    runs: [
      { run_id: "r-ok", status: "completed" },
      { run_id: "r-fail", status: "failed" },
    ],
    comparisons: [
      { comparison_id: "cmp-ok", status: "completed" },
      { comparison_id: "cmp-stop", status: "interrupted" },
    ],
    optimizations: [
      { optimization_id: "opt-cancel", status: "cancelled" },
    ],
  };
  assert.equal(resolveEndedTaskNotice({ kind: "comparison", id: "cmp-ok" }, lists).text, "任务已完成 · cmp-ok");
  assert.equal(resolveEndedTaskNotice({ kind: "comparison", id: "cmp-stop" }, lists).text, "任务已停止运行 · cmp-stop");
  assert.equal(resolveEndedTaskNotice({ kind: "run", id: "r-ok" }, lists).text, "任务已完成 · r-ok");
  assert.equal(resolveEndedTaskNotice({ kind: "run", id: "r-fail" }, lists).text, "任务执行失败 · r-fail");
  assert.equal(resolveEndedTaskNotice({ kind: "optimization", id: "opt-cancel" }, lists).text, "任务已停止运行 · opt-cancel");
});

test("BUG-A-10 & Fix-2 badges: trend comparability group matches run_id and single_run badges render distinct classes", () => {
  const { findComparabilityGroupForRun, decisionBadgeMeta, toneForDecision } = renderers();

  const groups = [
    { key: "Qwen2.5-0.5B|smoke.jsonl|cat=normal|req=24|conc=1|tok=32|len=1024|gpu=65", latest_run_id: "run-24", count: 4 },
    { key: "Qwen2.5-0.5B|kv-hotspot-revisit.jsonl|cat=kv_reuse|req=48|conc=1|tok=64|len=512|gpu=33", latest_run_id: "run-48-latest", count: 2 },
  ];
  const matched = findComparabilityGroupForRun(
    groups,
    {
      run_id: "run-48-older",
      config: {
        model_path: "/models/Qwen2.5-0.5B",
        workload_path: "workloads/kv-hotspot-revisit.jsonl",
        requests: 48,
        concurrency: 1,
        max_tokens: 64,
        max_model_len: 512,
        gpu_kv_blocks: 33,
      },
    },
    [{ run_id: "run-24" }]
  );
  assert.equal(matched, groups[1].key);

  const slo = decisionBadgeMeta("single_run_slo_violation");
  assert.equal(slo.pillClass, "pill-alert");
  assert.equal(slo.label, "SLO 越限，需调整配置");
  assert.equal(toneForDecision("single_run_slo_violation"), "pill-alert");

  const obs = decisionBadgeMeta("single_run_observed");
  assert.equal(obs.pillClass, "pill-info");
  assert.equal(obs.label, "单次观测完成（未进行策略对照）");
  assert.equal(toneForDecision("single_run_observed"), "pill-info");
});

test("BUG-A-05 & BUG-A-08: manual decisions panel displays saved decisions and submits PUT request", async () => {
  const calls = [];
  const container = { hidden: true, children: [], replaceChildren(...c) { this.children = c; } };
  const { normalizeManualDecisions, renderManualDecisionsPanel } = renderers([], {
    fetch: async (url, opts) => {
      calls.push({ url, method: opts.method, body: JSON.parse(opts.body) });
      return { ok: true, text: async () => JSON.stringify({ trace_profile: "sampling", outcome: "rollback", reason: "吞吐回归", recorded_at_utc: "2026-12-21T13:20:00Z" }) };
    },
  });

  const savedList = normalizeManualDecisions({
    manual_decisions: {
      sampling: { outcome: "rollback", reason: "延迟抖动", recorded_at_utc: "2026-12-21T13:15:00Z", candidate_policy: "cpu_lru" },
    },
  });
  assert.equal(savedList.length, 1);
  assert.equal(savedList[0].profile, "sampling");
  assert.equal(savedList[0].outcome, "rollback");

  let onSavedCalled = false;
  renderManualDecisionsPanel(container, {
    comparisonId: "cmp-123",
    decisions: savedList,
    profiles: ["off", "sampling"],
    candidatePolicies: ["cpu_lru"],
    onSaved: async () => { onSavedCalled = true; },
  });
  assert.equal(container.hidden, false);
  const serialized = JSON.stringify(container.children);
  assert.match(serialized, /延迟抖动/);
  assert.match(serialized, /2026-12-21T13:15:00Z/);
  assert.match(serialized, /保存人工决策/);

  // Simulate submitting the manual decision form and verify PUT request + onSaved callback
  const formEl = container.children.find((c) => c.tagName === "FORM");
  assert.ok(formEl && formEl._listeners?.submit?.length);
  const profileSel = formEl.children.find((c) => c["data-role"] === "md-profile");
  const outcomeSel = formEl.children.find((c) => c["data-role"] === "md-outcome");
  const reasonInp = formEl.children.find((c) => c["data-role"] === "md-reason");
  profileSel.value = "sampling";
  outcomeSel.value = "rollback";
  reasonInp.value = "吞吐回归";
  formEl._listeners.submit[0]({ preventDefault() {} });
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, "/api/v1/comparisons/cmp-123/decisions/sampling");
  assert.equal(calls[0].method, "PUT");
  assert.deepEqual(calls[0].body, { outcome: "rollback", reason: "吞吐回归", candidate_policy: "cpu_lru" });
  assert.equal(onSavedCalled, true);
});

test("BUG-B-01: cache_hit_pass counts pair as passing in exploration trial table", () => {
  const { renderTrials } = renderers();
  const body = { serialized: "", replaceChildren(...n) { this.serialized = JSON.stringify(n); } };
  const box = { dataset: { task: "opt-cache-hit" }, querySelector: (sel) => (sel === ".collapse-body" ? body : null) };
  renderTrials(box, {
    kind: "optimization",
    id: "opt-cache-hit",
    quick_explore: true,
    basic: { status: "completed", final_decision: { decision: "provisional_adopt" } },
    round_progress: { minimum_ttft_gain_pct: 5 },
    rounds: [{
      round: 1,
      evaluated: true,
      candidate_label: "gpu_lfu",
      outcome: "provisional_accept",
      reason: "exploration_cache_hit_gain",
      evaluation_mode: "exploration",
      exploration_metrics: {
        pairs: [{ repeat: 1, balanced_pass: false, cache_hit_pass: true }],
      },
      pairs: [{
        repeat: 1,
        output_acceptable: true,
        output_consistency_rate: 0.958,
        output_similarity_rate: 0.991,
        baseline: { output_digest: "a", request_summary: { client_ttft_ms_p95: 16.12, client_e2e_ms_p95: 364.82, successful_requests_per_second: 3.1 } },
        candidate: { output_digest: "b", request_summary: { client_ttft_ms_p95: 15.69, client_e2e_ms_p95: 356.72, successful_requests_per_second: 3.16 } },
      }],
    }],
  });
  assert.match(body.serialized, /当前 1\/1 组达标/);
  assert.doesNotMatch(body.serialized, /当前 0\/1 组达标/);
});
