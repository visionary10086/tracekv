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
      addEventListener() {},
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
      addEventListener() {},
    },
    window: {
      devicePixelRatio: 1,
      setTimeout,
      clearTimeout,
      setInterval,
      clearInterval,
      matchMedia: () => ({ matches: false }),
      addEventListener() {},
    },
    getComputedStyle: () => ({ getPropertyValue: () => "" }),
    AbortController,
    setTimeout,
    clearTimeout,
    fetch: custom.fetch || (async () => ({ ok: true, text: async () => JSON.stringify({ events }) })),
  };
  const app = fs.readFileSync(path.join(__dirname, "../app/static/app.js"), "utf8");
  vm.runInNewContext(app.replace("// ---------- Bootstrap ----------",
    "globalThis.render = { state, collectOptimizationOptions, renderTrials, drawReportChart, renderHomeDeltaStrip, refreshHomeTimeline, cacheLabel, fmtNum, fmtSignedPct, drawLineSeriesChart, drawEvents, drawTrendChart, enqueueLoopSteps, runMonitorTick, openRunDetailDrawer, isCacheableStatus, withButtonBusy };"), context);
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
