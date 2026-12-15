// Run with node --test tests/test_frontend.cjs. No browser dependencies.
const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");

function renderers(events = []) {
  function node() {
    return {
      children: [],
      appendChild(child) { this.children.push(child); },
      setAttribute(key, value) { this[key] = value; },
      replaceChildren(...children) { this.children = children; },
    };
  }
  const nodes = {
    "#report-chart": node(), "#home-delta-strip": node(), "#timeline-rows": node(),
    "#timeline-panel": { open: true }, "#run-context": { value: "sample" },
  };
  const context = {
    document: {
      querySelector: id => nodes[id], createElement: node,
      createTextNode: text => ({ textContent: text }), addEventListener() {},
    },
    AbortController,
    fetch: async () => ({ ok: true, text: async () => JSON.stringify({ events }) }),
  };
  const app = fs.readFileSync(path.join(__dirname, "../app/static/app.js"), "utf8");
  vm.runInNewContext(app.replace("// ---------- Bootstrap ----------",
    "globalThis.render = { drawReportChart, renderHomeDeltaStrip, refreshHomeTimeline, cacheLabel };"), context);
  return { nodes, ...context.render };
}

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
});
