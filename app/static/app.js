/* TraceKV — Liquid Glass Frontend Controller */

(() => {
  "use strict";

  const PAGE = document.body?.dataset?.page || "monitor";

  const state = {
    runs: [],
    comparisons: [],
    preset: null,
    selectedRunId: "",
    selectedComparisonId: "",
    activeJob: null,
    wasRunning: false,
    timelineCursor: null,
    trendData: null,
    trendPoints: [],
    trendHoverIndex: -1,
    trendSelectedRunId: "",
    monitorTimer: null,
    reportKind: "run",
  };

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

  function fmtNum(value, digits = 1, unit = "") {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "--";
    const num = Number(value);
    return `${num.toFixed(digits)}${unit ? " " + unit : ""}`;
  }

  function fmtCompactVal(value) {
    if (value === null || value === undefined) return "-";
    if (typeof value === "number" && Number.isFinite(value)) {
      return String(Number(value.toFixed(2)));
    }
    return String(value);
  }

  function fmtSignedPct(value) {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "--";
    const num = Number(value);
    const sign = num > 0 ? "+" : "";
    return `${sign}${num.toFixed(1)}%`;
  }

  function fmtShortRunOption(run) {
    const cfg = run.config || {};
    const policy = cfg.policy || "run";
    const id = String(run.run_id || "");
    const tMatch = id.match(/T(\d{2})(\d{2})(\d{2})Z/);
    const timePart = tMatch ? `${tMatch[1]}:${tMatch[2]}:${tMatch[3]}` : id.slice(0, 12);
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
    const id = String(comp.comparison_id || "");
    const tMatch = id.match(/T(\d{2})(\d{2})(\d{2})Z/);
    const timePart = tMatch ? `${tMatch[1]}:${tMatch[2]}:${tMatch[3]}` : id.slice(0, 14);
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
      throw new Error(payload?.detail || payload?.message || `HTTP ${res.status}`);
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
    if (preset.mode === "fixed_comparison" || preset.mode === "long_auto_loop") {
      const policies = Array.isArray(cc.policies) ? cc.policies.join("/") : rc.policy || "-";
      const reps = preset.mode === "long_auto_loop" ? Math.max(Number(cc.repetitions || 6), 6) : cc.repetitions || 3;
      return `${policies} · ${reps} 轮对照 · ${rc.requests || 24} req · ${rc.trace_profile || "sched_mem_io"}`;
    }
    return `${rc.policy || "baseline"} · ${rc.requests || 24} req · 并发 ${rc.concurrency || 4} · KV ${rc.gpu_kv_blocks || 512}/${rc.cpu_kv_blocks ?? 256} · ${rc.trace_profile || "sched_mem_io"}`;
  }

  function classifyDecision(code) {
    const c = String(code || "").toLowerCase();
    if (["adopt_candidate", "accept", "improved", "ok", "completed", "passed"].includes(c)) return "accept";
    if (["reject_candidate", "output_mismatch", "reject", "regression", "regressed", "failed", "error"].includes(c)) return "regression";
    if (["insufficient_data", "incomparable", "requires_repeated_comparison", "defer_for_cpu_contention", "warn", "warning"].includes(c)) return "insufficient";
    if (["keep_baseline", "keep", "unchanged"].includes(c)) return "keep";
    if (c === "running") return "running";
    return "";
  }

  function toneForDecision(code) {
    const kind = classifyDecision(code);
    if (kind === "accept" || kind === "keep") return "pill-ok";
    if (kind === "regression") return "pill-alert";
    if (kind === "insufficient") return "pill-warn";
    if (kind === "running") return "pill-running";
    return "";
  }

  function truncNote(text, limit = 16) {
    const s = String(text || "").trim();
    if (!s) return "";
    return s.length > limit ? `${s.slice(0, limit - 1)}…` : s;
  }

  // ---------- Unified Decision & Detail Drawer Rendering ----------

  function renderDecisionCard(container, record) {
    if (!container) return;
    if (!record) {
      container.replaceChildren(
        el("div", { class: "glass-inset", text: "暂无结构化决策记录。" })
      );
      return;
    }

    const concl = record.final_decision || record.conclusion || {};
    const pillClass = toneForDecision(concl.decision);
    const reasonSummary = record.candidate_reasons?.summary;

    const metaGrid = el("div", { class: "decision-meta" }, [
      el("div", {}, [
        el("span", { class: "decision-meta-label", text: "决策判定" }),
        el("strong", { text: concl.label || concl.decision || "--" }),
      ]),
      el("div", {}, [
        el("span", { class: "decision-meta-label", text: "推荐下一步" }),
        el("span", { text: concl.next_action || record.next_action || "--" }),
      ]),
      el("div", {}, [
        el("span", { class: "decision-meta-label", text: "候选 / 策略" }),
        el("span", { text: record.strategy_name || record.recommended_policy || record.strategy_id || record.policy || "--" }),
      ]),
    ]);

    const summaryBox = el("div", { class: "glass-inset" }, [
      el("div", { style: "display:flex;align-items:center;gap:8px;margin-bottom:6px;flex-wrap:wrap;" }, [
        el("span", { class: `pill ${pillClass}`.trim(), text: concl.label || "结论" }),
        el("span", { class: "section-sub mono", text: record.run_id || record.comparison_id || record.record_id || "" }),
      ]),
      el("div", { style: "font-size:13px;line-height:1.55;", text: concl.summary || record.summary || "--" }),
      reasonSummary
        ? el("div", { class: "section-sub", style: "margin-top:6px;", text: `原因依据：${reasonSummary}` })
        : null,
    ]);

    const blocks = [summaryBox, metaGrid];

    const diffs = Array.isArray(record.config_diff) ? record.config_diff : [];
    if (diffs.length) {
      const rows = diffs.map((d) =>
        el("tr", {}, [
          el("td", { text: d.label || d.field || "-" }),
          el("td", { class: "mono", text: fmtCompactVal(d.baseline) }),
          el("td", { class: "mono", text: fmtCompactVal(d.current) }),
          el("td", { text: d.changed ? "已调整" : "一致" }),
        ])
      );
      blocks.push(
        el("div", { class: "glass-inset" }, [
          el("div", { class: "field-label", style: "margin-bottom:6px;", text: "参数调整对照" }),
          el("table", { class: "glass-table" }, [
            el("thead", {}, el("tr", {}, [
              el("th", { text: "参数项" }),
              el("th", { text: "基线" }),
              el("th", { text: "当前" }),
              el("th", { text: "状态" }),
            ])),
            el("tbody", {}, rows),
          ]),
        ])
      );
    }

    const metrics = Array.isArray(record.metric_changes) ? record.metric_changes : [];
    if (metrics.length) {
      const mRows = metrics.map((m) => {
        const pct = m.relative_change_pct ?? m.delta_pct;
        const unit = m.unit ? ` ${m.unit}` : "";
        return el("tr", {}, [
          el("td", { text: m.label || m.metric || "-" }),
          el("td", { class: "mono", text: `${fmtCompactVal(m.baseline)}${unit}` }),
          el("td", { class: "mono", text: `${fmtCompactVal(m.current)}${unit}` }),
          el("td", { class: "mono", text: pct != null ? fmtSignedPct(pct) : String(m.delta_display || "-") }),
        ]);
      });
      blocks.push(
        el("div", { class: "glass-inset" }, [
          el("div", { class: "field-label", style: "margin-bottom:6px;", text: "指标变化明细" }),
          el("table", { class: "glass-table" }, [
            el("thead", {}, el("tr", {}, [
              el("th", { text: "指标" }),
              el("th", { text: "对比基准" }),
              el("th", { text: "当前数值" }),
              el("th", { text: "变化幅度" }),
            ])),
            el("tbody", {}, mRows),
          ]),
        ])
      );
    }

    container.replaceChildren(...blocks);
  }

  function computeAdjacentConfigDiff(prevCfg, currCfg) {
    if (!prevCfg || !currCfg) return [];
    const fields = [
      ["policy", "缓存策略"],
      ["trace_profile", "Trace 档位"],
      ["gpu_kv_blocks", "GPU KV Blocks"],
      ["cpu_kv_blocks", "CPU KV Blocks"],
      ["requests", "请求总数"],
      ["concurrency", "并发数"],
      ["max_tokens", "Max Tokens"],
    ];
    return fields
      .filter(([key]) => String(prevCfg[key] ?? "") !== String(currCfg[key] ?? ""))
      .map(([key, label]) => ({
        field: key,
        label,
        prev: prevCfg[key],
        curr: currCfg[key],
      }));
  }

  async function openRunDetailDrawer(drawerEl, runId, extraTrendItem = null, prevRunId = "") {
    if (!drawerEl || !runId) return;
    drawerEl.hidden = false;
    drawerEl.replaceChildren(el("div", { class: "section-sub", text: `正在加载 ${runId} 的详细参数调整与报告…` }));

    try {
      const [rv, currDetail, prevDetail] = await Promise.all([
        apiJson(`/api/v1/runs/${encodeURIComponent(runId)}/report-view`),
        apiJson(`/api/v1/runs/${encodeURIComponent(runId)}`).catch(() => null),
        prevRunId ? apiJson(`/api/v1/runs/${encodeURIComponent(prevRunId)}`).catch(() => null) : Promise.resolve(null),
      ]);

      const basic = rv.basic || {};
      const decision = basic.final_decision || {};
      const issues = Array.isArray(rv.issues) ? rv.issues : [];
      const diffs = (Array.isArray(rv.config_diff) ? rv.config_diff : []).filter((d) => d.changed);
      const changes = Array.isArray(rv.metric_changes) ? rv.metric_changes : [];
      const adjDiffs = computeAdjacentConfigDiff(prevDetail?.manifest?.config, currDetail?.manifest?.config);

      const header = el("div", { class: "section-head", style: "margin-bottom:10px;" }, [
        el("div", {}, [
          el("h3", { text: `${runId} · ${basic.strategy_name || basic.strategy_id || ""}` }),
          el("span", {
            class: "section-sub",
            text: `Profile: ${basic.trace_profile || "-"} · GPU KV ${basic.gpu_kv_blocks ?? "-"} · CPU KV ${basic.cpu_kv_blocks ?? "-"}`,
          }),
        ]),
        el("div", { class: "topbar-actions" }, [
          el("span", { class: `pill ${toneForDecision(decision.decision)}`.trim(), text: decision.label || decision.decision || basic.status || "已完成" }),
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

      const metricsRow = el("div", { class: "grid-4", style: "margin-bottom:10px;" }, [
        el("div", { class: "kpi-tile" }, [
          el("span", { class: "kpi-label", text: "E2E P95" }),
          el("span", { class: "kpi-value", style: "font-size:18px;", text: fmtNum(basic.e2e_p95_ms, 1, "ms") }),
          el("span", { class: "kpi-sub", text: `TTFT P95: ${fmtNum(basic.ttft_p95_ms, 1, "ms")}` }),
        ]),
        el("div", { class: "kpi-tile" }, [
          el("span", { class: "kpi-label", text: "吞吐量" }),
          el("span", { class: "kpi-value", style: "font-size:18px;", text: fmtNum(basic.throughput_tok_s, 1, "tok/s") }),
          el("span", { class: "kpi-sub", text: `成功 ${basic.successful_requests ?? 0}/${basic.planned_requests ?? 0}` }),
        ]),
        el("div", { class: "kpi-tile" }, [
          el("span", { class: "kpi-label", text: "较上次综合变化" }),
          el("span", {
            class: "kpi-value",
            style: "font-size:18px;",
            text: extraTrendItem ? fmtSignedPct(extraTrendItem.delta_vs_prev_pct) : "--",
          }),
          el("span", {
            class: "kpi-sub",
            text: extraTrendItem ? `较基线 ${fmtSignedPct(extraTrendItem.delta_vs_base_pct)}` : "单次视角",
          }),
        ]),
        el("div", { class: "kpi-tile" }, [
          el("span", { class: "kpi-label", text: "相邻调参项" }),
          el("span", { class: "kpi-value", style: "font-size:18px;", text: `${(adjDiffs.length || diffs.length)} 项` }),
          el("span", {
            class: "kpi-sub",
            text:
              adjDiffs.map((d) => `${d.label}:${d.prev}→${d.curr}`).join(", ") ||
              diffs.map((d) => `${d.label}:${d.baseline}→${d.current}`).join(", ") ||
              "参数与前次/基线一致",
          }),
        ]),
      ]);

      const conclusionBox = el("div", { class: "glass-inset", style: "margin-bottom:10px;font-size:13px;" }, [
        el("strong", { text: "结论摘要：" }),
        el("span", { text: decision.summary || "暂无" }),
        decision.next_action ? el("div", { class: "section-sub", style: "margin-top:4px;", text: `建议动作：${decision.next_action}` }) : null,
      ]);

      const parts = [header, metricsRow, conclusionBox];

      if (prevRunId) {
        parts.push(
          el("div", { class: "glass-inset", style: "margin-bottom:10px;" }, [
            el("div", { class: "field-label", style: "margin-bottom:6px;", text: `较紧邻前一次 (${prevRunId}) 参数差异` }),
            adjDiffs.length
              ? el("div", { style: "display:flex;flex-wrap:wrap;gap:6px;" }, adjDiffs.map((d) =>
                  el("span", { class: "pill pill-running", text: `${d.label}: ${fmtCompactVal(d.prev)} → ${fmtCompactVal(d.curr)}` })
                ))
              : el("span", { class: "section-sub", text: "核心实验参数与紧邻前一次完全一致。" }),
          ])
        );
      }

      const adjMetricFallback = (metricKey, currVal) => {
        if (!prevDetail?.summary) return null;
        const pSum = prevDetail.summary;
        const val = pSum[metricKey];
        if (typeof val !== "number" || !Number.isFinite(val) || typeof currVal !== "number" || val === 0) return null;
        return { base: val, pct: ((currVal - val) / Math.abs(val)) * 100 };
      };

      const metricKeyMap = {
        client_ttft_ms_p95: "client_ttft_ms_p95",
        client_e2e_ms_p95: "client_e2e_ms_p95",
        client_tpot_estimate_ms_p95: "client_tpot_estimate_ms_p95",
        successful_output_tokens_per_second: "successful_output_tokens_per_second",
        prefix_cache_hit_ratio: "prefix_cache_hit_ratio",
      };

      if (changes.length) {
        parts.push(
          el("div", { class: "glass-inset", style: "margin-bottom:10px;" }, [
            el("div", { class: "field-label", style: "margin-bottom:6px;", text: prevRunId && !changes.some((x) => x.baseline != null) ? "较紧邻前一次指标变化" : "指标变化详情" }),
            el("div", { style: "display:flex;flex-wrap:wrap;gap:8px;" }, changes.map((c) => {
              let base = c.baseline;
              let pct = c.relative_change_pct ?? c.delta_pct;
              if (base == null && metricKeyMap[c.metric]) {
                const fb = adjMetricFallback(metricKeyMap[c.metric], c.current);
                if (fb) {
                  base = fb.base;
                  pct = fb.pct;
                }
              }
              return el("span", {
                class: "pill",
                text: `${c.label || c.metric}: ${fmtCompactVal(base)} → ${fmtCompactVal(c.current)} (${pct != null ? fmtSignedPct(pct) : (c.delta_display || "-")})`,
              });
            })),
          ])
        );
      }

      if (issues.length) {
        parts.push(
          el("div", { class: "issue-list" }, issues.slice(0, 4).map((iss) =>
            el("div", { class: `issue-item ${iss.severity || "info"}` }, [
              el("strong", { style: "font-size:12.5px;", text: iss.title || "诊断项" }),
              el("span", { class: "section-sub", text: iss.detail || "" }),
            ])
          ))
        );
      }

      drawerEl.replaceChildren(...parts);
    } catch (err) {
      drawerEl.replaceChildren(el("div", { class: "issue-item critical", text: `加载详情失败：${err.message}` }));
    }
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
      const deltaColor =
        deltaPrev == null ? "" : deltaPrev >= 0 ? "color: var(--green); font-weight: 700;" : "color: var(--red); font-weight: 700;";
      return el(
        "button",
        {
          type: "button",
          class: `history-row${item.run_id === selectedId ? " selected" : ""}`,
          onclick: (ev) => {
            qsa(".history-row", container).forEach((n) => n.classList.remove("selected"));
            ev.currentTarget.classList.add("selected");
            openRunDetailDrawer(drawerEl, item.run_id, item, prevRunId);
          },
        },
        [
          el("span", { class: "mono truncate", text: item.run_id }),
          el("span", { class: "truncate", text: item.strategy_name || item.policy || "-" }),
          el("span", { class: "mono", text: `得分 ${fmtNum(item.composite_score, 1)}` }),
          el("span", { class: "mono", style: deltaColor, text: `较上次 ${fmtSignedPct(deltaPrev)}` }),
          el("span", { class: "mono", text: `E2E ${fmtNum(item.e2e_p95_ms, 0, "ms")}` }),
          el("span", { class: "truncate section-sub", text: `${item.trace_profile || "-"} · KV ${item.gpu_kv_blocks ?? "-"}/${item.cpu_kv_blocks ?? "-"}` }),
          el("span", { class: `pill ${toneForDecision(item.decision_code)}`.trim(), text: item.decision_label || "查看" }),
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

  function renderLoopStages(loopStages = {}, opts = {}) {
    const svg = qs("#loop-flow");
    if (!svg) return;

    const decisionKind = classifyDecision(opts.decisionCode);
    const isRunning = Boolean(opts.isRunning);
    const isCompleted = Boolean(opts.isCompleted);
    const activePhase = String(opts.activePhase || "").toLowerCase();

    const stageMap = {
      collect: loopStages.collect || { status: isRunning ? "running" : "idle", note: "遥测采集" },
      diagnose: loopStages.diagnose || { status: "idle", note: "瓶颈识别" },
      strategy: loopStages.strategy || { status: "idle", note: "候选推荐" },
      controller: loopStages.controller || { status: isRunning ? "running" : "idle", note: "闭环调度" },
      evaluate: loopStages.evaluate || { status: "idle", note: "量化对比" },
      report: loopStages.report || { status: "idle", note: "结论输出" },
    };

    // Normalize completed baseline-kept runs cleanly to completed state instead of ambiguous gray pending
    if (isCompleted && !isRunning) {
      if (String(stageMap.evaluate?.status).toLowerCase() === "pending" && (decisionKind === "keep" || decisionKind === "accept")) {
        stageMap.evaluate = { status: "ok", note: stageMap.evaluate?.note || "已完成评价" };
      }
    }

    if (isRunning) {
      if (activePhase.includes("diagnos")) stageMap.diagnose = { status: "running", note: "跨层诊断中" };
      else if (activePhase.includes("strateg") || activePhase.includes("advic")) stageMap.strategy = { status: "running", note: "策略生成中" };
      else if (activePhase.includes("eval") || activePhase.includes("analy")) stageMap.evaluate = { status: "running", note: "量化评估中" };
      else stageMap.collect = { status: "running", note: "正在采样运行" };
    }

    const stageOrder = ["collect", "diagnose", "strategy", "controller", "evaluate", "report"];
    let doneCount = 0;
    let runningCount = 0;
    for (const key of stageOrder) {
      const cls = stageToNodeClass(stageMap[key]?.status);
      if (cls === "state-ok" || cls === "state-warn" || cls === "state-alert") doneCount += 1;
      if (cls === "state-running") runningCount += 1;
    }

    const pct = isRunning
      ? Math.max(18, Math.min(92, Math.round(((doneCount + 0.5) / stageOrder.length) * 100)))
      : doneCount === 0
      ? 0
      : Math.round((doneCount / stageOrder.length) * 100);

    const bar = qs("#loop-progress-bar");
    if (bar) {
      bar.style.width = `${pct}%`;
      bar.classList.toggle("running", isRunning || runningCount > 0);
    }
    setText("#loop-progress-pill", isRunning ? `运行中 · ${pct}%` : `${pct}% 完成`);

    qsa(".loop-node", svg).forEach((node) => {
      const name = node.getAttribute("data-node");
      const stage = node.getAttribute("data-stage");
      node.classList.remove("state-ok", "state-warn", "state-alert", "state-running", "state-muted");

      const st = stageMap[stage] || {};
      let cls = stageToNodeClass(st.status);
      let note = st.note || "";

      if (name === "platform") {
        cls = isRunning ? "state-running" : doneCount > 0 ? "state-ok" : "";
        note = isRunning ? "平台执行中" : "已就绪";
      } else if (name === "accept") {
        if (decisionKind === "accept") {
          cls = "state-ok";
          note = "已采纳更新";
        } else if (decisionKind === "keep") {
          cls = "state-muted";
          note = "维持基线";
        } else if (decisionKind) {
          cls = "state-muted";
          note = "未触发";
        }
      } else if (name === "regression") {
        if (decisionKind === "regression") {
          cls = "state-alert";
          note = "已回退基线";
        } else if (decisionKind) {
          cls = "state-muted";
          note = "未退化";
        }
      } else if (name === "insufficient") {
        if (decisionKind === "insufficient") {
          cls = "state-warn";
          note = "待补充实验";
        } else if (decisionKind) {
          cls = "state-muted";
          note = "样本充足";
        }
      } else if (name === "continue") {
        cls = isRunning ? "state-running" : doneCount >= 5 ? "state-ok" : cls;
        note = isRunning ? "继续下一轮" : doneCount >= 5 ? "本轮结束" : "条件判定";
      }

      if (cls) node.classList.add(cls);
      const noteEl = qs(".loop-node-note", node);
      if (noteEl && note) noteEl.textContent = truncNote(note, 14);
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
      "continue-controller": isRunning ? "active" : "",
      "continue-report": !isRunning && rptClass === "state-ok" ? "done" : "",
      "controller-compare": ctrlClass === "state-running" ? "active" : ctrlClass === "state-ok" ? "done" : "",
      "controller-scheduler": ctrlClass === "state-running" ? "active" : ctrlClass === "state-ok" ? "done" : "",
      "scheduler-vllm": collectClass === "state-running" ? "active" : collectClass === "state-ok" ? "done" : "",
      "vllm-collect": collectClass === "state-running" ? "active" : collectClass === "state-ok" ? "done" : "",
      "compare-evalapi": evalClass === "state-running" ? "active" : evalClass === "state-ok" ? "done" : "",
      "evalapi-evaluate": evalClass === "state-running" ? "active" : evalClass === "state-ok" ? "done" : "",
      "evaluate-accept": decisionKind === "accept" ? "done" : "",
      "evaluate-regression": decisionKind === "regression" ? "alert" : "",
      "evaluate-insufficient": decisionKind === "insufficient" ? "active" : "",
      "accept-continue": decisionKind === "accept" ? "done" : "",
      "regression-continue": decisionKind === "regression" ? "alert" : "",
      "insufficient-report": decisionKind === "insufficient" ? "done" : "",
    };

    qsa(".loop-edge", svg).forEach((edge) => {
      edge.classList.remove("active", "done", "alert");
      const name = edge.getAttribute("data-edge");
      if (edgeState[name]) edge.classList.add(edgeState[name]);
    });
  }

  // ---------- High-DPI Light-Theme Canvas Charts ----------

  function prepareCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(320, canvas.clientWidth || Number(canvas.getAttribute("width")) || 640);
    const h = Math.max(150, canvas.clientHeight || Number(canvas.getAttribute("height")) || 220);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function drawLineSeriesChart(canvas, seriesList, emptyText = "等待采样数据…") {
    if (!canvas) return;
    const { ctx, w, h } = prepareCanvas(canvas);
    const pad = { top: 28, right: 16, bottom: 26, left: 44 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    const validValues = [];
    for (const s of seriesList) {
      for (const v of s.values) {
        if (typeof v === "number" && Number.isFinite(v)) validValues.push(v);
      }
    }

    if (!validValues.length) {
      ctx.fillStyle = "#64748b";
      ctx.font = "13px -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(emptyText, w / 2, h / 2);
      return;
    }

    const minV = 0;
    const maxV = Math.max(10, ...validValues) * 1.15;

    ctx.strokeStyle = "rgba(15, 23, 42, 0.08)";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#64748b";
    ctx.font = "11px -apple-system, sans-serif";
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
      ctx.fillStyle = "#334155";
      ctx.textAlign = "left";
      ctx.font = "600 11.5px -apple-system, sans-serif";
      ctx.fillText(s.label, legendX + 13, 17);
      legendX += ctx.measureText(s.label).width + 28;

      const pts = s.values;
      if (pts.length < 1) return;
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2.2;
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
    const preempt = kv.counter_deltas?.num_preemptions_delta ?? kv.num_preemptions ?? s.num_preemptions ?? 0;

    return { cpuPct, load1m, rssMb, memUsedMb, memUsedPct, swapUsedMb, kvPct, gpuMemPct, gpuUtilPct, preempt };
  }

  function drawCharts(samples) {
    const resCanvas = qs("#resource-chart");
    const kvCanvas = qs("#kv-chart");
    const list = Array.isArray(samples) ? samples.slice(-80) : [];

    const extracted = list.map(extractSampleMetrics);
    const cpu = extracted.map((m) => m.cpuPct);
    const memPctOrScaled = extracted.map((m) => m.memUsedPct ?? (typeof m.memUsedMb === "number" ? m.memUsedMb / 102.4 : null));
    const kvSeries = extracted.map((m) => m.kvPct ?? m.gpuMemPct);
    const preemptOrGpu = extracted.map((m) => (m.kvPct != null ? m.preempt : m.gpuUtilPct));

    drawLineSeriesChart(
      resCanvas,
      [
        { label: "CPU %", color: "#007aff", values: cpu },
        { label: "内存占用 %", color: "#10b981", values: memPctOrScaled },
      ],
      "暂无主机实时采样，点击“启动优化”立即采集"
    );

    drawLineSeriesChart(
      kvCanvas,
      [
        { label: "KV / 显存使用率 %", color: "#6366f1", values: kvSeries },
        { label: "抢占 / GPU 核心 %", color: "#f59e0b", values: preemptOrGpu },
      ],
      "暂无 KV / GPU 实时样本"
    );
  }

  function drawEvents(events) {
    const canvas = qs("#events-chart");
    if (!canvas) return;
    const { ctx, w, h } = prepareCanvas(canvas);
    const list = Array.isArray(events) ? events.slice(0, 80) : [];
    if (!list.length) {
      ctx.fillStyle = "#64748b";
      ctx.font = "12px -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("暂无时间线事件", w / 2, h / 2);
      return;
    }

    const lanes = { vllm: 38, host: 76, ebpf: 114 };
    ctx.font = "600 11px -apple-system, sans-serif";
    Object.entries(lanes).forEach(([k, y]) => {
      ctx.fillStyle = "#475569";
      ctx.textAlign = "left";
      ctx.fillText(k.toUpperCase(), 12, y + 4);
      ctx.strokeStyle = "rgba(15, 23, 42, 0.08)";
      ctx.beginPath();
      ctx.moveTo(64, y);
      ctx.lineTo(w - 16, y);
      ctx.stroke();
    });

    list.forEach((ev, idx) => {
      const layer = String(ev.layer || ev.source || "host").toLowerCase();
      const y = lanes[layer] || lanes.host;
      const x = 70 + (idx / Math.max(1, list.length - 1)) * (w - 94);
      ctx.fillStyle = layer === "ebpf" ? "#ef4444" : layer === "vllm" ? "#007aff" : "#10b981";
      ctx.beginPath();
      ctx.arc(x, y, 4, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  function drawReportChart(reportView) {
    const canvas = qs("#report-chart");
    if (!canvas) return;
    const { ctx, w, h } = prepareCanvas(canvas);
    const basic = reportView?.basic || {};
    const bars = [
      { label: "TTFT P95 (ms)", val: Number(basic.ttft_p95_ms || 0), color: "#007aff" },
      { label: "E2E P95 (ms)", val: Number(basic.e2e_p95_ms || 0), color: "#6366f1" },
      { label: "吞吐量 (tok/s)", val: Number(basic.throughput_tok_s || 0), color: "#16a34a" },
    ];
    if (!bars.some((b) => b.val > 0)) {
      ctx.fillStyle = "#64748b";
      ctx.font = "13px -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("等待加载单次指标对比", w / 2, h / 2);
      return;
    }

    const pad = { top: 26, right: 20, bottom: 34, left: 20 };
    const bw = Math.min(96, (w - pad.left - pad.right) / 5);
    const gap = (w - pad.left - pad.right - bw * bars.length) / (bars.length + 1);
    const maxV = Math.max(1, ...bars.map((b) => b.val));

    bars.forEach((b, idx) => {
      const x = pad.left + gap + idx * (bw + gap);
      const bh = Math.max(8, ((h - pad.top - pad.bottom) * b.val) / maxV);
      const y = h - pad.bottom - bh;
      ctx.fillStyle = b.color;
      ctx.beginPath();
      ctx.roundRect(x, y, bw, bh, [10, 10, 4, 4]);
      ctx.fill();

      ctx.fillStyle = "#0f172a";
      ctx.font = "700 12px -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(b.val.toFixed(1), x + bw / 2, y - 7);

      ctx.fillStyle = "#475569";
      ctx.font = "600 11.5px -apple-system, sans-serif";
      ctx.fillText(b.label, x + bw / 2, h - 12);
    });
  }

  // ---------- Interactive Hover-Snap Trend Curve ----------

  function drawTrendChart(trendData) {
    const canvas = qs("#trend-chart");
    if (!canvas) return;
    const { ctx, w, h } = prepareCanvas(canvas);
    const items = Array.isArray(trendData?.items) ? trendData.items : [];
    state.trendPoints = [];

    if (!items.length) {
      ctx.fillStyle = "#64748b";
      ctx.font = "13px -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("暂无足够历史运行记录以绘制收益曲线", w / 2, h / 2);
      return;
    }

    const pad = { top: 28, right: 54, bottom: 38, left: 56 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    const scores = items.map((it) => Number(it.composite_score || 0));
    const minS = Math.min(...scores) - 8;
    const maxS = Math.max(...scores, minS + 20) + 8;

    ctx.strokeStyle = "rgba(15, 23, 42, 0.08)";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#64748b";
    ctx.font = "11px -apple-system, sans-serif";
    ctx.textAlign = "right";
    for (let i = 0; i <= 4; i++) {
      const y = pad.top + (ph * i) / 4;
      const val = maxS - ((maxS - minS) * i) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + pw, y);
      ctx.stroke();
      ctx.fillText(val.toFixed(0), pad.left - 8, y + 4);
    }

    const baseScore = Number(items[0].composite_score || 0);
    const baseY = pad.top + ph - ((baseScore - minS) / (maxS - minS)) * ph;
    ctx.save();
    ctx.setLineDash([5, 5]);
    ctx.strokeStyle = "rgba(100, 116, 139, 0.45)";
    ctx.beginPath();
    ctx.moveTo(pad.left, baseY);
    ctx.lineTo(pad.left + pw, baseY);
    ctx.stroke();
    ctx.restore();

    const coords = items.map((item, idx) => {
      const x = pad.left + (items.length === 1 ? pw / 2 : (idx / (items.length - 1)) * pw);
      const y = pad.top + ph - ((Number(item.composite_score || 0) - minS) / (maxS - minS)) * ph;
      return { x, y, item, idx };
    });
    state.trendPoints = coords;

    const grad = ctx.createLinearGradient(0, pad.top, 0, pad.top + ph);
    grad.addColorStop(0, "rgba(0, 122, 255, 0.22)");
    grad.addColorStop(1, "rgba(0, 122, 255, 0.01)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    coords.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
    ctx.lineTo(coords[coords.length - 1].x, pad.top + ph);
    ctx.lineTo(coords[0].x, pad.top + ph);
    ctx.closePath();
    ctx.fill();

    ctx.strokeStyle = "#007aff";
    ctx.lineWidth = 2.6;
    ctx.lineJoin = "round";
    ctx.beginPath();
    coords.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
    ctx.stroke();

    if (state.trendHoverIndex >= 0 && coords[state.trendHoverIndex]) {
      const hp = coords[state.trendHoverIndex];
      ctx.save();
      ctx.strokeStyle = "rgba(0, 122, 255, 0.35)";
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

      let dotColor = "#007aff";
      if ((p.item.delta_vs_prev_pct ?? 0) < -0.5 || classifyDecision(p.item.decision_code) === "regression") dotColor = "#dc2626";
      else if ((p.item.delta_vs_prev_pct ?? 0) > 0.5 || classifyDecision(p.item.decision_code) === "accept") dotColor = "#16a34a";

      if (isHovered || isSelected) {
        ctx.fillStyle = "rgba(0, 122, 255, 0.18)";
        ctx.beginPath();
        ctx.arc(p.x, p.y, 11, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(p.x, p.y, isHovered || isSelected ? 6.5 : 5, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = dotColor;
      ctx.lineWidth = isBest ? 3 : 2.2;
      ctx.beginPath();
      ctx.arc(p.x, p.y, isHovered || isSelected ? 6.5 : 5, 0, Math.PI * 2);
      ctx.stroke();

      const showXLabel = p.idx === 0 || p.idx === coords.length - 1 || p.idx % labelStep === 0;
      if (showXLabel) {
        ctx.fillStyle = "#475569";
        ctx.font = "11px -apple-system, sans-serif";
        ctx.textAlign = "center";
        const lbl = items.length > 12 ? `#${p.idx + 1}` : (p.item.short_label || `#${p.idx + 1}`);
        ctx.fillText(lbl, p.x, h - 14);
      }
    });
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
      state.trendPoints.forEach((p) => {
        const dx = Math.abs(p.x - x);
        const dy = Math.abs(p.y - y) * 0.35;
        const d = dx + dy;
        if (dx <= 52 && d < bestDist) {
          bestDist = d;
          bestIdx = p.idx;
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
        el("div", { class: "tt-title", text: `${item.run_id} (${item.strategy_name || item.policy || "-"})` }),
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
      state.trendHoverIndex = -1;
      tooltip.classList.remove("visible");
      drawTrendChart(state.trendData);
    });

    canvas.addEventListener("click", (ev) => {
      const { bestIdx } = snapPoint(ev.clientX, ev.clientY);
      const target = bestIdx >= 0 ? state.trendPoints[bestIdx] : null;
      if (!target) return;
      state.trendSelectedRunId = target.item.run_id;
      drawTrendChart(state.trendData);
      const prevRunId = target.idx > 0 ? state.trendPoints[target.idx - 1].item.run_id : "";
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
    if (!strip) return;
    const items = Array.isArray(trend?.items) ? trend.items : [];
    if (!items.length) {
      strip.replaceChildren(
        el("div", { class: "delta-card" }, [
          el("span", { class: "delta-title", text: "暂无对比基准" }),
          el("span", { class: "delta-val", text: "--" }),
          el("span", { class: "delta-note", text: "点击上方“启动优化”开始第一轮评估" }),
        ])
      );
      return;
    }

    const latest = items[items.length - 1];
    const prev = items.length >= 2 ? items[items.length - 2] : null;
    setText("#home-delta-sub", prev ? `最新 ${latest.run_id} 对比上一次 ${prev.run_id}` : `基线运行 ${latest.run_id}`);

    const scoreDelta = latest.delta_vs_prev_pct;
    const e2eDeltaPct = prev && prev.e2e_p95_ms ? ((latest.e2e_p95_ms - prev.e2e_p95_ms) / prev.e2e_p95_ms) * 100 : null;
    const ttftDeltaPct = prev && prev.ttft_p95_ms ? ((latest.ttft_p95_ms - prev.ttft_p95_ms) / prev.ttft_p95_ms) * 100 : null;
    const tpsDeltaPct = prev && prev.throughput_tok_s ? ((latest.throughput_tok_s - prev.throughput_tok_s) / prev.throughput_tok_s) * 100 : null;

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
          el("span", { class: `delta-val${c.good ? " up" : c.bad ? " down" : ""}`, text: c.val }),
          el("span", { class: "delta-note", text: c.note }),
        ])
      )
    );
  }

  async function refreshMonitorTick() {
    try {
      const [runsPayload, compsPayload] = await Promise.all([
        apiJson("/api/v1/runs"),
        apiJson("/api/v1/comparisons"),
      ]);
      state.runs = runsPayload.runs || [];
      state.comparisons = compsPayload.comparisons || [];
      populateRunSelect(qs("#run-context"), state.runs, false);

      const runningRun = state.runs.find((r) => r.status === "running");
      const runningComp = state.comparisons.find((c) => c.status === "running");
      if (runningRun) state.activeJob = { kind: "run", id: runningRun.run_id };
      else if (runningComp) state.activeJob = { kind: "comparison", id: runningComp.comparison_id };
      else state.activeJob = null;

      const isRunning = Boolean(state.activeJob);
      if (state.wasRunning && !isRunning && state.runs[0]) {
        showToast("#home-action-toast", [
          el("span", { text: `优化任务已完成：${state.runs[0].run_id} ` }),
          el("a", {
            href: `/report?run_id=${encodeURIComponent(state.runs[0].run_id)}`,
            style: "font-weight:700;margin-left:8px;",
            text: "查看最新报告与收益变化 →",
          }),
        ], 8000);
      }
      state.wasRunning = isRunning;

      const launchBtn = qs("#home-launch-btn");
      const stopBtn = qs("#home-stop-btn");
      if (stopBtn) stopBtn.disabled = !isRunning;
      if (launchBtn) {
        launchBtn.disabled = isRunning;
        launchBtn.classList.toggle("is-running", isRunning);
        if (isRunning && runningComp) {
          const done = runningComp.completed_runs ?? runningComp.completed_cells ?? 0;
          const total = runningComp.planned_runs ?? runningComp.total_runs ?? "";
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
      setText(
        "#home-run-phase",
        isRunning
          ? `正在运行 ${state.activeJob.id} (${runningRun?.phase || runningComp?.phase || "执行中"})`
          : state.runs.length
          ? `最近一次运行：${state.runs[0].run_id} (${state.runs[0].status})`
          : "系统待命中"
      );
      setText("#sidebar-live-text", isRunning ? `正在优化：${state.activeJob.id}` : "实时采样连接正常");

      const ctxRunId = qs("#run-context")?.value || runningRun?.run_id || "";
      const histUrl = ctxRunId ? `/api/v1/runs/${encodeURIComponent(ctxRunId)}/history` : "/api/v1/history";
      const hist = await apiJson(histUrl);
      const samples = hist.samples || [];

      const liveChartsDetails = qs("#live-charts-panel");
      if (liveChartsDetails && isRunning && !liveChartsDetails.open) {
        liveChartsDetails.open = true;
      }
      setText("#sample-meta-badge", isRunning ? `实时采集中 · ${samples.length} 点` : samples.length ? `已缓存 ${samples.length} 点` : "待命 · 自动展开");
      drawCharts(samples);

      const latestSample = samples[samples.length - 1];
      const m = extractSampleMetrics(latestSample);
      const intervalMs = latestSample?.window_ms || hist.interval_ms || 2000;
      if (latestSample) {
        setText("#kpi-cpu", fmtNum(m.cpuPct, 1, "%"));
        setText("#kpi-cpu-sub", m.load1m != null ? `Load1m ${m.load1m} · ${samples.length} 点 (${intervalMs}ms)` : `采样 ${samples.length} 点`);
        if (m.rssMb != null) {
          setText("#kpi-mem", fmtNum(m.rssMb, 0, "MB"));
          setText("#kpi-mem-sub", `目标进程 RSS · 主机 ${fmtNum(m.memUsedPct, 1, "%")}`);
        } else {
          setText("#kpi-mem", m.memUsedPct != null ? fmtNum(m.memUsedPct, 1, "%") : fmtNum(m.memUsedMb, 0, "MB"));
          setText("#kpi-mem-sub", m.memUsedMb != null ? `主机已用 ${fmtNum(m.memUsedMb, 0, "MB")} · Swap ${fmtNum(m.swapUsedMb ?? 0, 0, "MB")}` : "Swap 与页缓存监测");
        }
        if (m.kvPct != null) {
          setText("#kpi-kv", fmtNum(m.kvPct, 1, "%"));
          setText("#kpi-kv-sub", `抢占增量: ${m.preempt}`);
        } else if (m.gpuMemPct != null) {
          setText("#kpi-kv", fmtNum(m.gpuMemPct, 1, "%"));
          setText("#kpi-kv-sub", `GPU 显存使用率 · 核心 ${fmtNum(m.gpuUtilPct ?? 0, 0, "%")}`);
        }
      }

      const srcBox = qs("#sources");
      if (srcBox) {
        const srcStatus = latestSample?.source_status || hist.source_status || {};
        const badges = Object.entries(srcStatus).map(([k, v]) => {
          const st = typeof v === "string" ? v : v?.status || "unknown";
          return el("span", { class: `pill ${st === "ok" || st === "active" ? "pill-ok" : ""}`.trim(), text: `${k}: ${st}` });
        });
        if (!badges.length) badges.push(el("span", { class: "pill", text: `样本 ${samples.length}` }));
        srcBox.replaceChildren(...badges);
      }

      const targetRunId = ctxRunId || state.runs[0]?.run_id;
      const [trendRes, rvRes] = await Promise.allSettled([
        apiJson("/api/v1/reports/trend?limit=10"),
        targetRunId ? apiJson(`/api/v1/runs/${encodeURIComponent(targetRunId)}/report-view`) : Promise.resolve(null),
      ]);

      if (trendRes.status === "fulfilled") {
        const trend = trendRes.value;
        renderHomeDeltaStrip(trend);
        const histCount = (trend.items || []).length;
        setText("#home-history-count", `${histCount} 条记录`);
        renderCollapsedHistoryRows(qs("#monitor-history-rows"), qs("#home-detail-drawer"), trend.items || []);
      }

      if (rvRes.status === "fulfilled" && rvRes.value) {
        const rv = rvRes.value;
        const dec = rv.basic?.final_decision || {};
        setText("#kpi-decision", dec.label || dec.decision || rv.basic?.status || "已完成");
        setText("#kpi-decision-sub", dec.summary || "--");
        if (m.kvPct == null && m.gpuMemPct == null && rv.basic?.e2e_p95_ms != null) {
          setText("#kpi-kv", fmtNum(rv.basic.e2e_p95_ms, 1, "ms"));
          setText("#kpi-kv-sub", `待命 · 最近 E2E P95 (TTFT ${fmtNum(rv.basic.ttft_p95_ms, 1, "ms")})`);
        }
        renderLoopStages(rv.loop_stages || {}, {
          decisionCode: dec.decision,
          isRunning,
          isCompleted: String(rv.basic?.status).toLowerCase() === "completed",
          activePhase: runningRun?.phase || runningComp?.phase || "",
        });
      } else {
        renderLoopStages({}, { isRunning, activePhase: runningComp?.phase || "" });
      }
      return isRunning;
    } catch (err) {
      setText("#sidebar-live-text", `刷新异常：${err.message}`);
      return false;
    }
  }

  async function refreshHomeTimeline() {
    const details = qs("#timeline-panel");
    if (!details || !details.open) return;
    const targetId = qs("#run-context")?.value || state.runs[0]?.run_id;
    if (!targetId) return;
    try {
      const qsCursor = state.timelineCursor != null ? `&cursor=${encodeURIComponent(state.timelineCursor)}` : "";
      const data = await apiJson(`/api/v1/runs/${encodeURIComponent(targetId)}/timeline?limit=60${qsCursor}`);
      drawEvents(data.events || []);
      setText("#timeline-meta", `运行 ${targetId} · 共 ${data.total_events ?? 0} 条融合事件`);
      const tbody = qs("#timeline-rows");
      if (tbody) {
        tbody.replaceChildren(
          ...(data.events || []).slice(0, 30).map((ev) =>
            el("tr", {}, [
              el("td", { class: "mono", text: String(ev.ts || ev.timestamp_ns || "-") }),
              el("td", { text: ev.layer || ev.source || "-" }),
              el("td", { class: "mono", text: ev.event_type || ev.kind || "-" }),
              el("td", { text: JSON.stringify(ev.payload || ev.data || ev.summary || {}) }),
            ])
          )
        );
      }
      if (qs("#timeline-prev-btn")) {
        qs("#timeline-prev-btn").onclick = () => {
          state.timelineCursor = data.previous_cursor;
          refreshHomeTimeline();
        };
      }
      if (qs("#timeline-next-btn")) {
        qs("#timeline-next-btn").onclick = () => {
          state.timelineCursor = data.next_cursor;
          refreshHomeTimeline();
        };
      }
    } catch (err) {
      setText("#timeline-meta", `加载时间线失败：${err.message}`);
    }
  }

  async function initMonitorHome() {
    try {
      const preset = await apiJson("/api/v1/launch-preset");
      state.preset = preset;
      setText("#home-preset-badge", mapPresetLabel(preset.mode));
      setText("#home-preset-summary", summarizePreset(preset));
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
        if (preset.mode === "fixed_comparison" || preset.mode === "long_auto_loop") {
          const body = { ...(preset.comparison_config || {}) };
          if (!body.base_config) body.base_config = preset.run_config || {};
          if (preset.mode === "long_auto_loop") {
            body.repetitions = Math.max(Number(body.repetitions || 6), 6);
          }
          const comp = await apiJson("/api/v1/comparisons", { method: "POST", body: JSON.stringify(body) });
          showToast("#home-action-toast", `已按“${mapPresetLabel(preset.mode)}”启动对照实验：${comp.comparison_id}`);
        } else {
          const run = await apiJson("/api/v1/runs", {
            method: "POST",
            body: JSON.stringify(preset.run_config || {}),
          });
          showToast("#home-action-toast", `已启动实时自优化实验：${run.run_id}`);
        }
        await refreshMonitorTick();
      } catch (err) {
        showToast("#home-action-toast", `启动失败：${err.message}`);
        btn.disabled = false;
      }
    });

    qs("#home-stop-btn")?.addEventListener("click", async () => {
      if (!state.activeJob) return;
      try {
        const url =
          state.activeJob.kind === "comparison"
            ? `/api/v1/comparisons/${encodeURIComponent(state.activeJob.id)}/stop`
            : `/api/v1/runs/${encodeURIComponent(state.activeJob.id)}/stop`;
        await apiJson(url, { method: "POST" });
        showToast("#home-action-toast", `已发送停止请求：${state.activeJob.id}`);
        await refreshMonitorTick();
      } catch (err) {
        showToast("#home-action-toast", `停止失败：${err.message}`);
      }
    });

    qs("#run-context")?.addEventListener("change", () => {
      refreshMonitorTick();
      refreshHomeTimeline();
    });

    qs("#live-charts-panel")?.addEventListener("toggle", () => {
      if (qs("#live-charts-panel")?.open) refreshMonitorTick();
    });

    qs("#timeline-panel")?.addEventListener("toggle", refreshHomeTimeline);

    async function scheduleMonitorLoop() {
      if (document.hidden) return;
      const isRunning = await refreshMonitorTick();
      window.clearTimeout(state.monitorTimer);
      state.monitorTimer = window.setTimeout(scheduleMonitorLoop, isRunning ? 1500 : 10000);
    }

    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) {
        window.clearTimeout(state.monitorTimer);
        scheduleMonitorLoop();
      } else {
        window.clearTimeout(state.monitorTimer);
      }
    });

    await scheduleMonitorLoop();
  }

  // ---------- Trend & Report Page ----------

  async function loadTrendSection() {
    const limit = Number(qs("#trend-limit")?.value || 10);
    const trend = await apiJson(`/api/v1/reports/trend?limit=${limit}`);
    state.trendData = trend;
    setText("#trend-formula", trend.formula || "由 E2E P95、TTFT P95 与吞吐量量化合成综合得分");

    const badges = qs("#trend-badges");
    if (badges) {
      badges.replaceChildren(
        el("span", { class: "pill", text: `样本数 ${trend.count ?? 0}` }),
        el("span", {
          class: `pill ${(trend.latest_vs_previous_pct ?? 0) >= 0 ? "pill-ok" : "pill-alert"}`,
          text: `较上次 ${fmtSignedPct(trend.latest_vs_previous_pct)}`,
        }),
        el("span", {
          class: `pill ${(trend.latest_vs_baseline_pct ?? 0) >= 0 ? "pill-ok" : "pill-warn"}`,
          text: `较基线 ${fmtSignedPct(trend.latest_vs_baseline_pct)}`,
        }),
        trend.best_run_id ? el("span", { class: "pill pill-running", text: `历史最佳 ${trend.best_run_id}` }) : null
      );
    }

    drawTrendChart(trend);
    bindTrendInteractions();
    setText("#rpt-history-count", `${(trend.items || []).length} 条记录`);
    renderCollapsedHistoryRows(qs("#rpt-history-rows"), qs("#rpt-row-drawer"), trend.items || [], state.selectedRunId);
  }

  async function loadSelectedReportView(kind, id) {
    if (!id) return;
    const url =
      kind === "comparison"
        ? `/api/v1/comparisons/${encodeURIComponent(id)}/report-view`
        : `/api/v1/runs/${encodeURIComponent(id)}/report-view`;
    const rv = await apiJson(url);
    const basic = rv.basic || {};
    const decision = basic.final_decision || {};

    setText("#rpt-strategy", basic.strategy_name || basic.strategy_id || id);
    setText("#rpt-context-sub", `${rv.kind === "comparison" ? "对照批次" : "单次运行"} · ${basic.trace_profile || "-"} · 状态 ${basic.status || "-"}`);
    setText("#rpt-e2e", fmtNum(basic.e2e_p95_ms, 1, "ms"));
    setText("#rpt-ttft-sub", `TTFT P95: ${fmtNum(basic.ttft_p95_ms, 1, "ms")}`);
    setText("#rpt-tps", fmtNum(basic.throughput_tok_s, 1, "tok/s"));
    setText("#rpt-req-sub", `成功 ${basic.successful_requests ?? 0} / 计划 ${basic.planned_requests ?? 0}`);
    setText("#rpt-decision-badge", decision.label || decision.decision || "--");
    setText("#rpt-decision-summary", decision.summary || "--");

    if (rv.urls) {
      const dlMd = qs("#rpt-dl-md");
      const dlJson = qs("#rpt-dl-json");
      if (dlMd && rv.urls.report_md) dlMd.href = rv.urls.report_md;
      if (dlJson && rv.urls.decision_json) dlJson.href = rv.urls.decision_json;
    }

    const issues = Array.isArray(rv.issues) ? rv.issues : [];
    setText("#rpt-issue-count", `${issues.length} 项`);
    const issueBox = qs("#rpt-issues");
    if (issueBox) {
      issueBox.replaceChildren(
        ...(issues.length
          ? issues.map((iss) =>
              el("div", { class: `issue-item ${iss.severity || "info"}` }, [
                el("div", { style: "display:flex;justify-content:space-between;gap:8px;" }, [
                  el("strong", { style: "font-size:13px;", text: iss.title || "问题" }),
                  el("span", { class: "mono section-sub", text: fmtCompactVal(iss.value ?? iss.source ?? "") }),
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
      diffBox.replaceChildren(
        el("div", { class: "field-label", style: "margin-bottom:6px;", text: "参数变更与收益摘要" }),
        changed.length
          ? el("div", { style: "display:flex;flex-wrap:wrap;gap:6px;" }, changed.map((d) =>
              el("span", { class: "pill", text: `${d.label || d.field}: ${fmtCompactVal(d.baseline)} → ${fmtCompactVal(d.current)}` })
            ))
          : el("span", { class: "section-sub", text: "与对照基线参数配置完全一致。" })
      );
    }

    renderLoopStages(rv.loop_stages || {}, {
      decisionCode: decision.decision,
      isRunning: String(basic.status).toLowerCase() === "running",
      isCompleted: String(basic.status).toLowerCase() === "completed",
    });

    const decUrl =
      kind === "comparison"
        ? `/api/v1/comparisons/${encodeURIComponent(id)}/decision`
        : `/api/v1/runs/${encodeURIComponent(id)}/decision`;
    try {
      const decPayload = await apiJson(decUrl);
      renderDecisionCard(qs("#rpt-decision-card"), decPayload.decision_record || decPayload);
    } catch {
      renderDecisionCard(qs("#rpt-decision-card"), null);
    }

    if (rv.urls?.report_md) {
      try {
        const mdRes = await fetch(rv.urls.report_md);
        setText("#rpt-markdown-body", mdRes.ok ? await mdRes.text() : "暂无 report.md 内容");
      } catch {
        setText("#rpt-markdown-body", "读取 report.md 失败");
      }
    }
  }

  function switchReportKind(kind) {
    state.reportKind = kind;
    qsa("#report-kind-switcher .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.reportKind === kind));
    const runSelect = qs("#run-context");
    const compSelect = qs("#report-comparison");
    if (runSelect) runSelect.hidden = kind !== "run";
    if (compSelect) compSelect.hidden = kind !== "comparison";
  }

  async function initReportPage() {
    const params = new URLSearchParams(window.location.search);
    const qRun = params.get("run_id") || "";
    const qComp = params.get("comparison_id") || "";

    const [runsPayload, compsPayload] = await Promise.all([
      apiJson("/api/v1/runs"),
      apiJson("/api/v1/comparisons"),
    ]);
    state.runs = runsPayload.runs || [];
    state.comparisons = compsPayload.comparisons || [];

    const runSelect = qs("#run-context");
    const compSelect = qs("#report-comparison");
    populateRunSelect(runSelect, state.runs, false);

    if (compSelect) {
      state.comparisons.forEach((c) => {
        compSelect.appendChild(el("option", { value: c.comparison_id, title: c.comparison_id, text: fmtShortCompOption(c) }));
      });
    }

    bindLoopInteractions(() => state.selectedRunId || state.runs[0]?.run_id || "");

    qsa("#report-kind-switcher .seg-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const kind = btn.dataset.reportKind || "run";
        switchReportKind(kind);
        if (kind === "comparison" && compSelect) {
          const cid = compSelect.value || state.comparisons[0]?.comparison_id || "";
          if (cid) {
            compSelect.value = cid;
            state.selectedComparisonId = cid;
            await loadSelectedReportView("comparison", cid);
          }
        } else if (kind === "run" && runSelect) {
          const rid = runSelect.value || state.runs[0]?.run_id || "";
          if (rid) {
            runSelect.value = rid;
            state.selectedRunId = rid;
            state.trendSelectedRunId = rid;
            drawTrendChart(state.trendData);
            await loadSelectedReportView("run", rid);
          }
        }
      });
    });

    if (qComp && compSelect) {
      switchReportKind("comparison");
      compSelect.value = qComp;
      state.selectedComparisonId = qComp;
      await loadSelectedReportView("comparison", qComp);
    } else {
      switchReportKind("run");
      const initialRun = qRun || state.runs[0]?.run_id || "";
      if (initialRun && runSelect) {
        runSelect.value = initialRun;
        state.selectedRunId = initialRun;
        state.trendSelectedRunId = initialRun;
        await loadSelectedReportView("run", initialRun);
      }
    }

    await loadTrendSection();

    runSelect?.addEventListener("change", async () => {
      if (!runSelect.value) return;
      state.selectedRunId = runSelect.value;
      state.trendSelectedRunId = runSelect.value;
      drawTrendChart(state.trendData);
      await loadSelectedReportView("run", runSelect.value);
    });

    compSelect?.addEventListener("change", async () => {
      if (!compSelect.value) return;
      state.selectedComparisonId = compSelect.value;
      await loadSelectedReportView("comparison", compSelect.value);
    });

    qs("#trend-limit")?.addEventListener("change", loadTrendSection);
    window.addEventListener("resize", () => {
      if (state.trendData) drawTrendChart(state.trendData);
    });
  }

  // ---------- Runs Archive Page ----------

  async function selectRunArchive(runId) {
    state.selectedRunId = runId;
    qsa(".run-item", qs("#run-list")).forEach((b) => b.classList.toggle("active", b.dataset.runId === runId));
    const link = qs("#open-in-report-link");
    if (link) link.href = `/report?run_id=${encodeURIComponent(runId)}`;

    const [runData, decData] = await Promise.all([
      apiJson(`/api/v1/runs/${encodeURIComponent(runId)}`),
      apiJson(`/api/v1/runs/${encodeURIComponent(runId)}/decision`).catch(() => null),
    ]);

    const m = runData.manifest || {};
    const cfg = m.config || {};
    setText("#detail-title", `运行详情 · ${runId}`);
    setText("#detail-sub", `状态 ${m.status || "-"} · 策略 ${cfg.policy || "-"} · Trace ${cfg.trace_profile || "-"}`);

    const detailBox = qs("#detail");
    if (detailBox) {
      detailBox.replaceChildren(
        el("div", { style: "display:flex;flex-wrap:wrap;gap:8px;" }, [
          el("span", { class: "pill", text: `模型: ${cfg.model_path || "-"}` }),
          el("span", { class: "pill", text: `负载: ${cfg.workload_path || "-"}` }),
          el("span", { class: "pill", text: `请求 ${cfg.requests ?? "-"} / 并发 ${cfg.concurrency ?? "-"}` }),
          el("span", { class: "pill", text: `GPU KV ${cfg.gpu_kv_blocks ?? "-"} / CPU KV ${cfg.cpu_kv_blocks ?? "-"}` }),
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
              return el("a", {
                class: "btn btn-sm",
                href: `/api/v1/runs/${encodeURIComponent(runId)}/files/${encodeURIComponent(name)}`,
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
      return `${r.run_id} ${cfg.policy || ""} ${cfg.trace_profile || ""} ${cfg.workload_path || ""}`.toLowerCase().includes(query);
    });
    setText("#runs-count-pill", `${filtered.length} 条`);

    if (!filtered.length) {
      listBox.replaceChildren(el("div", { class: "glass-inset", text: "未找到匹配的运行记录。" }));
      return;
    }

    listBox.replaceChildren(
      ...filtered.map((r) => {
        const cfg = r.config || {};
        return el(
          "button",
          {
            type: "button",
            class: `run-item${r.run_id === state.selectedRunId ? " active" : ""}`,
            "data-run-id": r.run_id,
            onclick: () => selectRunArchive(r.run_id),
          },
          [
            el("div", { style: "display:flex;justify-content:space-between;gap:8px;align-items:center;" }, [
              el("strong", { class: "mono truncate", style: "font-size:12.5px;", text: r.run_id }),
              el("span", { class: `pill ${toneForDecision(r.status)}`.trim(), text: r.status || "-" }),
            ]),
            el("span", {
              class: "section-sub",
              text: `${cfg.policy || "-"} · ${cfg.trace_profile || "-"} · ${cfg.requests ?? "-"} req`,
            }),
          ]
        );
      })
    );
  }

  async function initRunsPage() {
    async function loadAll() {
      const [runsPayload, compsPayload] = await Promise.all([
        apiJson("/api/v1/runs"),
        apiJson("/api/v1/comparisons"),
      ]);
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
                    onclick: async () => {
                      const d = await apiJson(`/api/v1/comparisons/${encodeURIComponent(c.comparison_id)}`);
                      setText("#comparison-detail", JSON.stringify(d.summary || d, null, 2));
                    },
                  },
                  [
                    el("strong", { class: "mono", text: c.comparison_id }),
                    el("span", { class: "section-sub", text: `状态 ${c.status || "-"} · 轮次 ${c.repetitions ?? "-"}` }),
                  ]
                )
              )
            : [el("div", { class: "glass-inset", text: "暂无对照批次。" })])
        );
      }
    }

    qs("#run-search")?.addEventListener("input", renderRunsList);
    qs("#refresh-runs-btn")?.addEventListener("click", loadAll);
    qs("#reanalyze-button")?.addEventListener("click", async () => {
      if (!state.selectedRunId) return;
      await apiJson(`/api/v1/runs/${encodeURIComponent(state.selectedRunId)}/analyze`, { method: "POST", body: "{}" });
      await selectRunArchive(state.selectedRunId);
    });

    await loadAll();
  }

  // ---------- Experiments Workbench Page ----------

  function collectRunFormConfig() {
    const optNum = (sel) => {
      const raw = qs(sel)?.value?.trim();
      return raw ? Number(raw) : null;
    };
    let monitoringProfile = undefined;
    const rawProfile = qs("#monitoring-profile")?.value?.trim();
    if (rawProfile) {
      try {
        monitoringProfile = JSON.parse(rawProfile);
      } catch {
        throw new Error("监控规则 JSON 格式有误，请检查括号与引号。");
      }
    }

    return {
      model_path: qs("#model-path")?.value || "",
      workload_path: qs("#workload-path")?.value || "",
      policy: qs("#policy")?.value || "baseline",
      trace_profile: qs("#trace-profile")?.value || "sched_mem_io",
      gpu_kv_blocks: Number(qs("#gpu-kv-blocks")?.value || 512),
      cpu_kv_blocks: Number(qs("#cpu-kv-blocks")?.value || 256),
      requests: Number(qs("#requests")?.value || 24),
      concurrency: Number(qs("#concurrency")?.value || 4),
      max_tokens: Number(qs("#max-tokens")?.value || 128),
      warmup: Number(qs("#warmup")?.value || 2),
      sample_interval_ms: Number(qs("#sample-interval-ms")?.value || 200),
      seed: Number(qs("#seed")?.value || 42),
      slo_ttft_ms: optNum("#slo-ttft-ms"),
      slo_e2e_ms: optNum("#slo-e2e-ms"),
      slo_tpot_ms: optNum("#slo-tpot-ms"),
      monitoring_profile: monitoringProfile,
    };
  }

  function collectBatchConfig() {
    const splitCsv = (val) =>
      String(val || "")
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
    const cpuList = splitCsv(qs("#batch-cpu-blocks")?.value).map((n) => Number(n)).filter((n) => Number.isFinite(n));
    return {
      policies: splitCsv(qs("#batch-policies")?.value || "baseline,offload,adaptive"),
      trace_profiles: splitCsv(qs("#batch-traces")?.value || "sched_mem_io"),
      repetitions: Number(qs("#batch-repetitions")?.value || 3),
      cpu_kv_blocks: cpuList.length ? cpuList : undefined,
      order_seed: Number(qs("#seed")?.value || 42),
    };
  }

  function syncWorkbenchModeUi(mode) {
    const singleCard = qs("#single-config-card");
    const batchCard = qs("#batch-config-card");
    const batchHint = qs("#batch-mode-hint");
    const repInput = qs("#batch-repetitions");

    if (mode === "single") {
      singleCard?.classList.add("highlighted-section");
      singleCard?.classList.remove("dimmed-section");
      batchCard?.classList.remove("highlighted-section");
      batchCard?.classList.add("dimmed-section");
      setText(batchHint, "当前为主页“单次优化”模式；以下多轮对照配置仅在切换为对照模式后由主页一键触发");
    } else if (mode === "long_auto_loop") {
      singleCard?.classList.remove("highlighted-section", "dimmed-section");
      batchCard?.classList.add("highlighted-section");
      batchCard?.classList.remove("dimmed-section");
      if (repInput && Number(repInput.value || 0) < 6) repInput.value = "6";
      setText(batchHint, "当前为主页“长时间自动优化”模式：主页将自动下发不少于 6 轮的重复对照矩阵，以上基础参数作为公共基线");
    } else {
      singleCard?.classList.remove("highlighted-section", "dimmed-section");
      batchCard?.classList.add("highlighted-section");
      batchCard?.classList.remove("dimmed-section");
      setText(batchHint, "当前为主页“固定多次对照”模式：主页将按下方策略矩阵与固定轮次依次对照，以上基础参数作为公共基线");
    }
  }

  function applyPresetToForm(preset) {
    if (!preset) return;
    const mode = preset.mode || "single";
    qsa("#mode-switcher .seg-btn").forEach((btn) => btn.classList.toggle("active", btn.dataset.mode === mode));
    syncWorkbenchModeUi(mode);

    const rc = preset.run_config || {};
    const setVal = (sel, val) => {
      const node = qs(sel);
      if (!node || val === undefined || val === null || val === "") return;
      const strVal = String(val);
      if (node.tagName === "SELECT" && !Array.from(node.options).some((o) => o.value === strVal)) {
        node.appendChild(el("option", { value: strVal, text: strVal }));
      }
      node.value = strVal;
    };
    setVal("#model-path", rc.model_path);
    setVal("#workload-path", rc.workload_path);
    setVal("#policy", rc.policy);
    setVal("#trace-profile", rc.trace_profile);
    setVal("#gpu-kv-blocks", rc.gpu_kv_blocks);
    setVal("#cpu-kv-blocks", rc.cpu_kv_blocks);
    setVal("#requests", rc.requests);
    setVal("#concurrency", rc.concurrency);
    setVal("#max-tokens", rc.max_tokens);
    setVal("#warmup", rc.warmup);
    setVal("#sample-interval-ms", rc.sample_interval_ms);
    setVal("#seed", rc.seed);
    setVal("#slo-ttft-ms", rc.slo_ttft_ms);
    setVal("#slo-e2e-ms", rc.slo_e2e_ms);
    setVal("#slo-tpot-ms", rc.slo_tpot_ms);

    const cc = preset.comparison_config || {};
    if (Array.isArray(cc.policies)) setVal("#batch-policies", cc.policies.join(","));
    if (Array.isArray(cc.trace_profiles)) setVal("#batch-traces", cc.trace_profiles.join(","));
    if (cc.repetitions != null) setVal("#batch-repetitions", cc.repetitions);
    if (Array.isArray(cc.cpu_kv_blocks)) setVal("#batch-cpu-blocks", cc.cpu_kv_blocks.join(","));
  }

  async function saveWorkbenchPreset(redirectHome = false) {
    const mode = qs("#mode-switcher .seg-btn.active")?.dataset?.mode || "single";
    const body = {
      mode,
      run_config: collectRunFormConfig(),
      comparison_config: {
        base_config: collectRunFormConfig(),
        ...collectBatchConfig(),
      },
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
    let activeRunId = null;

    const [env, strategies, integ, monStrat, preset] = await Promise.all([
      apiJson("/api/v1/environment"),
      apiJson("/api/v1/strategies"),
      apiJson("/api/v1/integrations"),
      apiJson("/api/v1/monitoring/strategies"),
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
      if (!cpuInput) return;
      const enabled = pol !== "gpu_only";
      cpuInput.disabled = !enabled;
      cpuInput.min = enabled ? "1" : "0";
      if (resetVal) cpuInput.value = enabled ? "72" : "0";
    };

    fillSelect("#model-path-options", env.models || [], "path", "name");
    const modelInput = qs("#model-path");
    if (modelInput && (env.models || []).length && !modelInput.value) {
      const firstModel = env.models[0];
      modelInput.value = typeof firstModel === "string" ? firstModel : firstModel.path || "";
    }
    fillSelect("#workload-path", env.workloads || [], "path", "name");
    fillSelect("#policy", strategies.strategies || ["baseline", "offload", "adaptive"], "id", "name");
    qs("#policy")?.addEventListener("change", () => syncCpuBlocksState(true));

    setText("#environment-meta", `模型 ${(env.models || []).length} 个 · 负载 ${(env.workloads || []).length} 个`);
    const ebpf = integ.ebpf || {};
    const ebpfBadge = qs("#ebpf-meta");
    if (ebpfBadge) {
      ebpfBadge.textContent = ebpf.can_attempt ? "eBPF: 就绪" : "eBPF: 受限 (悬停查看)";
      ebpfBadge.title = ebpf.message || "";
    }
    setText("#status-line", "工作台就绪，调优后保存为主页预设即可日常一键运行。");

    const monInput = qs("#monitoring-profile");
    if (monInput && monStrat.default_profile) {
      monInput.value = JSON.stringify(monStrat.default_profile, null, 2);
    }

    state.preset = preset;
    applyPresetToForm(preset);
    syncCpuBlocksState(false);

    qsa("#mode-switcher .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        qsa("#mode-switcher .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        syncWorkbenchModeUi(btn.dataset.mode || "single");
      });
    });

    qs("#save-preset-btn")?.addEventListener("click", async () => {
      try {
        await saveWorkbenchPreset(false);
      } catch (err) {
        showToast("#exp-toast", `保存预设失败：${err.message}`);
      }
    });

    qs("#save-and-home-btn")?.addEventListener("click", async () => {
      try {
        await saveWorkbenchPreset(true);
      } catch (err) {
        showToast("#exp-toast", `保存预设失败：${err.message}`);
      }
    });

    qs("#run-form")?.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      try {
        const runCfg = collectRunFormConfig();
        const run = await apiJson("/api/v1/runs", { method: "POST", body: JSON.stringify(runCfg) });
        activeRunId = run.run_id;
        qs("#stop-button").disabled = false;
        setText("#status-line", `正在运行 ${activeRunId}…`);
        showToast("#exp-toast", `单次实验已启动：${activeRunId}`);
      } catch (err) {
        showToast("#exp-toast", `启动实验失败：${err.message}`);
      }
    });

    qs("#stop-button")?.addEventListener("click", async () => {
      if (!activeRunId) return;
      await apiJson(`/api/v1/runs/${encodeURIComponent(activeRunId)}/stop`, { method: "POST" });
      showToast("#exp-toast", `已请求停止 ${activeRunId}`);
    });

    qs("#batch-launch-btn")?.addEventListener("click", async () => {
      try {
        const base_config = collectRunFormConfig();
        const batch = collectBatchConfig();
        const comp = await apiJson("/api/v1/comparisons", {
          method: "POST",
          body: JSON.stringify({ base_config, ...batch }),
        });
        setText("#batch-result", `已创建对照批次 ${comp.comparison_id}（状态：${comp.status || "running"}）`);
        showToast("#exp-toast", `批次对照已启动：${comp.comparison_id}`);
      } catch (err) {
        showToast("#exp-toast", `启动对照失败：${err.message}`);
      }
    });

    qs("#evaluate-advice-btn")?.addEventListener("click", async () => {
      const box = qs("#advice-preview");
      try {
        const cfg = collectRunFormConfig();
        const evalRes = await apiJson("/api/v1/strategies/evaluate", {
          method: "POST",
          body: JSON.stringify({ config: cfg }),
        });
        const rec = evalRes.decision_record || evalRes;
        renderDecisionCard(box, rec);
      } catch (err) {
        if (box) box.textContent = `策略评估失败：${err.message}`;
      }
    });
  }

  // ---------- Bootstrap ----------

  document.addEventListener("DOMContentLoaded", () => {
    if (PAGE === "monitor") initMonitorHome();
    else if (PAGE === "report") initReportPage();
    else if (PAGE === "runs") initRunsPage();
    else if (PAGE === "experiments") initExperimentsPage();
  });
})();
