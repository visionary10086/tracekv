"""Render saved run, comparison and optimization evidence without starting an experiment."""
import argparse
from html import escape
import json
import math
from pathlib import Path
import re
import tempfile
from urllib.parse import quote

from policy.monitoring import report_lines
from policy.acceptance import GUARD_REASONS
from app.decisions import (
    _build_optimization_timing_summary,
    _classify_baseline_retention,
    _derive_comparison_summary,
    _load_manual_decisions,
    _output_completeness_rate,
    _output_consistency_rate,
    render_decision_markdown,
)
from tools.results import history_path, results_root
from tools.validation_workloads import workload_category


def _is_finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _fmt_ms(value, digits=1):
    return f"{value:.{digits}f} ms" if _is_finite_number(value) else "—"


def cross_layer_lines(cross):
    if not cross or not isinstance(cross, dict):
        return []
    missing = cross.get("missing") or []
    lines = ["", "## 跨层诊断", "", "- 状态 " + str(cross.get("status", "未知")),
             "- 缺失证据 " + (", ".join(str(item) for item in missing) or "无"),
             "- 同一时间窗内的观测需要受控对照验证。"]
    if "aligned_windows" in cross:
        lines.append(f"- 同时观测到目标线程事件、KV 指标和请求等待首 token 的时间窗数 {cross.get('aligned_windows')}。")
    for finding in cross.get("findings") or []:
        if not isinstance(finding, dict):
            continue
        evidence = finding.get("evidence") or {}
        kernel_rows = [row for row in (evidence.get("kernel") or []) if isinstance(row, dict)]
        kernel = max(
            kernel_rows,
            key=lambda row: row.get("value_ms") if _is_finite_number(row.get("value_ms")) else float("-inf"),
        ) if kernel_rows else {}
        metrics = ", ".join(
            sorted({str(row.get("metric")) for row in (evidence.get("cache") or []) if isinstance(row, dict) and row.get("metric") is not None})
        ) or "无"
        requests = ", ".join(
            f"{row.get('request_id', '未知')} ({_fmt_ms(row.get('ttft_ms'), 1)})"
            for row in (evidence.get("requests") or [])
            if isinstance(row, dict)
        )
        lines.append(f"- {finding.get('window_start_utc', '未知')} 至 {finding.get('window_end_utc', '未知')} "
                     f"线程 {kernel.get('tid', '未知')} 的 {kernel.get('metric', '未知')} 峰值 {_fmt_ms(kernel.get('value_ms'), 2)}，"
                     f"同窗 KV 指标 {metrics}，重叠请求及首 token 延迟 {requests or '无'}。")
    return lines


def run_bars(summary):
    return [(name, summary.get(key)) for name, key in (
        ("首 token P50", "client_ttft_ms_p50"), ("首 token P95", "client_ttft_ms_p95"),
        ("端到端 P50", "client_e2e_ms_p50"), ("端到端 P95", "client_e2e_ms_p95"))]


def publish(folder, lines, bars, chart_title="请求延迟（ms）", links=()):
    lines = [str(line) for line in (lines or ())]
    save(folder / "report.md", ("\n".join(lines) + "\n") if lines else "")
    title = escape(lines[0].lstrip("# ")) if lines else "TraceKV 报告"
    content = []
    table = False
    for line in lines:
        if line.startswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if all(set(cell) <= {" ", "-", ":"} for cell in cells):
                continue
            tag = "td" if table else "th"
            if not table:
                content.append("<table>")
                table = True
            content.append("<tr>" + "".join(f"<{tag}>{escape(cell)}</{tag}>" for cell in cells) + "</tr>")
            continue
        if table:
            content.append("</table>")
            table = False
        if line.startswith("## "):
            content.append("<h2>" + escape(line[3:]) + "</h2>")
        elif line.startswith("# "):
            content.append("<h1>" + escape(line[2:]) + "</h1>")
        elif line.strip():
            content.append("<p>" + escape(line.removeprefix("- ")) + "</p>")
    if table:
        content.append("</table>")
    values = [
        (str(label), float(value))
        for label, value in (bars or ())
        if _is_finite_number(value) and value >= 0
    ]
    if values:
        maximum = max(1, max(v for _, v in values))
        content.insert(1, "<figure><figcaption>" + escape(chart_title) + "</figcaption>" + "".join(
            f"<div>{escape(label)} <meter min='0' max='{maximum:.2f}' value='{v:.2f}'></meter> {v:.2f}</div>"
            for label, v in values) + "</figure>")
    files = [(name, name) for name in ("manifest.json", "analysis.json", "summary.json", "history.json",
             "diagnosis_record.json", "requests.jsonl") if (folder / name).is_file()]
    content.append("<nav>" + " · ".join(f'<a href="{escape(url, quote=True)}">{escape(label)}</a>'
                   for label, url in [*files, *links]) + "</nav>")
    css = ("body{font:16px/1.5 system-ui,sans-serif;max-width:66rem;margin:auto;padding:2rem;color:#172e34}"
           "h1,h2,figcaption{color:#145955}p,td{overflow-wrap:anywhere}table{border-collapse:collapse}"
           "th,td{border:1px solid #b4cbc7;padding:.4rem}figure{margin:1rem 0;padding:1rem;background:#eff6f4}"
           "meter{width:35%;accent-color:#136a60}nav{margin-top:2rem}a{color:#005f8a}")
    save(folder / "report.html", f"<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' "
         f"content='width=device-width,initial-scale=1'><title>{title}</title><style>{css}</style><main>"
         + "\n".join(content) + "</main></html>")


def _fmt_delta(delta, label):
    if not isinstance(delta, dict):
        return None
    parts = []
    tg = delta.get("ttft_p95_gain_pct")
    if _is_finite_number(tg):
        parts.append(f"TTFT P95 改善 {tg:+.2f}%")
    th = delta.get("throughput_gain_pct")
    if _is_finite_number(th):
        parts.append(f"输出吞吐 {th:+.2f}%")
    rq = delta.get("req_s_gain_pct")
    if _is_finite_number(rq):
        parts.append(f"请求吞吐 {rq:+.2f}%")
    if not parts:
        return None
    return f"- 相对{label}：" + "，".join(parts)


def _fmt_sec(value, digits=2):
    return f"{value:.{digits}f} s" if _is_finite_number(value) else "—"


def _fmt_pct(value, digits=1):
    return f"{value * 100:.{digits}f}%" if _is_finite_number(value) else "—"


def _fmt_num(value, digits=1):
    return f"{value:.{digits}f}" if _is_finite_number(value) else "—"


def _fmt_opt(value):
    return "—" if value in (None, "") else str(value)


def _fmt_cell_text(value):
    if value in (None, ""):
        return "—"
    return str(value).replace("|", "\\|").replace("\r\n", " ").replace("\n", " ").strip() or "—"


def _format_monitoring_lines(lines):
    formatted = []
    for line in lines or ():
        text = str(line)
        text = re.sub(r"(?<=[A-Za-z0-9_])=None\b", "=—", text)
        text = re.sub(
            r"(?<=[A-Za-z0-9_])=(-?\d+\.\d{3,})\b",
            lambda m: f"={float(m.group(1)):.2f}",
            text,
        )
        formatted.append(text)
    return formatted


def _pair_strict_output(base, candidate):
    for run in (base, candidate):
        if not isinstance(run, dict):
            continue
        if (run.get("config") or {}).get("batch_invariant"):
            return True
        if ((run.get("output_completeness") or {}).get("checked") or 0) > 0:
            return True
    return False


def _format_pair_output_match(pair, base, candidate):
    base = base if isinstance(base, dict) else {}
    candidate = candidate if isinstance(candidate, dict) else {}
    same_digest = bool(
        base.get("output_digest")
        and candidate.get("output_digest")
        and base["output_digest"] == candidate["output_digest"]
    )
    sim = pair.get("output_similarity_rate")
    cons = pair.get("output_consistency_rate")
    acceptable = pair.get("output_acceptable")
    if isinstance(acceptable, bool):
        if acceptable:
            if not same_digest and _is_finite_number(sim):
                return f"是 (相似度 {sim * 100:.1f}%)"
            return "是"
        return "否"
    if same_digest:
        return "是"
    if not _pair_strict_output(base, candidate):
        if _is_finite_number(cons) and cons >= 0.95:
            if _is_finite_number(sim):
                return f"是 (相似度 {sim * 100:.1f}%)"
            return "是"
        if _is_finite_number(cons) and cons >= 0.80 and _is_finite_number(sim) and sim >= 0.92:
            return f"是 (相似度 {sim * 100:.1f}%)"
    if base.get("output_digest") and candidate.get("output_digest"):
        return "否"
    if _is_finite_number(cons) or _is_finite_number(sim):
        return "否"
    return "—"


def _optimization_conclusion_line(state):
    status = state.get("status") or "unknown"
    rounds = state.get("rounds") or []
    last_round = rounds[-1] if rounds else None
    last_outcome = (last_round or {}).get("outcome") or ""
    stop = state.get("stop_reason")
    comp_summary = _derive_comparison_summary(state)
    if status == "running":
        code, label = "running", "自适应闭环运行中"
    elif status != "completed" or (last_round and last_round.get("evaluated") is False):
        code, label = "run_incomplete", "任务未完成或对照中断"
    elif (last_round or {}).get("reason") == "output_mismatch" or stop == "output_mismatch":
        code, label = "output_mismatch", "输出不一致，拒绝候选策略"
    elif last_outcome == "accept":
        code, label = "adopt_candidate", "已采纳更优配置并更新最佳基线"
    elif last_outcome == "provisional_accept":
        code, label = "provisional_adopt", "探索暂优（待正式验证）"
    else:
        _, code, label = _classify_baseline_retention(state, last_round, comp_summary, stop, stop)
    return (
        f"- 决策结论：{label} (`{code}`)，有效对照 {comp_summary['valid_comparisons']} 轮"
        f"（已评估 {comp_summary['evaluated_rounds']} 轮，采纳 {comp_summary['accepted_rounds']} 轮，"
        f"回退 {comp_summary['rollback_rounds']} 轮，证据不足 {comp_summary['inconclusive_rounds']} 轮）"
    )


def _ack_name(ack, *keys):
    for key in keys:
        if ack.get(key) not in (None, ""):
            return ack[key]
    return "—"


def _ack_value(ack, key):
    value = ack.get(key)
    return "—" if value in (None, "") else value


def _applied_ack_line(applied):
    """Render flat ({algorithm, version, pid}) or nested ({gpu: {...}, cpu: {...}}) live-switch acks."""
    if not isinstance(applied, dict) or not applied:
        return None
    gpu = applied.get("gpu") if isinstance(applied.get("gpu"), dict) else None
    cpu = applied.get("cpu") if isinstance(applied.get("cpu"), dict) else None
    if gpu is None and cpu is None:
        return (f"- 本轮结束时使用 {_ack_name(applied, 'algorithm', 'gpu_policy', 'policy')}，"
                f"策略版本 {_ack_value(applied, 'version')}，引擎 PID {_ack_value(applied, 'pid')}。")
    if gpu is not None and cpu is not None:
        names = (f"{_ack_name(gpu, 'gpu_policy', 'algorithm', 'policy')} / "
                 f"{_ack_name(cpu, 'algorithm', 'cpu_policy', 'policy')}")
        versions = f"GPU v{_ack_value(gpu, 'version')} / CPU v{_ack_value(cpu, 'version')}"
        pid = gpu.get("pid") if gpu.get("pid") not in (None, "") else cpu.get("pid")
        return f"- 本轮结束时使用 {names}，策略版本 {versions}，引擎 PID {'—' if pid in (None, '') else pid}。"
    ack = gpu if gpu is not None else cpu
    keys = ("gpu_policy", "algorithm", "policy") if gpu is not None else ("algorithm", "cpu_policy", "policy")
    return (f"- 本轮结束时使用 {_ack_name(ack, *keys)}，"
            f"策略版本 {_ack_value(ack, 'version')}，引擎 PID {_ack_value(ack, 'pid')}。")


def optimization_report(folder, state):
    folder = Path(folder).resolve()
    state = state or {}
    best = state.get("best_config") or {}
    provisional = state.get("exploration_config") or state.get("provisional_config")
    is_exploration = bool(
        state.get("quick_explore") or state.get("exploration")
        or (state.get("options") or {}).get("quick_explore")
        or (state.get("options") or {}).get("exploration")
    )
    lines = ["# TraceKV 自适应优化报告", "", f"- 任务 {state.get('optimization_id', '未知')}",
             f"- 状态 {state.get('status', '未知')}，停止原因 {state.get('stop_reason', '运行中')}",
             _optimization_conclusion_line(state),
             f"- 正式保留配置 {best.get('gpu_policy', 'gpu_lru')} / {best.get('policy', '未知')}，并发 {best.get('concurrency', 1)}，GPU 块 {best.get('gpu_kv_blocks', '—')}，CPU 块 {best.get('cpu_kv_blocks', '—')}"]
    options = state.get("options") or {}
    lines.append(f"- 已用 {len(state.get('runs') or [])} / {options.get('max_runs', '—')} 次运行，"
                 f"实际完成 {sum(bool(r.get('evaluated')) for r in state.get('rounds', []))} 轮评估。")
    if state.get("best_run_ids"):
        lines.append("- 保留配置的正式运行 " + "、".join(state["best_run_ids"]))

    # Token & output quality summary
    initial_summary = (state.get("initial") or {}).get("request_summary") or {}
    avg_prompt = initial_summary.get("avg_prompt_tokens")
    avg_comp = initial_summary.get("avg_completion_tokens")
    comp_rate = _output_completeness_rate(initial_summary)
    cons_rate = _output_consistency_rate(state.get("rounds") or [])
    lines.append(
        f"- 负载与输出质量：负载类别 `{workload_category(best.get('workload_path'))}`，"
        f"平均输入 Token {_fmt_num(avg_prompt)}，平均输出 Token {_fmt_num(avg_comp)}，"
        f"输出完整率 {_fmt_pct(comp_rate)}，成对输出一致率 {_fmt_pct(cons_rate)}"
    )

    # Phase timing breakdown
    root_for_timing = folder.parent.parent if folder.parent.name == ".optimizations" else None
    timing = _build_optimization_timing_summary(root_for_timing, state.get("runs") or [])
    lines += [
        "", "## 阶段耗时拆解", "",
        "| 模型初始化 | 策略切换 | 预热 | 实际推理测量 | 分析 | 常驻复用次数 | 冷启动次数 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| {_fmt_sec(timing['total_server_startup_seconds'])} | {_fmt_sec(timing['total_policy_switch_seconds'])} | "
        f"{_fmt_sec(timing['total_warmup_seconds'])} | {_fmt_sec(timing['total_measurement_seconds'])} | "
        f"{_fmt_sec(timing['total_analysis_seconds'])} | {timing['reused_server_runs']} | {timing['cold_start_runs']} |",
        "",
    ]

    # Offline trace replay ranking summary
    offline_replays = [r for r in (state.get("offline_replays") or []) if isinstance(r, dict)]
    if offline_replays:
        lines += ["## 离线轨迹回放预筛", ""]
        for replay in offline_replays:
            lines.append(
                f"- 来源运行 `{replay.get('source_run_id', '—')}` · 轨迹源 `{replay.get('trace_source', '—')}` · "
                f"访问 {replay.get('total_accesses', '—')} 次（去重 {replay.get('unique_blocks', '—')} 块）· "
                f"回放耗时 {_fmt_ms(replay.get('elapsed_ms'), 2)}"
            )
            ranked_rows = [
                ("GPU", row) for row in (replay.get("gpu_results") or []) if isinstance(row, dict)
            ] + [
                ("CPU", row) for row in (replay.get("cpu_results") or []) if isinstance(row, dict)
            ]
            if ranked_rows:
                lines += [
                    "| 类型 | 策略 | 命中率 | 相对基线变化 | 淘汰次数 | 重算块数 |",
                    "| --- | --- | ---: | ---: | ---: | ---: |",
                ]
                for kind_lbl, row in ranked_rows:
                    delta_hr = row.get("hit_rate_delta_vs_incumbent")
                    delta_str = f"{delta_hr * 100:+.2f}%" if _is_finite_number(delta_hr) else "—"
                    lines.append(
                        f"| {kind_lbl} | {row.get('policy', '—')} | {_fmt_pct(row.get('hit_rate'), 2)} | "
                        f"{delta_str} | {row.get('evictions', '—')} | {row.get('recomputed_blocks', '—')} |"
                    )
        lines.append("")
    if is_exploration:
        p_cfg = provisional if isinstance(provisional, dict) else best
        lines += [
            f"- 快速探索暂优配置 {p_cfg.get('gpu_policy', 'gpu_lru')} / {p_cfg.get('policy', '未知')}，并发 {p_cfg.get('concurrency', 1)}，GPU 块 {p_cfg.get('gpu_kv_blocks', '—')}，CPU 块 {p_cfg.get('cpu_kv_blocks', '—')}（不修改正式最优配置，正式采纳需至少 3 对且每组 ≥ 100 条完整成功请求）",
            f"- 探索均衡门槛：TTFT P95 降低 ≥ {state.get('minimum_ttft_gain_pct', 5)}% 且吞吐下降 ≤ {state.get('minimum_ttft_gain_pct', 5)}%，或吞吐提升 ≥ {state.get('minimum_ttft_gain_pct', 5)}% 且 TTFT P95 增加 ≤ {state.get('minimum_ttft_gain_pct', 5)}%（边界值计入）。",
        ]
    elif state.get("scoring") == "balanced_v1":
        lines.append(f"- 首 Token P95、端到端 P95、吞吐等权，综合得分中位数须超过 {state['minimum_score_pct']}%，"
                     "至少三分之二组得分为正。吞吐取 Token 和请求吞吐改善的均值，有分段时首 Token 取全程与两段中最差的改善率。"
                     "回答完整性、输出一致性、已配置的服务目标与实验身份仍需通过校验。")
    else:
        lines.append(f"- 每组首段等待 P95 改善须超过 {state.get('minimum_ttft_gain_pct', '—')}%。"
                     "同并发、回答完整一致且通过已提供的标准答案校验，端到端 P95、请求和输出吞吐均不得恶化超过 5%。")
    if (state.get("options") or {}).get("live"):
        lines += ["- 热切换模式共用已预热的缓存，前一窗口可能影响下一窗口。结果仅适用于本次连续负载。"]
    diagnostics = [d for d in (state.get("diagnostics") or []) if isinstance(d, dict)]
    if diagnostics:
        lines += ["", "## 诊断驱动动作", ""]
        for d in diagnostics:
            note = d.get("note") or d.get("action") or d.get("kind", "—")
            src = d.get("source_run_id", "—")
            probe = f" → 诊断运行 {d['probe_run_id']}" if d.get("probe_run_id") else ""
            lines.append(f"- [{d.get('kind', 'diagnostic')}] 来源 {src}{probe}：{note}")
    for group in state.get("screens", []):
        lines += ["", f"## 第 {group['round']} 轮候选试跑", "",
                  f"预留 {group['reserved_runs']} 次独立正式运行。试跑数据仅用于排序。", ""]
        plan = group.get("plan") or {}
        if plan.get("split"):
            lines.append(f"检测到热点变化，连续试跑 {plan['requests']} 条，第 {plan['split']} 条后分段。")
        for trial in group["trials"]:
            cfg = trial["config"]
            gain = trial.get("gain_pct")
            gain_text = f"{gain:+.2f}%" if _is_finite_number(gain) else "—"
            a, b = (trial.get(k, {}).get("run_id") for k in ("baseline", "candidate"))
            selected = "，入选正式对照" if b and b == group.get("selected_run_id") else ""
            why = trial.get("screening_reason", "未完成")
            lines.append(f"- {cfg['gpu_policy']} / {cfg['policy']}（CPU {cfg['cpu_kv_blocks']} 块）"
                         f" · {trial['reason']} · 首 Token P95 改善 {gain_text} · "
                         f"{'综合得分未超过零' if why == 'screen_no_gain' and 'score_pct' in trial else GUARD_REASONS.get(why, why)}{selected} · {a or '—'} → {b or '—'}")
            if "score_pct" in trial:
                lines.append(f"  - 综合得分 {trial['score_pct']:+.2f}%")
            if trial.get("phase_gains"):
                lines.append("  - 切换前 / 后改善 " + " / ".join(f"{v:+.2f}%" for v in trial["phase_gains"]))
    last = state.get("last_window") if isinstance(state.get("last_window"), dict) else {}
    if last:
        lines.append(f"- 最后窗口 {last.get('source_run_id')} · {last.get('reason', '')}")
        for item in last.get("skipped") or []:
            if isinstance(item, dict):
                lines.append(f"- 未执行 {item.get('id', '—')}（{item.get('skip', '—')}）")
    bars = []
    for step in state.get("rounds") or []:
        if not isinstance(step, dict):
            continue
        evidence = step.get("block_reuse") or {}
        reason = str(step.get("candidate_reason") or "")
        has_caveat = reason.endswith(":with_diagnostic_caveat")
        base_reason = reason.removesuffix(":with_diagnostic_caveat")
        selection = step.get("selection") if isinstance(step.get("selection"), dict) else {}
        if selection and selection.get("reason"):
            reason = selection.get("reason", "")
        elif base_reason == "compare_cpu_contention_lower_concurrency":
            trig = step.get("diagnostic_trigger") if isinstance(step.get("diagnostic_trigger"), dict) else {}
            reason = f"诊断触发 CPU 竞争，固定其他参数仅将并发从 {trig.get('from_concurrency', '—')} 降至 {trig.get('to_concurrency', '—')}"
        elif base_reason == "compare_gpu_eviction_at_fixed_capacity":
            base_gpu = (step.get("baseline_config") or {}).get("gpu_policy", "gpu_lru")
            cand_gpu = (step.get("candidate_config") or {}).get("gpu_policy", "gpu_lru")
            reason = f"固定容量与 CPU 配置，对照 GPU 淘汰算法 {base_gpu} → {cand_gpu}"
        elif evidence.get("observed_evictions") is not None:
            reason = base_reason + (f"（CPU 块加载 {evidence.get('loads', '—')} 次，淘汰 {evidence.get('observed_evictions', '—')} 块，"
                                    f"其中淘汰后再次查找未命中 {evidence.get('post_eviction_misses', '—')} 次）")
        if has_caveat:
            reason += "（伴随非致命主机诊断告警，处于基础探索阶段）"
        tc = step.get("telemetry_confidence", "ok")
        gains = step.get("paired_ttft_p95_gain_pct") or []
        gain_str = (
            "，配对 TTFT P95 改善 " + ", ".join(f"{g:+.2f}%" if _is_finite_number(g) else "—" for g in gains)
            if gains else ""
        )
        lines += ["", f"## 第 {step.get('round', '—')} 轮", "", f"- 建议来源 {step.get('source_run_id', '—')}"]
        if step.get("reason") in GUARD_REASONS:
            lines.append("- " + GUARD_REASONS[step["reason"]])
        if "median_score_pct" in step:
            lines.append(f"- 综合中位数 {step['median_score_pct']:+.2f}%，正收益 {step['positive_pairs']} / {len(step['pairs'])} 组")
            for p in step["pairs"]:
                c = p["components"]
                lines.append(f"  - 第 {p['repeat']} 组综合 {c['score']:+.2f}%，首 Token 分量 {c['ttft']:+.2f}%，"
                             f"端到端 {c['e2e']:+.2f}%，吞吐 {c['throughput']:+.2f}%")
        for pair in step.get("pairs") or []:
            if pair.get("phase_gains"):
                lines.append(f"- 第 {pair['repeat']} 组切换前 / 后改善 " +
                             " / ".join(f"{v:+.2f}%" for v in pair["phase_gains"]))
            for role in ("baseline", "candidate"):
                events = ((pair.get(role) or {}).get("gpu_cache") or {}).get("priority_rebuilds")
                if events:
                    lines.append(f"- 第 {pair['repeat']} 组{'候选' if role == 'candidate' else '基线'}重排发生在第 " +
                                 "、".join(str(e["completed"]) for e in events) + " 条请求完成时")
        if step.get("diagnostic_probe_run_id"):
            lines.append(f"- 压力探测辅助选型 {step['diagnostic_probe_run_id']}（仅用于选候选，对照仍回到原负载验证）")
        if selection:
            sel_id = (selection.get("selected") or {}).get("id", "—") if isinstance(selection.get("selected"), dict) else "—"
            prev_id = (selection.get("preview") or {}).get("id", "无") if isinstance(selection.get("preview"), dict) else "无"
            lines.append(f"- 回看 {selection.get('window_seconds', '—')} 秒，连续采样 {selection.get('samples', '—')} 次，"
                         f"试算首选 {prev_id}，实际对照 {sel_id}")
            if selection.get("cost_warning"):
                lines.append("- " + str(selection["cost_warning"]))
            for item in selection.get("skipped") or []:
                if isinstance(item, dict):
                    lines.append(f"- 跳过 {item.get('id', '—')}（{item.get('skip', '—')}）")
        lines += [f"- 尝试原因 {reason}", "- 配置变更 " + json.dumps(step.get("config_diff", {}), ensure_ascii=False),
                  f"- 结论 {'对照未完成' if step.get('evaluated') is False else step.get('outcome', '—')}，依据 {step.get('reason', '等待实验完成')}，遥测置信度 {tc}{gain_str}"]
        for delta_line in (_fmt_delta(step.get("vs_baseline"), "本轮基线"), _fmt_delta(step.get("vs_initial"), "初始配置")):
            if delta_line:
                lines.append(delta_line)
        if step.get("sample_limitation"):
            lines.append(f"- 样本限制：{step['sample_limitation']}")
        lines += [
            "| 重复 | 角色 | run_id | 并发 | GPU 算法 | 命中块次 | 淘汰块次 | TTFT P95 ms | E2E P95 ms | 输出吞吐 token/s | 请求吞吐 req/s | 与同组基线输出一致 | SLO 达标吞吐 req/s | 可用主机内存最低 MB |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for pair in step.get("pairs") or []:
            if not isinstance(pair, dict):
                continue
            for role in ("baseline", "candidate"):
                if role not in pair or not isinstance(pair[role], dict):
                    continue
                run = pair[role]
                metrics = run.get("request_summary") or {}
                p95 = metrics.get("client_ttft_ms_p95")
                tok_s = metrics.get("successful_output_tokens_per_second")
                req_s = metrics.get("successful_requests_per_second")
                bars.append((f"轮 {step.get('round', '—')} / 重复 {pair.get('repeat', '—')} / {role}", p95))
                goodput = (metrics.get("slo") or {}).get("goodput_requests_per_second")
                match = "—"
                if role == "candidate":
                    match = _format_pair_output_match(pair, pair.get("baseline"), run)
                gpu = run.get("gpu_cache") or {}
                p95_fmt = _fmt_num(p95, 2)
                e2e_fmt = _fmt_num(metrics.get("client_e2e_ms_p95"), 2)
                tok_fmt = _fmt_num(tok_s, 2)
                req_fmt = _fmt_num(req_s, 2)
                goodput_fmt = _fmt_num(goodput, 2)
                mem_fmt = _fmt_num(run.get("host_available_mb_min"), 1)
                lines.append(f"| {_fmt_opt(pair.get('repeat'))} | {role} | {_fmt_opt(run.get('run_id'))} | "
                             f"{_fmt_opt((run.get('config') or {}).get('concurrency', 1))} | "
                             f"{_fmt_opt((run.get('config') or {}).get('gpu_policy', 'gpu_lru'))} | "
                             f"{_fmt_opt(gpu.get('prefix_block_hits'))} | {_fmt_opt(gpu.get('evicted_blocks'))} | {p95_fmt} | "
                             f"{e2e_fmt} | {tok_fmt} | {req_fmt} | {match} | "
                             f"{goodput_fmt} | {mem_fmt} |")
        ack_line = _applied_ack_line(step.get("applied"))
        if ack_line:
            lines += ["", ack_line]
    unexecuted = [u for u in (state.get("unexecuted_actions") or []) if isinstance(u, dict)]
    if unexecuted:
        lines += ["", "## 尚未完成正式验证的项目", ""]
        for item in unexecuted:
            if item.get("kind") == "round_budget_shortfall":
                lines.append(f"- 下一轮需要 {item['needed_runs']} 次，剩余 {item['remaining_runs']} 次，"
                             f"还差 {item['missing_runs']} 次。")
            elif item.get("kind") == "cpu_policy":
                lines.append(f"- {item['policy']} · CPU {item['cpu_kv_blocks']} 块")
            elif item.get("kind") == "gpu_policy":
                lines.append(f"- {item['gpu_policy']}")
            else:
                lines.append("- " + json.dumps(item, ensure_ascii=False))
    links = []
    for run in state.get("runs") or []:
        name = run.get("run_id") if isinstance(run, dict) else None
        if not name:
            continue
        if (folder.parent.parent / name / "report.html").is_file():
            links.append((name, "../../" + quote(name, safe="") + "/report.html"))
        else:
            lines.append(f"- {name} 缺少单次运行报告，请检查该实验的 analysis.json 和 manifest.json。")
    publish(folder, lines, bars, "各轮首 token P95（ms）", links)


def render(folder, *, include_runs=False):
    folder = Path(folder)
    if folder.name == "history.json":
        if folder.parent.is_dir() and not folder.is_file():
            raise FileNotFoundError(f"缺少优化记录 {folder}，请核对结果根目录和任务 ID")
        folder = folder.parent
    if not folder.is_dir():
        raise FileNotFoundError(f"结果目录不存在：{folder}。WSL /tmp 中的实验可能已清理，请检查 --results-dir 和任务 ID")
    def read(name):
        path = folder / name
        if not path.is_file():
            raise FileNotFoundError(f"缺少结果文件 {path}，请检查实验状态和结果目录")
        return json.loads(path.read_text(encoding="utf-8"))
    if (folder / "history.json").is_file() or folder.parent.name == ".optimizations":
        state = read("history.json")
        if not isinstance(state, dict) or not {"optimization_id", "runs", "rounds", "best_config"} <= state.keys():
            raise ValueError(f"优化记录不完整：{folder / 'history.json'}")
        if include_runs:
            if not isinstance(state["runs"], list):
                raise ValueError(f"优化记录不完整：{folder / 'history.json'}")
            root = folder.resolve().parent.parent
            for run in state["runs"]:
                if not isinstance(run, dict) or not isinstance(run.get("run_id"), str) or not run["run_id"]:
                    continue
                member = root / run["run_id"]
                if member.is_symlink() or member.resolve().parent != root:
                    raise ValueError("Invalid member run path")
                if (member / "analysis.json").is_file() and (member / "manifest.json").is_file():
                    meta = json.loads((member / "manifest.json").read_text(encoding="utf-8"))
                    if not isinstance(meta, dict) or meta.get("run_id") != member.name or meta.get("optimization_id") != state["optimization_id"]:
                        raise ValueError(f"实验不属于此优化任务：{member.name}")
                    render(member)
        optimization_report(folder, state)
    else:
        manifest = read("manifest.json")
        if not isinstance(manifest, dict):
            raise ValueError(f"实验记录格式异常：{folder / 'manifest.json'}")
        if "members" in manifest:
            comparison_report(folder, manifest, read("summary.json"))
        else:
            run_report(folder, manifest, read("analysis.json"))
    return folder / "report.html"


def save(path, content):
    temp = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as handle:
            temp = Path(handle.name)
            handle.write(content)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def run_report(out, manifest, analysis):
    manifest = manifest or {}
    analysis = analysis or {}
    cfg = manifest.get("config") or {}
    summary = analysis.get("summary") or {}
    slo = analysis.get("slo") or {}
    monitoring = analysis.get("kv_monitoring")
    diagnosis = analysis.get("diagnosis") or {}
    limits = analysis.get("limitations") or []
    telemetry = analysis.get("telemetry") or {}
    telemetry_sources = telemetry.get("sources") or {}
    assessment = analysis.get("recommendation_assessment")
    gpu = analysis.get("gpu_cache") or {}
    outputs = summary.get("output_completeness") or {}
    lines = ["# TraceKV 实验报告", "", f"- run_id: {manifest.get('run_id', out.name)}",
             f"- 状态: {manifest.get('status', '未知')}", f"- 策略: {cfg.get('policy', '未知')}",
             ("- llama.cpp · GGUF 原生缓存，按每个并发槽的上下文长度分配，不应用 vLLM 块预算或淘汰算法。"
              if cfg.get("backend") == "llama_cpp" else
              f"- GPU 淘汰算法 {cfg.get('gpu_policy', 'gpu_lru')}，引擎 PID {gpu.get('pid') if gpu.get('pid') is not None else '未记录'}"),
             f"- 正式测量窗口内 GPU 前缀命中 {_fmt_opt(gpu.get('prefix_block_hits'))} 块次，"
             f"分配 {_fmt_opt(gpu.get('allocated_blocks'))} 块次，淘汰 {_fmt_opt(gpu.get('evicted_blocks'))} 块次",
             f"- 调度器记录的在用 KV 峰值 {_fmt_opt(gpu.get('peak_active_blocks'))} 块。定时采样可能漏过短峰值。",
             f"- 截断 {_fmt_opt(outputs.get('truncated'))} 条，标准答案校验 {_fmt_opt(outputs.get('checked'))} 条，"
             f"不匹配 {_fmt_opt(outputs.get('incorrect'))} 条。未提供标准答案的请求仅检查完整性与一致性。",
             "- 缓存准备 " + ("常驻服务共享缓存，按窗口预热。" if manifest.get("live_policy") else "新服务启动后执行固定工作负载预热。"),
             f"- 成功/已记录请求: {_fmt_opt(summary.get('successful_requests'))}/{_fmt_opt(summary.get('requests'))}",
             f"- 计划请求数: {_fmt_opt(cfg.get('requests'))}，负载类别: `{workload_category(cfg.get('workload_path'))}`",
             f"- TTFT P50 / P95 (ms): {_fmt_num(summary.get('client_ttft_ms_p50'), 2)} / {_fmt_num(summary.get('client_ttft_ms_p95'), 2)}",
             f"- E2E P50 / P95 (ms): {_fmt_num(summary.get('client_e2e_ms_p50'), 2)} / {_fmt_num(summary.get('client_e2e_ms_p95'), 2)}",
             f"- TPOT 估计 P50 / P95 (ms): {_fmt_num(summary.get('client_tpot_estimate_ms_p50'), 2)} / {_fmt_num(summary.get('client_tpot_estimate_ms_p95'), 2)}",
             f"- 输出吞吐 (token/s): {_fmt_num(summary.get('successful_output_tokens_per_second'), 2)}，请求吞吐 (req/s): {_fmt_num(summary.get('successful_requests_per_second'), 2)}",
             f"- 平均输入 / 输出 Token: {_fmt_num(summary.get('avg_prompt_tokens'))} / {_fmt_num(summary.get('avg_completion_tokens'))}，输出完整率: {_fmt_pct(_output_completeness_rate(summary))}",
             f"- 阶段耗时: 常驻复用={'是' if manifest.get('reused_server') else '否'}，模型初始化 {_fmt_sec(manifest.get('server_startup_seconds'))}，策略切换 {_fmt_sec(manifest.get('policy_switch_seconds'))}，预热 {_fmt_sec(manifest.get('warmup_seconds'))}，测量 {_fmt_sec(manifest.get('measurement_seconds'))}，分析 {_fmt_sec(manifest.get('analysis_seconds'))}",
             f"- 采集范围: {cfg.get('trace_profile', 'sampling')}",
             f"- SLO 达标请求: {_fmt_opt(slo.get('passed'))}；未知: {_fmt_opt(slo.get('unknown'))}；未配置: {not slo.get('configured', False)}",
             f"- SLO 达标吞吐 (请求/s): {_fmt_num(slo.get('goodput_requests_per_second'), 2)}",
             "- 客户端 TPOT 为内容块粒度估计；内容块间隔不解释为逐 token ITL。",
             f"- 错误: {manifest.get('error') or '无'}",
             "- 短负载结果仅用于链路验收；小样本分位数不能作为性能收益结论。", "", "## 数据与限制", ""]
    lines += ["- " + str(item) for item in limits]
    queue = [row for row in analysis.get("stage_histograms") or []
             if row.get("name") == "request_queue_time_seconds" and row.get("count")]
    for row in queue:
        lower, upper = row.get("p95_lower_bound_ms"), row.get("p95_upper_bound_ms")
        lines.append(f"- 排队耗时 P95 下界 {_fmt_ms(lower, 3)}，上界 {_fmt_ms(upper, 3)}。"
                     "按直方图和耗时总和约束，缺失的界限显示为 —。")
    if summary.get("by_prompt_tokens"):
        lines += ["", "## 按输入长度拆分成功请求", "",
                  "| 输入 token | 条数 | 首段等待总和 ms | 首段等待 P95 ms | 首段之后 P95 ms | 输出 token 中位数 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for label, group in sorted(summary["by_prompt_tokens"].items()):
            values = [group.get(k) for k in ("requests", "ttft_ms_sum", "ttft_ms_p95",
                                              "after_first_ms_p95", "output_tokens_p50")]
            lines.append(f"| {label} | " + " | ".join(
                str(round(v, 2)) if _is_finite_number(v) else "—" for v in values) + " |")
        lines += ["", "首段之后按每条请求的 E2E 减 TTFT 统计，包含传输和收尾。"
                  "首段更早到达不能单独证明逐 token 生成加速。样本不足 100 条的分组仅供排查。"]
    sched = (manifest.get("sources") or {}).get("sched") or {}
    if cfg.get("trace_profile") == "ebpf" and sched:
        quality = sched.get("quality") or {}
        lines += ["", "## 内核采集", "",
                  f"- 采集方式 {sched.get('access_mode') or '未知'}，探针组合 {sched.get('probe_set', '未知')}",
                  f"- 会话状态 {sched.get('phase', sched.get('status', '未知'))}，测量窗口内目标事件 {sched.get('event_count', '未知')}",
                  f"- 质量判定 {quality.get('status', '未知')}，完整采集流计数见 sched_summary.json"]
        if sched.get("error"):
            lines.append("- 采集错误 " + str(sched["error"]))
        if isinstance(quality.get("probes"), dict) and quality["probes"]:
            lines += ["", "以下计数覆盖从启动到停止的完整采集流，包含测量窗口外的事件。", "",
                      "| 探针 | 状态 | 内核输出 | 解析成功 | 估计丢失 |", "| --- | --- | ---: | ---: | ---: |"]
            for name, group in quality["probes"].items():
                group = group or {}
                values = [str(group.get(k)) if group.get(k) is not None else "—" for k in ("kernel", "parsed", "lost")]
                lines.append(f"| {name} | {group.get('status', '未知')} | " + " | ".join(values) + " |")
    lines += ["", "## 调查提示", "",
              "- 提示类型: " + str(diagnosis.get("primary_bottleneck", "未知")),
              "- " + str(diagnosis.get("summary", "无调查摘要")),
              "- 以上为阈值调查提示，未建立因果关系；缺失指标不能说明系统正常。",
              "- 规则阈值未经过瓶颈分类准确率校准。",
              "- 有效采样数: " + json.dumps(diagnosis.get("source_coverage", {}), ensure_ascii=False),
              "", "## 可追溯文件", "",
              "- 配置与进程记录: manifest.json",
              "- 请求与统计: requests.jsonl、request_summary.json",
              "- 原始采样与窗口结果: snapshots.jsonl、aligned_snapshots.jsonl",
              "- 调查依据: bottleneck_diagnosis.json",
              "- 统一结果清单: summary.json",
              "- 外部缓存与 eBPF 接入统计: telemetry_summary.json", "", "## 外部接入数据", "",
              "- 缓存事件数: " + str((telemetry_sources.get("cache") or {}).get("event_count", 0)),
              "- eBPF 事件数: " + str((telemetry_sources.get("ebpf") or {}).get("event_count", 0)),
              "- 缺失与采集失败、目标范围和丢失统计见 telemetry_summary.json。",
              "- 外部批次不混入实时快照调查规则，也不构成逐请求因果证明。",
              "", "## 阶段指标与建议复核", "",
              "- 排队/prefill/decode 等带标签直方图见 stage_summary.json。",
              "- 建议复核: " + (str(assessment.get("status", "未知")) if isinstance(assessment, dict) else "本次未关联策略建议"),
              "- 平台不会根据单次短负载宣称建议有效。"]

    if monitoring:
        lines += _format_monitoring_lines(report_lines(monitoring))
    lines += cross_layer_lines(diagnosis.get("cross_layer", {}))
    if analysis.get("decision_record"):
        lines += render_decision_markdown(analysis["decision_record"])
    publish(out, lines, run_bars(summary))


def comparison_report(folder, manifest, summary):
    manifest = manifest or {}
    summary = summary or {}
    cells = summary.get("cells") or {}
    overhead = summary.get("instrumentation_comparisons") or []
    source_sets = summary.get("identity_checks") or {}
    lines=["# TraceKV 多轮对照报告","",f"- comparison_id: {manifest.get('comparison_id', folder.name)}",f"- 状态: {manifest.get('status', '未知')}","",
           "| 策略/采集范围 | 完成/失败或中断 | 成功请求 | 观察结论 |","| --- | --- | --- | --- |"]
    for key,cell in cells.items():
        cell = cell or {}
        lines.append(
            f"| {key} | {_fmt_opt(cell.get('completed'))}/{_fmt_opt(cell.get('failed_or_interrupted'))} | "
            f"{_fmt_opt(cell.get('successful_requests'))} | {_fmt_opt(cell.get('comparison_result'))} |"
        )
    lines+=["","## 各组合描述统计","",
            "| 组合 | TTFT P95 均值 ms | E2E P95 均值 ms | 客户端 TPOT 估计 P95 均值 ms | SLO 达标吞吐均值 请求/s |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for key,cell in cells.items():
        cell = cell or {}
        stats = cell.get("descriptive_statistics") or {}
        lines.append(
            f"| {key} | {_fmt_num((stats.get('client_ttft_ms_p95') or {}).get('mean'), 2)} | "
            f"{_fmt_num((stats.get('client_e2e_ms_p95') or {}).get('mean'), 2)} | "
            f"{_fmt_num((stats.get('client_tpot_estimate_ms_p95') or {}).get('mean'), 2)} | "
            f"{_fmt_num(cell.get('slo_goodput_mean'), 2)} |"
        )
    lines += ["", "## 采集开销对照（描述性结果）", ""]
    if overhead:
        lines += [
            "| 策略 | 采集模式 | 相对 off 变化 (%) | 基线 E2E P95 (ms) | 当前 E2E P95 (ms) |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for row in overhead:
            if not isinstance(row, dict):
                continue
            policy = row.get("policy")
            profile = row.get("profile")
            rel = row.get("e2e_p95_relative_change_pct")
            rel_str = f"{rel:+.2f}%" if _is_finite_number(rel) else "—"
            base_e2e = row.get("baseline_e2e_p95_ms")
            if base_e2e is None and policy:
                base_e2e = (((cells.get(f"{policy}/off") or {}).get("descriptive_statistics") or {}).get("client_e2e_ms_p95") or {}).get("mean")
            curr_e2e = row.get("current_e2e_p95_ms")
            if curr_e2e is None and policy and profile:
                curr_e2e = (((cells.get(f"{policy}/{profile}") or {}).get("descriptive_statistics") or {}).get("client_e2e_ms_p95") or {}).get("mean")
            lines.append(
                f"| {_fmt_opt(policy)} | {_fmt_opt(profile)} | {rel_str} | "
                f"{_fmt_num(base_e2e, 2)} | {_fmt_num(curr_e2e, 2)} |"
            )
    else:
        lines.append("- 暂无采集开销对照数据。")
    manual_decisions = _load_manual_decisions(summary, folder)
    if manual_decisions:
        lines += [
            "", "## 人工决策记录", "",
            "| 采集档位 | 决策结果 | 原因 | 记录时间 (UTC) |",
            "| --- | --- | --- | --- |",
        ]
        for profile, dec in sorted(manual_decisions.items()):
            lines.append(
                f"| {_fmt_cell_text(profile)} | {_fmt_cell_text(dec.get('outcome'))} | "
                f"{_fmt_cell_text(dec.get('reason'))} | {_fmt_cell_text(dec.get('recorded_at_utc'))} |"
            )
    lines+=["","## 可比性核验",""]+["- "+key+": "+json.dumps(value,ensure_ascii=False) for key,value in source_sets.items()]
    lines+=["","## 执行配置","",json.dumps(manifest.get("config", {}),ensure_ascii=False,indent=2)]
    lines+=["","## 原始实验",""]+["- 第 "+str(m.get("repeat", "—"))+" 轮 "+str(m.get("policy", "—"))+"/"+str(m.get("trace_profile", "—"))+" "+str(m.get("run_id") or "未启动")+"："+str(m.get("status", "未知"))+("；"+str(m["error"]) if m.get("error") else "") for m in (manifest.get("members") or []) if isinstance(m, dict)]
    lines+=["","## 评价规则与限制",""]+["- "+str(s) for s in (summary.get("limitations") or [])]
    if summary.get("decision_record"):
        lines += render_decision_markdown(summary["decision_record"])
    publish(folder, lines, [(key, (((cell or {}).get("descriptive_statistics") or {}).get("client_e2e_ms_p95") or {}).get("mean")) for key, cell in cells.items()], "各组合按轮 E2E P95 均值（ms）")


def report_arguments(parser):
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("folder", type=Path, nargs="?", help="实验目录、对照目录或 history.json")
    group.add_argument("--optimization-id", help="优化任务 ID 或 latest")
    parser.add_argument("--include-runs", action="store_true", help="同时重建已有实验的报告")


def report_command(args):
    folder = args.folder or history_path(args.results_dir, args.optimization_id).parent
    path = render(folder, include_runs=args.include_runs)
    print(json.dumps({"report": str(path)}, ensure_ascii=False) if getattr(args, "json", False) else path)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=results_root())
    report_arguments(parser)
    try:
        report_command(parser.parse_args())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
