"""Render saved run, comparison and optimization evidence without starting an experiment."""
import argparse
from html import escape
import json
from pathlib import Path
import tempfile
from urllib.parse import quote

from policy.monitoring import report_lines
from app.decisions import render_decision_markdown
from tools.results import history_path, results_root


def cross_layer_lines(cross):
    if not cross:
        return []
    lines = ["", "## 跨层诊断", "", "- 状态 " + cross["status"],
             "- 缺失证据 " + (", ".join(cross["missing"]) or "无"),
             "- 同一时间窗内的观测需要受控对照验证。"]
    if "aligned_windows" in cross:
        lines.append(f"- 同时观测到目标线程事件、KV 指标和请求等待首 token 的时间窗数 {cross['aligned_windows']}。")
    for finding in cross["findings"]:
        evidence = finding["evidence"]
        kernel = max(evidence["kernel"], key=lambda row: row["value_ms"])
        metrics = ", ".join(sorted({row["metric"] for row in evidence["cache"]}))
        requests = ", ".join(f"{row['request_id']} ({row['ttft_ms']:.1f} ms)" for row in evidence["requests"])
        lines.append(f"- {finding['window_start_utc']} 至 {finding['window_end_utc']} "
                     f"线程 {kernel['tid']} 的 {kernel['metric']} 峰值 {kernel['value_ms']:.2f} ms，"
                     f"同窗 KV 指标 {metrics}，重叠请求及首 token 延迟 {requests or '无'}。")
    return lines


def run_bars(summary):
    return [(name, summary.get(key)) for name, key in (
        ("首 token P50", "client_ttft_ms_p50"), ("首 token P95", "client_ttft_ms_p95"),
        ("端到端 P50", "client_e2e_ms_p50"), ("端到端 P95", "client_e2e_ms_p95"))]


def publish(folder, lines, bars, chart_title="请求延迟（ms）", links=()):
    lines = [str(line) for line in lines]
    save(folder / "report.md", "\n".join(lines) + "\n")
    title = escape(lines[0].lstrip("# "))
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
    values = [(str(label), value) for label, value in bars if isinstance(value, (int, float)) and value >= 0]
    if values:
        maximum = max(1, max(v for _, v in values))
        content.insert(1, "<figure><figcaption>" + escape(chart_title) + "</figcaption>" + "".join(
            f"<div>{escape(label)} <meter min='0' max='{maximum}' value='{v}'></meter> {v:.2f}</div>"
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


def optimization_report(folder, state):
    best = state["best_config"]
    lines = ["# TraceKV 自适应优化报告", "", f"- 任务 {state['optimization_id']}",
             f"- 状态 {state['status']}，停止原因 {state.get('stop_reason', '运行中')}",
             f"- 保留配置 {best.get('gpu_policy', 'gpu_lru')} / {best['policy']}，GPU 块 {best['gpu_kv_blocks']}，CPU 块 {best['cpu_kv_blocks']}",
             f"- 接受门槛为每组成对实验首 token P95 改善超过 {state['minimum_ttft_gain_pct']}%。"]
    if state.get("options", {}).get("live"):
        lines += ["- 热切换模式共用已预热的缓存，前一窗口可能影响下一窗口。结果仅适用于本次连续负载。"]
    bars = []
    for step in state["rounds"]:
        evidence = step.get("block_reuse", {})
        reason = step["candidate_reason"]
        has_caveat = reason.endswith(":with_diagnostic_caveat")
        base_reason = reason.removesuffix(":with_diagnostic_caveat")
        if base_reason == "compare_gpu_eviction_at_fixed_capacity":
            reason = (f"固定容量与 CPU 配置，对照 GPU 淘汰算法 "
                      f"{step['baseline_config']['gpu_policy']} → {step['candidate_config']['gpu_policy']}")
        elif evidence.get("observed_evictions") is not None:
            reason = base_reason + (f"（CPU 块加载 {evidence['loads']} 次，淘汰 {evidence['observed_evictions']} 块，"
                                    f"其中淘汰后再次查找未命中 {evidence['post_eviction_misses']} 次）")
        if has_caveat:
            reason += "（伴随非致命主机诊断告警，处于基础探索阶段）"
        tc = step.get("telemetry_confidence", "ok")
        gains = step.get("paired_ttft_p95_gain_pct") or []
        gain_str = "，配对 TTFT P95 改善 " + ", ".join(f"{g:+.2f}%" for g in gains) if gains else ""
        lines += ["", f"## 第 {step['round']} 轮", "", f"- 建议来源 {step['source_run_id']}",
                  f"- 尝试原因 {reason}", "- 配置变更 " + json.dumps(step["config_diff"], ensure_ascii=False),
                  f"- 结论 {step['outcome']}，依据 {step.get('reason', '等待实验完成')}，遥测置信度 {tc}{gain_str}",
                  "| 重复 | 角色 | run_id | GPU 算法 | 命中块次 | 淘汰块次 | TTFT P95 ms | 输出吞吐 token/s | 与同组基线输出一致 | SLO 达标吞吐 req/s | 可用主机内存最低 MB |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for pair in step["pairs"]:
            for role in ("baseline", "candidate"):
                if role not in pair:
                    continue
                run = pair[role]
                metrics = run["request_summary"]
                p95 = metrics.get("client_ttft_ms_p95")
                bars.append((f"轮 {step['round']} / 重复 {pair['repeat']} / {role}", p95))
                goodput = metrics.get("slo", {}).get("goodput_requests_per_second")
                match = "—"
                if role == "candidate":
                    base = pair.get("baseline", {})
                    if base.get("output_digest") and run.get("output_digest"):
                        match = "是" if run["output_digest"] == base["output_digest"] else "否"
                gpu = run.get("gpu_cache") or {}
                lines.append(f"| {pair['repeat']} | {role} | {run['run_id']} | "
                             f"{run.get('config', {}).get('gpu_policy', 'gpu_lru')} | "
                             f"{gpu.get('prefix_block_hits', '—')} | {gpu.get('evicted_blocks', '—')} | {p95} | "
                             f"{metrics.get('successful_output_tokens_per_second')} | {match} | "
                             f"{goodput} | {run['host_available_mb_min']} |")
        if step.get("applied"):
            ack = step["applied"]
            lines += ["", f"- 本轮结束时使用 {ack['algorithm']}，策略版本 {ack['version']}，引擎 PID {ack['pid']}。"]
    links = []
    for run in state["runs"]:
        name = run["run_id"]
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
            root = folder.resolve().parent.parent
            for run in state["runs"]:
                member = root / run["run_id"]
                if member.is_symlink() or member.resolve().parent != root:
                    raise ValueError("Invalid member run path")
                if (member / "analysis.json").is_file() and (member / "manifest.json").is_file():
                    meta = json.loads((member / "manifest.json").read_text(encoding="utf-8"))
                    if meta.get("run_id") != member.name or meta.get("optimization_id") != state["optimization_id"]:
                        raise ValueError(f"实验不属于此优化任务：{member.name}")
                    render(member)
        optimization_report(folder, state)
    else:
        manifest = read("manifest.json")
        if "members" in manifest:
            comparison_report(folder, manifest, read("summary.json"))
        else:
            run_report(folder, manifest, read("analysis.json"))
    return folder / "report.html"


def save(path, content):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as handle:
        temp = Path(handle.name)
        handle.write(content)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def run_report(out, manifest, analysis):
    summary, slo = analysis["summary"], analysis["slo"]
    monitoring, diagnosis = analysis.get("kv_monitoring"), analysis["diagnosis"]
    limits, telemetry = analysis["limitations"], analysis["telemetry"]
    assessment = analysis.get("recommendation_assessment")
    gpu = analysis.get("gpu_cache") or {}
    lines = ["# TraceKV 实验报告", "", f"- run_id: {manifest['run_id']}",
             f"- 状态: {manifest['status']}", f"- 策略: {manifest['config']['policy']}",
             ("- llama.cpp · GGUF 原生缓存，按每个并发槽的上下文长度分配，不应用 vLLM 块预算或淘汰算法。"
              if manifest["config"].get("backend") == "llama_cpp" else
              f"- GPU 淘汰算法 {manifest['config'].get('gpu_policy', 'gpu_lru')}，引擎 PID {gpu.get('pid', '未记录')}"),
             f"- 正式测量窗口内 GPU 前缀命中 {gpu.get('prefix_block_hits', '—')} 块次，"
             f"分配 {gpu.get('allocated_blocks', '—')} 块次，淘汰 {gpu.get('evicted_blocks', '—')} 块次",
             "- 缓存准备 " + ("常驻服务共享缓存，按窗口预热。" if manifest.get("live_policy") else "新服务启动后执行固定工作负载预热。"),
             f"- 成功/已记录请求: {summary['successful_requests']}/{summary['requests']}",
             f"- 计划请求数: {manifest['config']['requests']}",
             f"- TTFT P95 (ms): {summary['client_ttft_ms_p95']}",
             f"- E2E P95 (ms): {summary['client_e2e_ms_p95']}",
             f"- 输出吞吐 (token/s): {summary['successful_output_tokens_per_second']}",
             f"- 采集范围: {manifest['config'].get('trace_profile', 'sampling')}",
             f"- SLO 达标请求: {slo['passed']}；未知: {slo['unknown']}；未配置: {not slo['configured']}",
             f"- SLO 达标吞吐 (请求/s): {slo['goodput_requests_per_second']}",
             "- 客户端 TPOT 为内容块粒度估计；内容块间隔不解释为逐 token ITL。",
             f"- 错误: {manifest.get('error') or '无'}",
             "- 短负载结果仅用于链路验收；小样本分位数不能作为性能收益结论。", "", "## 数据与限制", ""]
    lines += ["- " + item for item in limits]
    sched = manifest.get("sources", {}).get("sched") or {}
    if manifest["config"].get("trace_profile") == "ebpf" and sched:
        quality = sched.get("quality") or {}
        lines += ["", "## 内核采集", "",
                  f"- 采集方式 {sched.get('access_mode') or '未知'}，探针组合 {sched.get('probe_set', '未知')}",
                  f"- 会话状态 {sched.get('phase', sched.get('status'))}，测量窗口内目标事件 {sched.get('event_count', '未知')}",
                  f"- 质量判定 {quality.get('status', '未知')}，完整采集流计数见 sched_summary.json"]
        if sched.get("error"):
            lines.append("- 采集错误 " + sched["error"])
        if quality.get("probes"):
            lines += ["", "以下计数覆盖从启动到停止的完整采集流，包含测量窗口外的事件。", "",
                      "| 探针 | 状态 | 内核输出 | 解析成功 | 估计丢失 |", "| --- | --- | ---: | ---: | ---: |"]
            for name, group in quality["probes"].items():
                values = [str(group[k]) if group[k] is not None else "—" for k in ("kernel", "parsed", "lost")]
                lines.append(f"| {name} | {group['status']} | " + " | ".join(values) + " |")
    lines += ["", "## 调查提示", "",
              "- 提示类型: " + diagnosis["primary_bottleneck"],
              "- " + diagnosis["summary"],
              "- 以上为阈值调查提示，未建立因果关系；缺失指标不能说明系统正常。",
              "- 规则阈值未经过瓶颈分类准确率校准。",
              "- 有效采样数: " + json.dumps(diagnosis["source_coverage"], ensure_ascii=False),
              "", "## 可追溯文件", "",
              "- 配置与进程记录: manifest.json",
              "- 请求与统计: requests.jsonl、request_summary.json",
              "- 原始采样与窗口结果: snapshots.jsonl、aligned_snapshots.jsonl",
              "- 调查依据: bottleneck_diagnosis.json",
              "- 统一结果清单: summary.json",
              "- 外部缓存与 eBPF 接入统计: telemetry_summary.json", "", "## 外部接入数据", "",
              "- 缓存事件数: " + str(telemetry["sources"]["cache"]["event_count"]),
              "- eBPF 事件数: " + str(telemetry["sources"]["ebpf"]["event_count"]),
              "- 缺失与采集失败、目标范围和丢失统计见 telemetry_summary.json。",
              "- 外部批次不混入实时快照调查规则，也不构成逐请求因果证明。",
              "", "## 阶段指标与建议复核", "",
              "- 排队/prefill/decode 等带标签直方图见 stage_summary.json。",
              "- 建议复核: " + (assessment["status"] if assessment else "本次未关联策略建议"),
              "- 平台不会根据单次短负载宣称建议有效。"]

    if monitoring:
        lines += report_lines(monitoring)
    lines += cross_layer_lines(diagnosis.get("cross_layer", {}))
    if analysis.get("decision_record"):
        lines += render_decision_markdown(analysis["decision_record"])
    publish(out, lines, run_bars(summary))


def comparison_report(folder, manifest, summary):
    cells, overhead = summary["cells"], summary["instrumentation_comparisons"]
    source_sets = summary["identity_checks"]
    lines=["# TraceKV 多轮对照报告","",f"- comparison_id: {manifest['comparison_id']}",f"- 状态: {manifest['status']}","",
           "| 策略/采集范围 | 完成/失败或中断 | 成功请求 | 观察结论 |","| --- | --- | --- | --- |"]
    for key,cell in cells.items():
        lines.append(f"| {key} | {cell['completed']}/{cell['failed_or_interrupted']} | {cell['successful_requests']} | {cell['comparison_result']} |")
    lines+=["","## 各组合描述统计","",
            "| 组合 | TTFT P95 均值 ms | E2E P95 均值 ms | 客户端 TPOT 估计 P95 均值 ms | SLO 达标吞吐均值 请求/s |",
            "| --- | --- | --- | --- | --- |"]
    for key,cell in cells.items():
        stats=cell["descriptive_statistics"]
        lines.append(f"| {key} | {stats['client_ttft_ms_p95']['mean']} | {stats['client_e2e_ms_p95']['mean']} | {stats['client_tpot_estimate_ms_p95']['mean']} | {cell['slo_goodput_mean']} |")
    lines+=["","## 采集开销对照（描述性结果）",""]+["- "+json.dumps(row,ensure_ascii=False) for row in overhead]
    lines+=["","## 可比性核验",""]+["- "+key+": "+json.dumps(value,ensure_ascii=False) for key,value in source_sets.items()]
    lines+=["","## 执行配置","",json.dumps(manifest["config"],ensure_ascii=False,indent=2)]
    lines+=["","## 原始实验",""]+["- 第 "+str(m["repeat"])+" 轮 "+m["policy"]+"/"+m["trace_profile"]+" "+str(m.get("run_id") or "未启动")+"："+m["status"]+("；"+m["error"] if m.get("error") else "") for m in manifest["members"]]
    lines+=["","## 评价规则与限制",""]+["- "+s for s in summary["limitations"]]
    if summary.get("decision_record"):
        lines += render_decision_markdown(summary["decision_record"])
    publish(folder, lines, [(key, cell["descriptive_statistics"]["client_e2e_ms_p95"]["mean"]) for key, cell in cells.items()], "各组合按轮 E2E P95 均值（ms）")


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
