"""Unified TraceKV CLI sharing the same run, comparison, and decision records as the Web backend."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from app.comparisons import Comparisons
from app.decisions import (
    format_decision_text,
    load_comparison_decision_record,
    load_run_decision_record,
)
from app.jobs import Jobs
from app.recommendations import get as get_recommendation, register as register_recommendation, resolve as resolve_recommendation
from contracts.platform import StrategyRequest
from policy.interface import evaluate as evaluate_strategy
from tools.run_experiment import analyze, create_run, execute, load_jsonl, validate_config
from tools.results import results_root
from tools.report import report_arguments, report_command
from tools.optimize import arguments as optimization_arguments


def _emit(payload: dict | list, text: str, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(text)


def _cmd_runs(args) -> int:
    jobs = Jobs(args.results_dir)
    runs = jobs.list()
    if args.status:
        runs = [r for r in runs if r.get("status") == args.status]
    runs = runs[: args.limit]
    if args.json:
        print(json.dumps({"runs": runs}, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    if not runs:
        print("暂无实验记录。")
        return 0
    for r in runs:
        cfg = r.get("config") or {}
        print(
            f"{r.get('run_id')} | status={r.get('status')} | policy={cfg.get('policy')} "
            f"| gpu_policy={cfg.get('gpu_policy', 'gpu_lru')} "
            f"| trace={cfg.get('trace_profile', 'sampling')} | requests={r.get('recorded_requests', 0)}/{cfg.get('requests', '?')}"
        )
    return 0


def _cmd_comparisons(args) -> int:
    comp = Comparisons(Jobs(args.results_dir))
    items = comp.list()[: args.limit]
    if args.json:
        print(json.dumps({"comparisons": items}, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    if not items:
        print("暂无多轮对照记录。")
        return 0
    for c in items:
        done = sum(1 for m in c.get("members", []) if m.get("status") == "completed")
        total = len(c.get("members", []))
        print(f"{c.get('comparison_id')} | status={c.get('status')} | completed={done}/{total}")
    return 0


def _cmd_show(args) -> int:
    jobs = Jobs(args.results_dir)
    if args.run_id:
        folder = jobs.resolve(args.run_id)
        record = load_run_decision_record(folder)
        if record is None:
            raise ValueError(f"Run {args.run_id} has no decision record")
        report_path = folder / "report.md"
        text = format_decision_text(record)
        if report_path.is_file():
            text += f"\n报告文件: {report_path}"
        _emit(record, text, args.json)
        return 0
    if args.comparison_id:
        comp = Comparisons(jobs)
        folder = comp.resolve(args.comparison_id)
        record = load_comparison_decision_record(folder)
        if record is None:
            raise ValueError(f"Comparison {args.comparison_id} has no decision record yet")
        report_path = folder / "report.md"
        text = format_decision_text(record)
        if report_path.is_file():
            text += f"\n报告文件: {report_path}"
        _emit(record, text, args.json)
        return 0
    rec = get_recommendation(jobs, args.recommendation_id)
    record = rec["decision_record"]
    _emit(rec, format_decision_text(record), args.json)
    return 0


def _cmd_evaluate(args) -> int:
    jobs = Jobs(args.results_dir)
    folder = jobs.resolve(args.run_id)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    snapshots = [row for row in load_jsonl(folder / "snapshots.jsonl") if isinstance(row, dict) and not row.get("_invalid_line")]
    if not snapshots:
        raise ValueError(f"Run {args.run_id} has no sampled snapshots to evaluate")
    snapshot = snapshots[-1]
    cfg = manifest["config"]
    current_config = {
        "policy": cfg["policy"],
        "gpu_policy": cfg.get("gpu_policy", "gpu_lru"),
        "gpu_kv_blocks": cfg["gpu_kv_blocks"],
        "cpu_kv_blocks": cfg["cpu_kv_blocks"],
    }
    diag_path = folder / "bottleneck_diagnosis.json"
    diagnosis = None
    if not args.no_diagnosis and diag_path.is_file():
        diagnosis = json.loads(diag_path.read_text(encoding="utf-8"))
    req = StrategyRequest(
        interface_version="1.0",
        snapshot=snapshot,
        current_config=current_config,
        candidate_cpu_kv_blocks=args.candidate_cpu_kv_blocks,
        diagnosis=diagnosis,
    )
    advice = evaluate_strategy(req)
    saved = register_recommendation(jobs, advice, snapshot, current_config=current_config, diagnosis=diagnosis)
    rec_full = get_recommendation(jobs, saved["recommendation_id"])
    text = format_decision_text(rec_full["decision_record"])
    _emit({"advice": saved, "decision_record": rec_full["decision_record"]}, text, args.json)
    return 0


def _cmd_analyze(args) -> int:
    jobs = Jobs(args.results_dir)
    folder = jobs.resolve(args.run_id)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") == "running":
        raise RuntimeError("Stop or finish the experiment before offline analysis")
    profile = json.loads(args.monitoring_profile.read_text(encoding="utf-8")) if args.monitoring_profile else None
    result = analyze(folder, profile)
    record = result["decision_record"]
    _emit(record, format_decision_text(record) + f"\n报告文件: {folder / 'report.md'}", args.json)
    return 0


def _cmd_run(args) -> int:
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object")
    jobs = Jobs(args.results_dir)
    recommendation = resolve_recommendation(jobs, args.recommendation_id, config) if args.recommendation_id else None
    out, manifest = create_run(config, args.results_dir, origin="cli", recommendation=recommendation)
    code = execute(out, validate_config(manifest["config"]))
    record = load_run_decision_record(out)
    if args.json:
        print(json.dumps({"run_id": manifest["run_id"], "result_dir": str(out), "exit_code": code, "decision_record": record}, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(f"run_id: {manifest['run_id']} | result_dir: {out}")
        if record:
            print(format_decision_text(record))
        print(f"报告文件: {out / 'report.md'}")
    return code


def _cmd_compare(args) -> int:
    jobs = Jobs(args.results_dir)
    comp = Comparisons(jobs)
    if args.comparison_id:
        folder = comp.resolve(args.comparison_id)
        record = load_comparison_decision_record(folder)
        if record is None:
            raise ValueError(f"Comparison {args.comparison_id} has no summary/decision yet")
        _emit(record, format_decision_text(record) + f"\n报告文件: {folder / 'report.md'}", args.json)
        return 0
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Comparison configuration must be a JSON object")
    manifest = comp.start(config)
    cid = manifest["comparison_id"]
    try:
        if comp.thread is not None:
            comp.thread.join()
    except KeyboardInterrupt:
        try:
            comp.stop(cid)
        except ValueError:
            pass
        if comp.thread is not None:
            comp.thread.join(timeout=45)
            if comp.thread.is_alive():
                jobs.close(timeout=5)
    folder = comp.resolve(cid)
    record = load_comparison_decision_record(folder)
    data = comp.get(cid)
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(f"comparison_id: {cid} | status: {data['manifest']['status']}")
        if record:
            print(format_decision_text(record))
        print(f"报告文件: {folder / 'report.md'}")
    return 0 if data["manifest"]["status"] == "completed" else 2


def _cmd_serve(args) -> int:
    from tools.serve_platform import serve
    serve(host=args.host, port=args.port, results_dir=args.results_dir)
    return 0


def _add_common(subparser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    subparser.add_argument("--results-dir", type=Path, default=argparse.SUPPRESS, help="实验结果根目录")
    subparser.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="输出结构化 JSON")
    return subparser


def positive_limit(value):
    limit = int(value)
    if limit < 1:
        raise argparse.ArgumentTypeError("--limit must be positive")
    return limit


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TraceKV 统一 CLI：操作实验、策略评估、多轮对照与统一决策报告")
    parser.add_argument("--results-dir", type=Path, default=results_root(), help="实验结果根目录")
    parser.add_argument("--json", action="store_true", help="输出结构化 JSON")
    sub = parser.add_subparsers(dest="command", required=True)
    report = _add_common(sub.add_parser("report", help="离线重建报告"))
    report_arguments(report)
    report.set_defaults(func=report_command)
    optimization_arguments(_add_common(sub.add_parser("optimize", help="启动、暂停、恢复、取消或查看优化任务")))

    p_runs = _add_common(sub.add_parser("runs", help="列出历史运行记录"))
    p_runs.add_argument("--status", default=None, help="按状态筛选 (running/completed/failed/interrupted/orphaned)")
    p_runs.add_argument("--limit", type=positive_limit, default=20)
    p_runs.set_defaults(func=_cmd_runs)

    p_cmps = _add_common(sub.add_parser("comparisons", help="列出多轮对照批次"))
    p_cmps.add_argument("--limit", type=positive_limit, default=20)
    p_cmps.set_defaults(func=_cmd_comparisons)

    p_show = _add_common(sub.add_parser("show", help="读取统一决策记录与报告摘要"))
    target = p_show.add_mutually_exclusive_group(required=True)
    target.add_argument("--run-id", help="实验 run_id")
    target.add_argument("--comparison-id", help="多轮对照 comparison_id")
    target.add_argument("--recommendation-id", help="策略建议 recommendation_id")
    p_show.set_defaults(func=_cmd_show)

    p_eval = _add_common(sub.add_parser("evaluate", help="基于已保存实验评估下一轮策略并生成决策预览"))
    p_eval.add_argument("--run-id", required=True, help="来源实验 run_id")
    p_eval.add_argument("--candidate-cpu-kv-blocks", type=int, default=72)
    p_eval.add_argument("--no-diagnosis", action="store_true", help="不附加本地 bottleneck_diagnosis.json")
    p_eval.set_defaults(func=_cmd_evaluate)

    p_analyze = _add_common(sub.add_parser("analyze", help="离线重算实验分析、决策记录与报告"))
    p_analyze.add_argument("--run-id", required=True, help="实验 run_id")
    p_analyze.add_argument("--monitoring-profile", type=Path, default=None, help="可选 KV 监测配置 JSON")
    p_analyze.set_defaults(func=_cmd_analyze)

    p_run = _add_common(sub.add_parser("run", help="执行单次实验并输出统一决策记录"))
    p_run.add_argument("--config", type=Path, required=True, help="实验配置 JSON")
    p_run.add_argument("--recommendation-id", default=None, help="关联的策略建议 ID")
    p_run.set_defaults(func=_cmd_run)

    p_cmp = _add_common(sub.add_parser("compare", help="执行或查看多轮随机对照"))
    cmp_target = p_cmp.add_mutually_exclusive_group(required=True)
    cmp_target.add_argument("--config", type=Path, help="多轮对照配置 JSON")
    cmp_target.add_argument("--comparison-id", help="查看已有对照 ID")
    p_cmp.set_defaults(func=_cmd_compare)

    p_serve = _add_common(sub.add_parser("serve", help="启动 Web 平台后端"))
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8010)
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyError as exc:
        print(f"Error: 结果记录缺少字段 {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
