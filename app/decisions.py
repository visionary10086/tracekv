"""Unified strategy decision record shared across CLI, Web backend, and reports."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Any

from contracts.platform import DecisionRecord
from contracts.cache import CPU_POLICIES
from contracts.schema import utc_now
from policy.interface import STRATEGIES
from policy.optimization import repeated_contention
from policy.acceptance import GUARD_REASONS, output_problem
from app.monitor_data import metadata
from tools.validation_workloads import workload_category

STRATEGY_NAMES = {item["id"]: item["name"] for item in STRATEGIES}

CONFIG_FIELDS = (
    ("policy", "缓存策略"),
    ("gpu_policy", "GPU 淘汰算法"),
    ("gpu_kv_blocks", "GPU KV 块预算"),
    ("cpu_kv_blocks", "CPU KV 块预算"),
    ("trace_profile", "采集档位"),
    ("requests", "正式请求数"),
    ("concurrency", "并发数"),
    ("warmup", "预热请求数"),
    ("max_tokens", "最大生成 token"),
    ("seed", "随机种子"),
    ("batch_invariant", "确定性推理"),
    ("disable_thinking", "关闭 Qwen3 思考"),
    ("slo_ttft_ms", "TTFT SLO (ms)"),
    ("slo_e2e_ms", "E2E SLO (ms)"),
    ("slo_tpot_ms", "TPOT 估计 SLO (ms)"),
)

RUN_METRIC_SPECS = (
    ("client_ttft_ms_p95", "TTFT P95", "ms", "lower"),
    ("client_e2e_ms_p95", "E2E P95", "ms", "lower"),
    ("client_tpot_estimate_ms_p95", "客户端 TPOT 估计 P95", "ms", "lower"),
    ("successful_output_tokens_per_second", "输出吞吐", "token/s", "higher"),
    ("slo_goodput_requests_per_second", "SLO 达标吞吐", "req/s", "higher"),
    ("prefix_hit_ratio", "本地前缀命中率", "ratio", "higher"),
    ("total_hit_ratio", "总前缀命中率", "ratio", "higher"),
)

def strategy_display_name(strategy_id: str | None) -> str:
    if not strategy_id:
        return "未知策略"
    return STRATEGY_NAMES.get(strategy_id, strategy_id)


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    if val != val or val in (float("inf"), float("-inf")):
        return None
    return val


def _read_json(path: Path, *, cached=False) -> dict[str, Any] | None:
    try:
        data = metadata(path) if cached else json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _write_json(path: Path, value: dict[str, Any]) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temp = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as handle:
            temp = Path(handle.name)
            handle.write(payload)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def extract_effective_params(config: dict[str, Any] | None) -> dict[str, Any]:
    cfg = config or {}
    params = {field: cfg.get(field) for field, _ in CONFIG_FIELDS if field in cfg}
    if cfg.get("backend") == "llama_cpp":
        for field in ("gpu_policy", "gpu_kv_blocks", "cpu_kv_blocks", "batch_invariant"):
            params.pop(field, None)
        params.update(backend="llama_cpp", max_model_len=cfg.get("max_model_len"))
    return params


def build_config_diff(
    baseline_config: dict[str, Any] | None,
    current_config: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    if not baseline_config or not current_config:
        return []
    diffs = []
    for field, label in CONFIG_FIELDS:
        if field not in baseline_config and field not in current_config:
            continue
        default = {"gpu_policy": "gpu_lru", "disable_thinking": False}.get(field)
        before = baseline_config.get(field, default)
        after = current_config.get(field, default)
        diffs.append({
            "field": field,
            "label": label,
            "baseline": before,
            "current": after,
            "changed": before != after,
        })
    return diffs


def _extract_run_metrics(summary: dict[str, Any] | None, monitoring: dict[str, Any] | None) -> dict[str, float | None]:
    summary = summary or {}
    mon_metrics = (monitoring or {}).get("metrics") or {}
    slo = summary.get("slo") or {}
    return {
        "client_ttft_ms_p95": _finite_number(summary.get("client_ttft_ms_p95")),
        "client_e2e_ms_p95": _finite_number(summary.get("client_e2e_ms_p95")),
        "client_tpot_estimate_ms_p95": _finite_number(summary.get("client_tpot_estimate_ms_p95")),
        "successful_output_tokens_per_second": _finite_number(summary.get("successful_output_tokens_per_second")),
        "slo_goodput_requests_per_second": _finite_number(slo.get("goodput_requests_per_second")),
        "prefix_hit_ratio": _finite_number((mon_metrics.get("prefix_hit_ratio") or {}).get("value")),
        "total_hit_ratio": _finite_number((mon_metrics.get("total_hit_ratio") or {}).get("value")),
    }


def relative_change_pct(baseline: Any, current: Any, digits: int | None = None) -> float | None:
    """Compute signed percentage change from a non-zero finite baseline."""
    base = _finite_number(baseline)
    curr = _finite_number(current)
    if base in (None, 0.0) or curr is None:
        return None
    pct = (curr - base) / base * 100.0
    return round(pct, digits) if digits is not None else pct


def build_metric_changes(
    baseline_metrics: dict[str, float | None] | None,
    current_metrics: dict[str, float | None] | None,
    scope: str = "run",
) -> list[dict[str, Any]]:
    baseline_metrics = baseline_metrics or {}
    current_metrics = current_metrics or {}
    items = []
    for metric, label, unit, direction in RUN_METRIC_SPECS:
        base = _finite_number(baseline_metrics.get(metric))
        curr = _finite_number(current_metrics.get(metric))
        delta = round(curr - base, 4) if base is not None and curr is not None else None
        rel = relative_change_pct(base, curr, digits=2)
        items.append({
            "metric": metric,
            "label": label,
            "unit": unit,
            "baseline": base,
            "current": curr,
            "delta": delta,
            "relative_change_pct": rel,
            "better_direction": direction,
            "scope": scope,
        })
    return items


def build_advice_decision_record(
    advice: dict[str, Any],
    current_config: dict[str, Any],
    snapshot: dict[str, Any] | None = None,
    diagnosis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    patch = advice.get("config_patch") or {}
    strategy_id = advice.get("strategy_id") or patch.get("policy") or current_config.get("policy") or "gpu_only"
    run_id = advice.get("run_id") or (snapshot or {}).get("run_id") or "unknown"
    reason = advice.get("reason") or "已生成下一轮候选配置。"
    merged_next = dict(current_config, **patch)
    changed = [d for d in build_config_diff(current_config, merged_next) if d["changed"]]
    diag_bottleneck = (diagnosis or {}).get("primary_bottleneck")
    defer_cpu = repeated_contention(diagnosis) and not changed
    if defer_cpu:
        decision_code, label, next_action = "defer_for_cpu_contention", "先做 CPU 竞争对照，暂缓调整缓存", "compare_cpu_contention"
    elif changed:
        decision_code = "propose_candidate_policy"
        target = patch["gpu_policy"] if any(d["field"] == "gpu_policy" for d in changed) else strategy_id
        label = f"建议下一轮试验 {strategy_display_name(target)}"
        next_action = f"compare_{target}"
    else:
        decision_code, label, next_action = "keep_baseline", "保留当前策略配置", "observe"

    snap_kv = (snapshot or {}).get("kv") or {}
    snap_sys = (snapshot or {}).get("system") or {}
    current_metrics = {
        "prefix_hit_ratio": _finite_number(snap_kv.get("prefix_hit_ratio")),
    }
    window_metrics = advice.get("evidence", {}).get("metrics")
    if window_metrics:
        current_metrics = {name: metric["value"] for name, metric in window_metrics.items()}
    record = {
        "schema_version": "1.0",
        "record_kind": "advice_preview",
        "record_id": advice.get("recommendation_id") or run_id,
        "run_id": run_id,
        "comparison_id": None,
        "recommendation_id": advice.get("recommendation_id"),
        "created_at_utc": advice.get("created_at_utc") or utc_now(),
        "strategy_id": strategy_id,
        "strategy_name": strategy_display_name(strategy_id),
        "effective_params": extract_effective_params(merged_next),
        "candidate_reasons": {
            "summary": reason,
            "reason_codes": list(advice.get("reason_codes", [])),
            "evidence": dict(advice.get("evidence", {}), snapshot_mem_available_mb=snap_sys.get("mem_available_mb")),
            "bottleneck_hypothesis": diag_bottleneck,
            "limitations": list(advice.get("limitations", [])),
            "source_run_id": run_id,
            "source_run_verified": bool(advice.get("source_run_verified", False)),
        },
        "config_diff": build_config_diff(current_config, merged_next),
        "next_config_diff": [],
        "metric_changes": build_metric_changes({}, current_metrics, scope="window" if window_metrics else "snapshot"),
        "final_decision": {
            "decision": decision_code,
            "label": label,
            "summary": reason,
            "next_action": next_action,
            "apply_mode": "next_run",
            "recommended_next_config": dict(patch),
            "requires_comparison": True,
            "causality_established": False,
            "comparability_ok": None,
            "reasons": list(advice.get("reason_codes", [])),
        },
    }
    return DecisionRecord.model_validate(record).model_dump()


def build_run_decision_record(
    out: Path | str,
    manifest: dict[str, Any],
    summary: dict[str, Any] | None = None,
    diagnosis: dict[str, Any] | None = None,
    monitoring: dict[str, Any] | None = None,
    assessment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out_dir = Path(out)
    cfg = manifest.get("config") or {}
    rec = manifest.get("recommendation")
    rec_advice = (rec or {}).get("advice") or {}
    source_meta = (rec or {}).get("source") or {}
    source_run_id = (assessment or {}).get("source_run_id") or source_meta.get("run_id")

    baseline_cfg = source_meta.get("config")
    baseline_summary = None
    baseline_monitoring = None
    if source_run_id:
        source_dir = out_dir.parent / source_run_id
        if baseline_cfg is None:
            old_manifest = _read_json(source_dir / "manifest.json", cached=True)
            baseline_cfg = (old_manifest or {}).get("config")
        baseline_summary = _read_json(source_dir / "request_summary.json", cached=True)
        baseline_monitoring = _read_json(source_dir / "kv_monitoring.json", cached=True)

    current_metrics = _extract_run_metrics(summary, monitoring)
    baseline_metrics = _extract_run_metrics(baseline_summary, baseline_monitoring) if (baseline_summary or baseline_monitoring) else None
    metric_changes = build_metric_changes(baseline_metrics, current_metrics, scope="run")

    next_det = (monitoring or {}).get("next_detection") or {}
    next_cfg = next_det.get("config")
    next_patch = next_det.get("cache_config_patch") or {}
    triggered_rules = list(next_det.get("triggered_rules") or [])
    mon_checks = list(next_det.get("checks") or [])
    diag_primary = (diagnosis or {}).get("primary_bottleneck")
    diag_summary = (diagnosis or {}).get("summary")

    reasons_parts = []
    if rec_advice.get("reason"):
        reasons_parts.append(rec_advice["reason"])
    if mon_checks:
        reasons_parts.extend(mon_checks)
    if diag_summary and diag_primary not in (None, "NO_RULE_TRIGGERED"):
        reasons_parts.append(f"诊断提示[{diag_primary}]：{diag_summary}")
    if not reasons_parts:
        reasons_parts.append("已保存本轮配置与观测记录；单轮实验不建立因果归因。")

    reason_codes = list(rec_advice.get("reason_codes") or [])
    for rule_id in triggered_rules:
        code = f"RULE_{rule_id.upper()}"
        if code not in reason_codes:
            reason_codes.append(code)
    if diag_primary and diag_primary not in ("NO_RULE_TRIGGERED", "INSUFFICIENT_DATA"):
        if diag_primary not in reason_codes:
            reason_codes.append(diag_primary)

    strategy_id = cfg.get("policy") or "gpu_only"
    next_policy = (next_cfg or {}).get("policy")
    next_patch_changed = any(d["changed"] for d in build_config_diff(cfg, next_cfg)) if next_cfg else False

    status = manifest.get("status")
    comparability_ok = (assessment or {}).get("comparable_configuration") if assessment else None
    outputs = (summary or {}).get("output_completeness")
    problem = output_problem(outputs, cfg.get("requests")) if outputs is not None else None

    if status != "completed":
        decision_code = "run_incomplete"
        decision_label = "实验未完成，暂不作出策略结论"
        decision_summary = f"当前实验状态为 {status or 'unknown'}，保留配置与已采样本供排查。"
        next_action = "inspect_failure"
        apply_mode = "none"
    elif ((manifest.get("sources", {}).get("sched") or {}).get("quality") or {}).get("status") == "degraded":
        decision_code = "insufficient_data"
        decision_label = "eBPF 采集证据不足，保留当前配置"
        decision_summary = "请检查各探针计数与解析错误，补齐同一配置的采集记录后再比较策略。"
        next_action = "inspect_telemetry"
        apply_mode = "none"
    elif problem:
        decision_code = "insufficient_data"
        decision_label = "回答校验未通过，暂缓调整策略"
        decision_summary = GUARD_REASONS[problem]
        reason_codes.append(problem)
        next_action = "inspect_mismatch"
        apply_mode = "none"
    elif assessment:
        assess_status = assessment.get("status")
        if assess_status == "incomparable_configuration":
            decision_code = "incomparable"
            decision_label = "配置或环境不一致，暂不可比"
            decision_summary = "来源基线与当前运行在负载、模型权重、预算或 Git 状态上存在差异，不能比较策略收益。"
            next_action = "rerun_comparable_baseline"
        elif assess_status == "paired_observation_requires_repeats":
            decision_code = "requires_repeated_comparison"
            decision_label = "单轮成对已记录，需多轮对照验证"
            decision_summary = assessment.get("reason") or "已完成单轮成对记录，需启动随机多轮对照后再作最终采纳决定。"
            next_action = "run_comparison"
        else:
            decision_code = "insufficient_data"
            decision_label = "样本不足，需多轮对照验证"
            decision_summary = assessment.get("reason") or "单次短负载不能证明策略收益，需多轮随机对照。"
            next_action = "run_comparison"
        apply_mode = "next_run"
    elif repeated_contention(diagnosis):
        decision_code = "defer_for_cpu_contention"
        decision_label = "先做 CPU 竞争对照，暂缓调整缓存"
        decision_summary = "多个慢请求的首段等待与内核等待实际重叠，建议控制并发复测。时间重叠不能证明因果。"
        next_action = "compare_cpu_contention"
        apply_mode = "next_run"
    elif next_patch and next_patch_changed:
        target_name = strategy_display_name(next_policy)
        decision_code = f"propose_{next_policy}" if next_policy else "propose_next_run"
        decision_label = f"建议下一轮对照 {target_name}"
        decision_summary = "监测规则已触发候选调整：" + ("；".join(mon_checks) if mon_checks else f"建议试验 {target_name}。")
        next_action = f"compare_{next_policy}" if next_policy else "run_comparison"
        apply_mode = "next_run"
    else:
        slo = (summary or {}).get("slo") or {}
        if slo.get("configured") and (slo.get("violation") or 0) > 0:
            decision_code = "single_run_slo_violation"
            decision_label = "SLO 越限，需调整配置"
            decision_summary = (
                f"本次实验存在 {slo['violation']} / {slo.get('planned_requests', slo['violation'])} "
                f"条请求超出 SLO 阈值（达标 {slo.get('passed', 0)} 条），建议调整并发度或缓存配置后复测。"
            )
            next_action = "tune_for_slo"
            apply_mode = "next_run"
        else:
            decision_code = "single_run_observed"
            decision_label = "单次观测完成（未进行策略对照）"
            decision_summary = "已完成单次实验指标与资源观测，未触发告警规则；单次实验不包含策略对照，如需判断最优策略请启动自动优化或固定对照。"
            next_action = "observe"
            apply_mode = "next_run"

    limitations = list((monitoring or {}).get("limitations") or [])
    if not limitations:
        limitations = [
            "单次运行结果不建立因果关系，策略收益结论需要固定预算与负载下的多轮随机对照。",
        ]

    run_id_val = manifest.get("run_id") or out_dir.name
    record = {
        "schema_version": "1.0",
        "record_kind": "run",
        "record_id": run_id_val,
        "run_id": run_id_val,
        "comparison_id": manifest.get("comparison_id"),
        "recommendation_id": (rec or {}).get("recommendation_id"),
        "created_at_utc": manifest.get("finished_at_utc") or manifest.get("created_at_utc") or utc_now(),
        "strategy_id": strategy_id,
        "strategy_name": strategy_display_name(strategy_id),
        "effective_params": extract_effective_params(cfg),
        "candidate_reasons": {
            "summary": " ".join(reasons_parts),
            "reason_codes": reason_codes,
            "triggered_rules": triggered_rules,
            "checks": mon_checks,
            "bottleneck_hypothesis": diag_primary,
            "bottleneck_summary": diag_summary,
            "evidence": rec_advice.get("evidence") or {
                "source_coverage": (diagnosis or {}).get("source_coverage"),
                "metrics_summary": (diagnosis or {}).get("metrics_summary"),
            },
            "limitations": limitations,
            "source_run_id": source_run_id,
            "source_run_verified": bool(source_meta) if rec else None,
        },
        "config_diff": build_config_diff(baseline_cfg, cfg),
        "next_config_diff": build_config_diff(cfg, next_cfg) if next_cfg else [],
        "metric_changes": metric_changes,
        "final_decision": {
            "decision": decision_code,
            "label": decision_label,
            "summary": decision_summary,
            "next_action": next_action,
            "apply_mode": apply_mode,
            "recommended_next_config": next_patch if decision_code.startswith("propose_") else None,
            "requires_comparison": True,
            "causality_established": False,
            "comparability_ok": comparability_ok,
            "reasons": reason_codes,
        },
    }
    return DecisionRecord.model_validate(record).model_dump()


def _load_manual_decisions(
    summary: dict[str, Any] | None = None,
    folder: Path | str | None = None,
) -> dict[str, dict[str, Any]]:
    decisions: dict[str, dict[str, Any]] = {}
    raw = (summary or {}).get("manual_decisions")
    if isinstance(raw, dict):
        for profile, item in raw.items():
            if isinstance(item, dict):
                decisions[str(profile)] = dict(item)
    if folder is not None:
        comp_dir = Path(folder)
        if comp_dir.is_dir():
            for path in sorted(comp_dir.glob("decision-*.json")):
                if path.is_symlink() or not path.is_file():
                    continue
                profile = path.stem.removeprefix("decision-")
                if not profile or profile in decisions:
                    continue
                data = _read_json(path)
                if isinstance(data, dict):
                    decisions[profile] = data
    return decisions


def build_comparison_decision_record(
    manifest: dict[str, Any],
    summary: dict[str, Any],
    folder: Path | str | None = None,
) -> dict[str, Any]:
    cfg = manifest.get("config") or {}
    base_cfg = cfg.get("base_config") or {}
    cells = summary.get("cells") or {}
    policies = cfg.get("policies") or sorted({c.get("policy") for c in cells.values() if c.get("policy")})
    cpu_policies = [policy for policy in policies if policy in CPU_POLICIES]
    eligible = [(key, cell) for key, cell in cells.items()
                if cell.get("policy") in cpu_policies and cell.get("comparison_result") == "observed_improvement"
                and cell.get("output_consistency") is True]
    best_entry = max(eligible, key=lambda item: item[1].get("e2e_p95_improvement_pct") or 0, default=None)
    candidate_policy = (best_entry[1]["policy"] if best_entry else
                        cpu_policies[0] if cpu_policies else "gpu_only")

    baseline_eff = dict(base_cfg, policy="gpu_only", cpu_kv_blocks=0)
    candidate_eff = dict(
        base_cfg,
        policy=candidate_policy,
        cpu_kv_blocks=cfg.get("cpu_kv_blocks", 72) if candidate_policy in CPU_POLICIES else 0,
    )

    candidate_cells = [
        (key, cell) for key, cell in cells.items() if cell.get("policy") == candidate_policy
    ]
    preferred_key = f"{candidate_policy}/sampling"
    primary_entry = next(
        ((key, cell) for key, cell in candidate_cells if key == preferred_key),
        candidate_cells[0] if candidate_cells else (None, None),
    )
    primary_key, primary_cell = best_entry or primary_entry

    metric_changes: list[dict[str, Any]] = []
    for key, cell in candidate_cells:
        profile = cell.get("trace_profile", "sampling")
        baseline_cell = cells.get(f"gpu_only/{profile}")
        b_stats = (baseline_cell or {}).get("descriptive_statistics") or {}
        c_stats = cell.get("descriptive_statistics") or {}
        b_metrics = {
            metric: (b_stats.get(metric) or {}).get("mean")
            for metric, _, _, _ in RUN_METRIC_SPECS[:4]
        }
        b_metrics["slo_goodput_requests_per_second"] = (baseline_cell or {}).get("slo_goodput_mean")
        c_metrics = {
            metric: (c_stats.get(metric) or {}).get("mean")
            for metric, _, _, _ in RUN_METRIC_SPECS[:4]
        }
        c_metrics["slo_goodput_requests_per_second"] = cell.get("slo_goodput_mean")
        for row in build_metric_changes(b_metrics, c_metrics, scope=key):
            if row["baseline"] is not None or row["current"] is not None:
                metric_changes.append(row)

    if not metric_changes:
        metric_changes = build_metric_changes({}, {}, scope="comparison")

    identity_checks = summary.get("identity_checks") or {}
    comparability_ok = bool(identity_checks) and all(v.get("consistent") for v in identity_checks.values())
    status = manifest.get("status")
    result_code = (primary_cell or {}).get("comparison_result") or ("in_progress" if status == "running" else "insufficient_data")

    decision_map = {
        "observed_improvement": ("adopt_candidate", "观察到改善，可作为下一轮候选配置", "adopt_candidate"),
        "observed_regression": ("reject_candidate", "观察到性能退化，保留基线配置", "keep_baseline"),
        "no_clear_gain": ("no_clear_gain", "未见明确收益，建议保留基线", "keep_baseline"),
        "output_mismatch": ("output_mismatch", "输出不一致，拒绝候选策略", "inspect_mismatch"),
        "incomparable_or_unverified_identity": ("incomparable", "身份或代码状态不一致，暂不可比", "rerun_comparable_baseline"),
        "telemetry_degraded": ("telemetry_degraded", "请求与输出均有效，因 eBPF 遥测存在轻微丢事件暂不自动采纳", "inspect_telemetry_quality"),
        "insufficient_data": ("insufficient_data", "样本量或完成轮次不足，暂不下结论", "run_comparison"),
        "baseline": ("baseline_only", "仅含基线组，无可对比候选策略", "run_comparison"),
        "in_progress": ("in_progress", "多轮对照执行中", "wait_completion"),
    }
    if status in ("running", "external_running"):
        decision_code, decision_label, next_action = decision_map["in_progress"]
    else:
        decision_code, decision_label, next_action = decision_map.get(
            result_code,
            ("insufficient_data", "样本或条件不足，暂不下结论", "run_comparison"),
        )

    eval_rule = summary.get("evaluation_rule") or {}
    cell_summaries = {
        key: {
            "comparison_result": cell.get("comparison_result"),
            "comparison_reason": cell.get("comparison_reason"),
            "completed": cell.get("completed"),
            "failed_or_interrupted": cell.get("failed_or_interrupted"),
            "successful_requests": cell.get("successful_requests"),
            "e2e_p95_improvement_pct": cell.get("e2e_p95_improvement_pct"),
            "output_consistency": cell.get("output_consistency"),
        }
        for key, cell in cells.items()
    }
    decision_summary = (
        f"主观察组 {primary_key or candidate_policy} 评价结论为 {result_code}；"
        f"判定规则：每组至少 {eval_rule.get('minimum_completed_rounds', 3)} 轮、"
        f"每轮至少 {eval_rule.get('minimum_successful_requests_per_round', 100)} 次成功请求，"
        f"E2E P95 均值相对变化阈值 {cfg.get('effect_threshold_pct', 5)}%。"
    )

    guard = GUARD_REASONS.get((primary_cell or {}).get("comparison_reason"))
    if guard and status == "completed":
        decision_label = guard
        decision_summary = guard + "。" + decision_summary
    comp_id_val = manifest.get("comparison_id") or "comparison"
    record = {
        "schema_version": "1.0",
        "record_kind": "comparison",
        "record_id": comp_id_val,
        "run_id": None,
        "comparison_id": comp_id_val,
        "recommendation_id": None,
        "created_at_utc": manifest.get("finished_at_utc") or manifest.get("created_at_utc") or utc_now(),
        "strategy_id": candidate_policy,
        "strategy_name": strategy_display_name(candidate_policy),
        "effective_params": {
            "policies": policies,
            "trace_profiles": cfg.get("trace_profiles"),
            "repetitions": cfg.get("repetitions"),
            "cpu_kv_blocks": cfg.get("cpu_kv_blocks"),
            "order_seed": cfg.get("order_seed"),
            "effect_threshold_pct": cfg.get("effect_threshold_pct"),
            **extract_effective_params(base_cfg),
        },
        "candidate_reasons": {
            "summary": decision_summary,
            "reason_codes": [result_code.upper()],
            "evaluation_rule": eval_rule,
            "cells": cell_summaries,
            "identity_checks": identity_checks,
            "limitations": list(summary.get("limitations") or []),
        },
        "config_diff": build_config_diff(baseline_eff, candidate_eff),
        "next_config_diff": [],
        "metric_changes": metric_changes,
        "final_decision": {
            "decision": decision_code,
            "label": decision_label,
            "summary": decision_summary,
            "next_action": next_action,
            "apply_mode": "next_run",
            "recommended_next_config": {
                "policy": candidate_policy if decision_code == "adopt_candidate" else "gpu_only",
                "gpu_policy": base_cfg.get("gpu_policy", "gpu_lru"),
                "gpu_kv_blocks": base_cfg.get("gpu_kv_blocks"),
                "cpu_kv_blocks": cfg.get("cpu_kv_blocks", 72) if decision_code == "adopt_candidate" else 0,
            } if base_cfg.get("gpu_kv_blocks") is not None else None,
            "requires_comparison": True,
            "causality_established": False,
            "comparability_ok": comparability_ok,
            "reasons": [result_code.upper()],
        },
    }
    validated = DecisionRecord.model_validate(record).model_dump()
    validated["manual_decisions"] = _load_manual_decisions(summary, folder)
    return validated


def write_decision_record(folder: Path | str, record: dict[str, Any]) -> Path:
    manual_decisions = record.get("manual_decisions") if isinstance(record, dict) else None
    core = {k: v for k, v in record.items() if k != "manual_decisions"} if isinstance(record, dict) else record
    validated = DecisionRecord.model_validate(core).model_dump()
    if manual_decisions is not None:
        validated["manual_decisions"] = manual_decisions
    target = Path(folder) / "decision_record.json"
    _write_json(target, validated)
    return target


def load_run_decision_record(
    folder: Path | str,
    *,
    manifest: dict[str, Any] | None = None,
    analysis: dict[str, Any] | None = None,
    summary: dict[str, Any] | None = None,
    diagnosis: dict[str, Any] | None = None,
    monitoring: dict[str, Any] | None = None,
    cached: bool = False,
) -> dict[str, Any] | None:
    out = Path(folder)
    saved = _read_json(out / "decision_record.json", cached=cached)
    if saved is not None:
        return saved
    if manifest is None:
        manifest = _read_json(out / "manifest.json", cached=cached)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("config"), dict):
        return None
    if analysis is None:
        analysis = _read_json(out / "analysis.json", cached=cached) or {}
    if summary is None:
        summary = _read_json(out / "request_summary.json", cached=cached) or analysis.get("summary")
    if diagnosis is None:
        diagnosis = _read_json(out / "bottleneck_diagnosis.json", cached=cached) or analysis.get("diagnosis")
    if monitoring is None:
        monitoring = _read_json(out / "kv_monitoring.json", cached=cached) or analysis.get("kv_monitoring")
    assessment = analysis.get("recommendation_assessment")
    return build_run_decision_record(out, manifest, summary, diagnosis, monitoring, assessment)


def load_comparison_decision_record(
    folder: Path | str,
    *,
    manifest: dict[str, Any] | None = None,
    summary: dict[str, Any] | None = None,
    cached: bool = False,
) -> dict[str, Any] | None:
    comp_dir = Path(folder)
    saved = _read_json(comp_dir / "decision_record.json", cached=cached)
    if saved is not None:
        result = dict(saved)
        merged = dict(result.get("manual_decisions") or {})
        for profile, item in _load_manual_decisions(summary, comp_dir).items():
            merged.setdefault(profile, item)
        result["manual_decisions"] = merged
        return result
    if manifest is None:
        manifest = _read_json(comp_dir / "manifest.json", cached=cached)
    if summary is None:
        summary = _read_json(comp_dir / "summary.json", cached=cached)
    if not isinstance(manifest, dict) or not isinstance(summary, dict):
        return None
    if not manifest.get("comparison_id"):
        manifest = dict(manifest, comparison_id=comp_dir.name)
    return build_comparison_decision_record(manifest, summary, folder=comp_dir)


def _fmt_val(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _select_diffs_and_metrics(record: dict[str, Any]) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    diffs = [row for row in record.get("config_diff") or [] if row.get("changed")]
    next_diffs = [row for row in record.get("next_config_diff") or [] if row.get("changed")]
    if diffs:
        diff_mode, active_diffs = "baseline_to_current", diffs
    elif next_diffs:
        diff_mode, active_diffs = "current_to_next", next_diffs
    else:
        diff_mode, active_diffs = "none", []
    metrics = [
        row for row in record.get("metric_changes") or []
        if row.get("baseline") is not None or row.get("current") is not None
    ]
    return diff_mode, active_diffs, metrics


def render_decision_markdown(record: dict[str, Any]) -> list[str]:
    decision = record.get("final_decision") or {}
    reasons = record.get("candidate_reasons") or {}
    eff = record.get("effective_params") or {}
    lines = [
        "",
        "## 统一策略决策记录（CLI / Web / 报告同源）",
        "",
        f"- 策略名称: {record.get('strategy_name')} (`{record.get('strategy_id')}`)",
        f"- 最终决定: {decision.get('label')} (`{decision.get('decision')}`)",
        f"- 决定说明: {decision.get('summary')}",
        f"- 下一步动作: `{decision.get('next_action')}`（apply_mode=`{decision.get('apply_mode')}`）",
        f"- 生效参数: `{json.dumps(eff, ensure_ascii=False)}`",
        f"- 候选理由: {reasons.get('summary') or '—'}",
        f"- 依据文件: decision_record.json",
    ]
    if reasons.get("reason_codes"):
        lines.append("- 触发编码: " + ", ".join(reasons["reason_codes"]))

    diff_mode, active_diffs, metrics = _select_diffs_and_metrics(record)
    lines += ["", "### 配置差异", ""]
    if diff_mode == "baseline_to_current":
        lines += ["| 参数 | 基线/参考 | 当前生效 |", "| --- | --- | --- |"]
    elif diff_mode == "current_to_next":
        lines += ["| 参数 | 当前生效 | 下一轮候选 |", "| --- | --- | --- |"]
    if active_diffs:
        for row in active_diffs:
            lines.append(f"| {row['label']} (`{row['field']}`) | {_fmt_val(row.get('baseline'))} | {_fmt_val(row.get('current'))} |")
    else:
        lines.append("- 无配置差异（当前与参考/候选配置一致，或无来源基线）。")

    lines += ["", "### 指标变化", ""]
    if metrics:
        lines += ["| 范围 | 指标 | 基线 | 当前/候选 | 绝对变化 | 相对变化 % |", "| --- | --- | --- | --- | --- | --- |"]
        for row in metrics:
            rel = f"{row['relative_change_pct']:+.2f}%" if row.get("relative_change_pct") is not None else "—"
            delta = f"{row['delta']:+.4g}" if row.get("delta") is not None else "—"
            lines.append(
                f"| {row.get('scope', 'run')} | {row['label']} ({row['unit']}) | "
                f"{_fmt_val(row.get('baseline'))} | {_fmt_val(row.get('current'))} | {delta} | {rel} |"
            )
    else:
        lines.append("- 暂无可比较指标变化（缺失值保留为 null，不补零）。")
    return lines


def format_decision_text(record: dict[str, Any]) -> str:
    decision = record.get("final_decision") or {}
    reasons = record.get("candidate_reasons") or {}
    lines = [
        f"记录类型: {record.get('record_kind')} | 记录 ID: {record.get('record_id')}",
        f"策略名称: {record.get('strategy_name')} ({record.get('strategy_id')})",
        f"最终决定: {decision.get('label')} [{decision.get('decision')}] -> 下一步: {decision.get('next_action')}",
        f"决定说明: {decision.get('summary')}",
        f"生效参数: {json.dumps(record.get('effective_params') or {}, ensure_ascii=False)}",
        f"候选理由: {reasons.get('summary') or '—'}",
    ]
    if reasons.get("reason_codes"):
        lines.append("触发编码: " + ", ".join(reasons["reason_codes"]))
    diff_mode, active_diffs, metrics = _select_diffs_and_metrics(record)
    if diff_mode == "baseline_to_current":
        lines.append("配置差异(基线 -> 当前):")
    elif diff_mode == "current_to_next":
        lines.append("配置差异(当前 -> 下一轮候选):")
    if active_diffs:
        for row in active_diffs:
            lines.append(f"  - {row['label']} ({row['field']}): {_fmt_val(row.get('baseline'))} -> {_fmt_val(row.get('current'))}")
    else:
        lines.append("配置差异: 无差异")
    if metrics:
        lines.append("指标变化:")
        for row in metrics:
            rel = f" ({row['relative_change_pct']:+.2f}%)" if row.get("relative_change_pct") is not None else ""
            lines.append(
                f"  - [{row.get('scope', 'run')}] {row['label']} ({row['unit']}): "
                f"基线={_fmt_val(row.get('baseline'))}, 当前={_fmt_val(row.get('current'))}, "
                f"差值={_fmt_val(row.get('delta'))}{rel}"
            )
    else:
        lines.append("指标变化: 暂无可比较数值")
    return "\n".join(lines)


def _loop_eval_branch(decision_code: str) -> str:
    if decision_code in ("adopt_candidate", "provisional_adopt"):
        return "accept"
    if decision_code in ("keep_baseline", "keep", "no_clear_gain", "baseline_only",
                         "baseline_verified_best", "no_significant_gain",
                         "single_run_observed"):
        return "keep"
    if decision_code in ("reject_candidate", "output_mismatch", "single_run_slo_violation"):
        return "regression"
    if decision_code in ("insufficient_data", "insufficient_evidence_uncompared",
                         "incomparable", "requires_repeated_comparison",
                         "defer_for_cpu_contention", "telemetry_degraded"):
        return "insufficient_data"
    if decision_code in ("run_incomplete",):
        return "warning"
    return "pending"


def _issue(severity: str, source: str, title: str, detail: str, value: Any = None) -> dict[str, Any]:
    return {"severity": severity, "source": source, "title": title, "detail": detail, "value": value}


def _norm_channel_state(raw: str | None, *, enabled: bool, is_running: bool) -> str:
    if not enabled:
        return "off"
    s = str(raw or "").lower()
    if s in ("ok", "active", "ready"):
        return "running" if is_running else "ok"
    if s in ("running",):
        return "running"
    if s in ("failed", "error"):
        return "warning"
    if s == "warning":
        return "warning"
    if s == "unavailable":
        return "running" if is_running else "warning"
    if s in ("disabled", "off"):
        return "off"
    return "running" if is_running else "warning"


def _build_collect_channels(
    *,
    trace_profiles: list[str] | tuple[str, ...],
    sources: dict[str, Any] | None = None,
    telemetry: dict[str, Any] | None = None,
    is_running: bool = False,
) -> dict[str, dict[str, str]]:
    """Summarize per-channel collection status across eBPF, GPU NVML, host /proc, and vLLM metrics."""
    profiles = [str(p).lower() for p in (trace_profiles or ["sampling"]) if p]
    any_sampling = any(p in ("sampling", "ebpf") for p in profiles)
    ebpf_enabled = "ebpf" in profiles
    srcs = sources if isinstance(sources, dict) else {}
    ext_sources = (telemetry.get("sources") if isinstance(telemetry, dict) else None) or {}
    ext = (ext_sources.get("ebpf") if isinstance(ext_sources, dict) else None) or {}
    ext_ebpf = (ext.get("status") == "received" and (ext.get("event_count") or 0) > 0
                and ext.get("collector_statuses") == ["ok"] and not ext.get("errors"))

    raw_sched = srcs.get("sched")
    sched = raw_sched if isinstance(raw_sched, dict) else {}
    sched_raw = sched.get("status") if isinstance(raw_sched, dict) else (raw_sched if isinstance(raw_sched, str) else None)
    if sched.get("phase") == "stopping" and sched_raw not in ("failed", "error"):
        sched_raw = "running"
    if sched_raw == "ok" and not sched.get("event_count"):
        sched_raw = "unavailable"
    if ebpf_enabled and ext_ebpf and sched_raw in (None, "unavailable"):
        sched_raw = "ok"
    if ((sched.get("quality") or {}).get("status") == "degraded" or sched.get("dropped_events")
            or ext.get("errors") or any(g.get("dropped_events") for g in ext.get("groups", []))):
        sched_raw = "failed"
    ebpf_status = _norm_channel_state(sched_raw, enabled=ebpf_enabled, is_running=is_running)
    if ebpf_enabled and is_running and sched_raw not in ("failed", "error") and not ext_ebpf:
        if sched_raw in (None, "unavailable", "starting") or sched.get("target_observed") is False:
            ebpf_status = "pending"

    def _sampling_channel(key: str) -> str:
        entry = srcs.get(key)
        if isinstance(entry, dict):
            raw = entry.get("status")
            if raw == "ok" and (entry.get("sample_count") == 0 or entry.get("failed_sample_count")):
                raw = "warning"
        else:
            raw = entry if isinstance(entry, str) else None
        return _norm_channel_state(raw, enabled=any_sampling, is_running=is_running)

    return {
        "ebpf": {"label": "eBPF 内核", "status": ebpf_status},
        "gpu": {"label": "GPU NVML", "status": _sampling_channel("gpu")},
        "system": {"label": "主机 /proc", "status": _sampling_channel("system")},
        "kv": {"label": "vLLM /metrics", "status": _sampling_channel("kv")},
    }


def _member_channels(members, profiles, running):
    channels = _build_collect_channels(trace_profiles=profiles, is_running=running)
    rows = [_build_collect_channels(trace_profiles=[m.get("trace_profile", "sampling")],
                                    sources=m.get("source_status"), is_running=running)
            for m in members if m.get("status") != "pending"]
    for key, channel in channels.items():
        states = {row[key]["status"] for row in rows} - {"off"}
        if states:
            channel["status"] = next(s for s in ("warning", "running", "pending", "ok") if s in states)
    return channels


def _collection_status(channels):
    states = {channel["status"] for channel in channels.values()}
    return next(s for s in ("warning", "running", "pending", "ok", "off") if s in states)


def find_previous_completed_run(results_root: Path | str, run_id: str) -> Path | None:
    """Return the completed run folder immediately preceding run_id."""
    root = Path(results_root)
    if not root.is_dir():
        return None
    completed: list[tuple[str, str, bool, Path]] = []
    for folder in sorted(root.iterdir()):
        if folder.is_symlink() or not folder.is_dir() or folder.name.startswith("."):
            continue
        manifest = _read_json(folder / "manifest.json", cached=True)
        if not manifest or "config" not in manifest:
            continue
        rid = manifest.get("run_id") or folder.name
        is_completed = manifest.get("status") == "completed"
        if is_completed or rid == run_id:
            completed.append((manifest.get("created_at_utc") or "", rid, is_completed, folder))
    completed.sort(key=lambda item: (item[0], item[1]))
    idx = next((i for i, item in enumerate(completed) if item[1] == run_id), None)
    if idx is None:
        return None
    for j in range(idx - 1, -1, -1):
        if completed[j][2]:
            return completed[j][3]
    return None


# ---------- Fine-grained numeric progress (0-100) for live loop visualisation ----------

# (start, end) percentage band per single-run phase. Only ``measuring`` interpolates inside
# its band (recorded / planned requests); the remaining phases sit at their band start so the
# value never decreases as phases advance.
RUN_PHASE_BANDS: dict[str, tuple[float, float]] = {
    "queued": (1.0, 2.0),
    "starting_server": (4.0, 14.0),
    "switching_policy": (10.0, 14.0),
    "warmup": (14.0, 18.0),
    "attaching": (18.0, 22.0),
    "measuring": (22.0, 90.0),
    "stopping": (92.0, 95.0),
    "analyzing": (95.0, 97.0),
    "finished": (97.0, 99.0),
}

# Phase -> the most specific of the 15 loop-diagram nodes that is currently active.
RUN_PHASE_NODES: dict[str, str] = {
    "queued": "platform",
    "starting_server": "scheduler",
    "switching_policy": "scheduler",
    "warmup": "vllm_exp",
    "attaching": "collect",
    "measuring": "collect",
    "stopping": "diagnose",
    "analyzing": "evaluate",
    "finished": "evaluate",
}

LIVE_STATUSES = ("running", "external_running")
# Running sub-task fractions are capped below 1 so that the step to the next member/slot is
# always strictly increasing.
_SUB_FRACTION_CAP = 0.99
# Share of the bar reserved for the instantaneous summarize / evaluate / report tail of
# multi-run modes; only granted once the batch has really finished.
_BATCH_SPAN = 96.0


def _clamp_pct(value: float) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    if num != num:  # NaN
        return 0.0
    return round(max(0.0, min(100.0, num)), 1)


def _as_int(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def run_progress(manifest: dict[str, Any] | None) -> dict[str, Any]:
    """Map a single run manifest to a monotonic 0-100 progress snapshot.

    Uses ``phase`` bands plus ``recorded_requests / config.requests`` during measurement.
    Any terminal status (completed/failed/interrupted/...) reports 100 so the bar settles.
    """
    manifest = manifest or {}
    cfg = manifest.get("config") or {}
    planned = _as_int(cfg.get("requests") or manifest.get("planned_requests"))
    recorded = _as_int(manifest.get("recorded_requests"))
    if planned:
        recorded = min(recorded, planned)
    status = manifest.get("status")
    request_ratio = round(recorded / planned, 4) if planned else None
    if status not in LIVE_STATUSES:
        return {
            "pct": 100.0 if status else 0.0,
            "phase": manifest.get("phase") or "finished",
            "active_node": "report",
            "recorded_requests": recorded,
            "planned_requests": planned,
            "request_ratio": request_ratio,
            "terminal": bool(status),
        }
    phase = str(manifest.get("phase") or "queued")
    lo, hi = RUN_PHASE_BANDS.get(phase, RUN_PHASE_BANDS["queued"])
    frac = 0.0
    if phase == "measuring" and planned:
        frac = recorded / planned
    return {
        "pct": _clamp_pct(lo + (hi - lo) * frac),
        "phase": phase,
        "active_node": RUN_PHASE_NODES.get(phase, "controller"),
        "recorded_requests": recorded,
        "planned_requests": planned,
        "request_ratio": request_ratio,
        "terminal": False,
    }


def _sub_fraction(run_manifest: dict[str, Any] | None) -> float:
    if not run_manifest or run_manifest.get("status") not in LIVE_STATUSES:
        return 0.0
    return min(run_progress(run_manifest)["pct"] / 100.0, _SUB_FRACTION_CAP)


def _current_run_brief(run_manifest: dict[str, Any] | None) -> dict[str, Any] | None:
    if not run_manifest:
        return None
    snap = run_progress(run_manifest)
    return {
        "run_id": run_manifest.get("run_id"),
        "phase": snap["phase"],
        "pct": snap["pct"],
        "recorded_requests": snap["recorded_requests"],
        "planned_requests": snap["planned_requests"],
        "active_node": snap["active_node"],
    }


def comparison_progress(
    manifest: dict[str, Any] | None,
    member_runs: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Progress of a fixed comparison batch: finished members + the running member's own run progress."""
    manifest = manifest or {}
    members = manifest.get("members") or []
    total = len(members)
    done = sum(1 for m in members if m.get("status") not in ("pending", "running", None))
    completed = sum(1 for m in members if m.get("status") == "completed")
    is_running = manifest.get("status") in LIVE_STATUSES
    running_member = next((m for m in members if m.get("status") == "running"), None)
    run_manifest = (member_runs or {}).get((running_member or {}).get("run_id") or "") if running_member else None
    current = _current_run_brief(run_manifest)
    if not is_running:
        pct = 100.0 if manifest.get("status") else 0.0
        active_node = "report"
    else:
        frac = _sub_fraction(run_manifest) if running_member else 0.0
        pct = _BATCH_SPAN * (done + frac) / total if total else 0.0
        if running_member and current:
            active_node = current["active_node"]
            # Inside a comparison the per-run evaluation tail feeds the batch comparison branch.
            if active_node in ("diagnose", "evaluate"):
                active_node = "compare_exp"
        elif total and done >= total:
            active_node = "eval_api"
        else:
            active_node = "controller"
    return {
        "pct": _clamp_pct(pct),
        "mode": "fixed_comparison",
        "active_node": active_node,
        "completed_members": completed,
        "finished_members": done,
        "total_members": total,
        "current_member": (
            {"repeat": running_member.get("repeat"), "policy": running_member.get("policy"),
             "run_id": running_member.get("run_id"), **({"run": current} if current else {})}
            if running_member else None
        ),
        "recorded_requests": (current or {}).get("recorded_requests"),
        "planned_requests": (current or {}).get("planned_requests"),
        "terminal": not is_running,
    }


def _round_slots(step: dict[str, Any]) -> tuple[int, int]:
    pairs = step.get("pairs") or []
    completed = sum(1 for p in pairs for role in p.get("order", []) if role in p)
    total = sum(len(p.get("order", [])) for p in pairs)
    return completed, total


def optimization_progress(
    state: dict[str, Any] | None,
    active_run: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Progress of a long auto loop: baseline segment + one equal segment per allowed round.

    Each segment advances by ``completed_slots / total_slots`` plus the running sub-run's own
    request progress, so the value is independent of slot-count guesses and stays monotonic.
    """
    state = state or {}
    status = state.get("status") or "unknown"
    rounds = state.get("rounds") or []
    max_rounds = _as_int(state.get("max_rounds") or (state.get("options") or {}).get("max_rounds")) or 3
    is_running = status == "running"
    baseline_done = "initial" in state or bool(rounds)
    sub = _sub_fraction(active_run)
    current = _current_run_brief(active_run) if active_run and active_run.get("status") in LIVE_STATUSES else None
    last = rounds[-1] if rounds else None
    completed_slots, total_slots = _round_slots(last) if last else (0, 0)
    round_fraction = 0.0
    if status == "completed" and not (last and last.get("evaluated") is False):
        pct = 100.0
        active_node = "report"
    else:
        segments = 1 + max_rounds
        acc = 1.0 if baseline_done else sub
        for step in rounds[:max_rounds]:
            if step.get("evaluated"):
                acc += 1.0
                continue
            c, t = _round_slots(step)
            frac = min((c + (sub if step is last else 0.0)) / t, 1.0) if t else 0.0
            if step is last:
                round_fraction = frac
            acc += frac
        pct = _BATCH_SPAN * acc / segments
        if not is_running:
            active_node = "report"
        elif not baseline_done:
            active_node = (current or {}).get("active_node") or "collect"
        elif last and last.get("outcome") == "running" and not last.get("evaluated"):
            if total_slots and completed_slots >= total_slots:
                active_node = "eval_api"
            elif current:
                active_node = current["active_node"]
                if active_node in ("diagnose", "evaluate"):
                    active_node = "compare_exp"
            else:
                active_node = "scheduler"
        else:
            # Between rounds: evaluation finished, controller is proposing the next candidate.
            active_node = "strategy"
    return {
        "pct": _clamp_pct(pct),
        "mode": "long_auto_loop",
        "active_node": active_node,
        "baseline_done": baseline_done,
        "current_round": len(rounds),
        "max_rounds": max_rounds,
        "completed_slots": completed_slots,
        "total_slots": total_slots,
        "round_fraction": round(round_fraction, 4),
        "last_outcome": (last or {}).get("outcome") or "",
        "current_run": current,
        "recorded_requests": (current or {}).get("recorded_requests"),
        "planned_requests": (current or {}).get("planned_requests"),
        "terminal": not is_running,
    }


def _output_completeness_rate(summary: dict[str, Any] | None) -> float | None:
    if not isinstance(summary, dict):
        return None
    direct = _finite_number(summary.get("output_completeness_rate"))
    if direct is not None:
        return round(max(0.0, min(1.0, direct)), 6)
    comp = summary.get("output_completeness")
    if isinstance(comp, dict):
        total = comp.get("total")
        incomplete = comp.get("incomplete")
        if isinstance(total, int) and not isinstance(total, bool) and total > 0:
            inc = incomplete if isinstance(incomplete, int) and not isinstance(incomplete, bool) else 0
            return round(max(0.0, min(1.0, (total - inc) / total)), 6)
    return None


def _is_short_probe_like(
    summary: dict[str, Any] | None,
    *,
    workload_cat: str | None = None,
    max_tokens: Any = None,
) -> bool | None:
    if workload_cat == "short_probe":
        return True
    if not isinstance(summary, dict):
        return None
    max_tok = _finite_number(max_tokens)
    comp_rate = _output_completeness_rate(summary)
    if max_tok is not None and max_tok <= 32 and comp_rate == 0.0:
        return True
    avg_comp = _finite_number(summary.get("avg_completion_tokens"))
    if avg_comp is not None and avg_comp <= 4:
        return True
    val = summary.get("is_short_probe_like")
    if isinstance(val, bool):
        return val
    if avg_comp is not None:
        return False
    return None


def _build_run_timing_summary(manifest: dict[str, Any] | None) -> dict[str, Any]:
    m = manifest or {}
    return {
        "reused_server": bool(m.get("reused_server", False)),
        "server_startup_seconds": _finite_number(m.get("server_startup_seconds")),
        "policy_switch_seconds": _finite_number(m.get("policy_switch_seconds")),
        "warmup_seconds": _finite_number(m.get("warmup_seconds")),
        "measurement_seconds": _finite_number(m.get("measurement_seconds")),
        "analysis_seconds": _finite_number(m.get("analysis_seconds")),
    }


def _build_optimization_timing_summary(
    results_root: Path | None,
    runs: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    run_list = [r for r in (runs or []) if isinstance(r, dict)]
    run_ids = [r["run_id"] for r in run_list if isinstance(r.get("run_id"), str) and r["run_id"]]
    manifests = _load_run_manifests(results_root, run_ids)
    totals = {
        "server_startup_seconds": 0.0,
        "policy_switch_seconds": 0.0,
        "warmup_seconds": 0.0,
        "measurement_seconds": 0.0,
        "analysis_seconds": 0.0,
    }
    reused_runs = 0
    cold_runs = 0
    for run in run_list:
        rid = run.get("run_id")
        m = manifests.get(rid) if isinstance(rid, str) else None
        is_reused = bool(
            (isinstance(m, dict) and m.get("reused_server"))
            or run.get("reused_server")
            or (isinstance(run.get("live_policy"), dict) and run["live_policy"].get("reused"))
        )
        if is_reused:
            reused_runs += 1
        elif rid:
            cold_runs += 1
        if isinstance(m, dict):
            for key in totals:
                val = _finite_number(m.get(key))
                if val is not None:
                    totals[key] += val
    return {
        "total_server_startup_seconds": round(totals["server_startup_seconds"], 4),
        "total_policy_switch_seconds": round(totals["policy_switch_seconds"], 4),
        "total_warmup_seconds": round(totals["warmup_seconds"], 4),
        "total_measurement_seconds": round(totals["measurement_seconds"], 4),
        "total_analysis_seconds": round(totals["analysis_seconds"], 4),
        "reused_server_runs": reused_runs,
        "cold_start_runs": cold_runs,
    }


_OPT_INVALID_COMPARISON_REASONS = frozenset({
    "output_mismatch",
    "no_gpu_eviction_observed",
    "gpu_policy_unverified",
    "unverified_or_changed_experiment_identity",
    "pair_configuration_mismatch",
    "incomplete_successful_requests",
    "output_incomplete_or_truncated",
    "incorrect_output",
    "ttft_unavailable",
    "key_metrics_unavailable",
    "performance_evidence_missing",
    "phase_evidence_missing",
    "candidate_host_memory_unobserved",
    "load_change_diagnostic_only",
    "ebpf_quality_degraded_exploration_only",
})

_REGRESSION_REASONS = frozenset({
    "e2e_regression",
    "ttft_regression",
    "phase_ttft_regression",
    "token_throughput_regression",
    "request_throughput_regression",
    "candidate_failed_slo",
    "candidate_host_memory_below_floor",
})

_UNCOMPARED_REASONS = frozenset({
    "no_supported_candidate",
    "insufficient_window_evidence",
    "no_gpu_eviction_observed",
    "screen_no_gain",
    "screen_no_eligible_candidate",
    "output_incomplete_or_truncated",
    "output_truncated_incomplete",
    "incomplete_successful_requests",
    "insufficient_paired_repeats",
    "insufficient_successful_requests",
})


def _derive_comparison_summary(state: dict[str, Any]) -> dict[str, int]:
    saved = state.get("comparison_summary")
    if isinstance(saved, dict) and "valid_comparisons" in saved:
        return {
            "evaluated_rounds": int(saved.get("evaluated_rounds") or 0),
            "valid_comparisons": int(saved.get("valid_comparisons") or 0),
            "accepted_rounds": int(saved.get("accepted_rounds") or 0),
            "rollback_rounds": int(saved.get("rollback_rounds") or 0),
            "inconclusive_rounds": int(saved.get("inconclusive_rounds") or 0),
            "reused_server_runs": int(saved.get("reused_server_runs") or 0),
        }
    rounds = state.get("rounds") or []
    runs = state.get("runs") or []
    evaluated_rounds = 0
    valid_comparisons = 0
    accepted_rounds = 0
    rollback_rounds = 0
    inconclusive_rounds = 0
    for step in rounds:
        if not isinstance(step, dict):
            continue
        is_eval = step.get("evaluated")
        if is_eval is None:
            is_eval = step.get("outcome") in ("accept", "provisional_accept", "rollback", "inconclusive")
        if not is_eval:
            continue
        evaluated_rounds += 1
        outcome = step.get("outcome")
        reason = str(step.get("reason") or "")
        if outcome in ("accept", "provisional_accept"):
            accepted_rounds += 1
        elif outcome == "rollback":
            rollback_rounds += 1
        elif outcome == "inconclusive":
            inconclusive_rounds += 1
        if (
            outcome in ("accept", "provisional_accept", "rollback")
            and not reason.startswith("insufficient_")
            and reason not in _OPT_INVALID_COMPARISON_REASONS
        ):
            valid_comparisons += 1
    reused_server_runs = sum(
        1 for run in runs
        if isinstance(run, dict) and (
            bool(run.get("reused_server"))
            or (isinstance(run.get("live_policy"), dict) and bool(run["live_policy"].get("reused")))
        )
    )
    return {
        "evaluated_rounds": evaluated_rounds,
        "valid_comparisons": valid_comparisons,
        "accepted_rounds": accepted_rounds,
        "rollback_rounds": rollback_rounds,
        "inconclusive_rounds": inconclusive_rounds,
        "reused_server_runs": reused_server_runs,
    }


def _output_consistency_rate(rounds: list[dict[str, Any]] | None) -> float | None:
    rates: list[float] = []
    for step in rounds or []:
        if not isinstance(step, dict):
            continue
        for pair in step.get("pairs") or []:
            if not isinstance(pair, dict):
                continue
            direct = _finite_number(pair.get("output_consistency_rate"))
            if direct is not None and 0.0 <= direct <= 1.0:
                rates.append(direct)
                continue
            base = pair.get("baseline") or {}
            cand = pair.get("candidate") or {}
            b_dig = base.get("output_digest") if isinstance(base, dict) else None
            c_dig = cand.get("output_digest") if isinstance(cand, dict) else None
            if isinstance(b_dig, str) and b_dig and isinstance(c_dig, str) and c_dig:
                rates.append(1.0 if b_dig == c_dig else 0.0)
    return round(sum(rates) / len(rates), 6) if rates else None


def _extract_paired_gains(step: dict[str, Any] | None) -> list[float]:
    if not isinstance(step, dict):
        return []
    raw = step.get("paired_ttft_p95_gain_pct")
    if isinstance(raw, list):
        return [v for v in (_finite_number(x) for x in raw) if v is not None]
    single = _finite_number(raw)
    return [single] if single is not None else []


def _classify_baseline_retention(
    state: dict[str, Any],
    last_round: dict[str, Any] | None,
    comparison_summary: dict[str, int],
    stop: str | None,
    stop_text: str | None,
) -> tuple[str, str, str]:
    """Return (eval_st, decision_code, label) distinguishing the 3 baseline-retention conclusions."""
    valid_comparisons = comparison_summary.get("valid_comparisons", 0)
    last_reason = str((last_round or {}).get("reason") or stop or "")
    last_outcome = (last_round or {}).get("outcome") or ""

    if (
        valid_comparisons == 0
        or not last_round
        or last_outcome == "inconclusive"
        or last_reason in _UNCOMPARED_REASONS
    ):
        label = "证据不足，尚未完成对照"
        if state.get("scoring") == "balanced_v1" and stop in ("screen_no_gain", "screen_no_eligible_candidate") and stop_text:
            label = f"证据不足，尚未完成对照（{stop_text}）"
        return "insufficient_data", "insufficient_evidence_uncompared", label

    if last_reason in _REGRESSION_REASONS:
        return "keep", "baseline_verified_best", "当前基线表现最佳（已完成对照验证）"

    median_score = _finite_number((last_round or {}).get("median_score_pct"))
    if median_score is not None:
        if median_score <= 0.0:
            return "keep", "baseline_verified_best", "当前基线表现最佳（已完成对照验证）"
        return "keep", "no_significant_gain", "暂无显著收益（已完成对照，差异未达门槛）"

    gains = _extract_paired_gains(last_round)
    if gains and all(g <= 0.0 for g in gains):
        return "keep", "baseline_verified_best", "当前基线表现最佳（已完成对照验证）"

    if last_reason in (
        "composite_below_threshold",
        "composite_unstable",
        "paired_ttft_gain_below_threshold",
        "exploration_gain_below_threshold",
    ):
        return "keep", "no_significant_gain", "暂无显著收益（已完成对照，差异未达门槛）"

    if last_outcome == "rollback":
        return "keep", "baseline_verified_best", "当前基线表现最佳（已完成对照验证）"
    return "keep", "no_significant_gain", "暂无显著收益（已完成对照，差异未达门槛）"


def _load_run_manifests(results_root: Path | None, run_ids: list[str]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    if results_root is None:
        return found
    for rid in run_ids:
        if not rid or "/" in rid or "\\" in rid or rid.startswith("."):
            continue
        data = _read_json(Path(results_root) / rid / "manifest.json", cached=True)
        if data:
            found[rid] = data
    return found


def build_run_report_view(
    folder: Path | str,
    baseline_folder: Path | str | None = None,
) -> dict[str, Any] | None:
    """Build a focused view containing only basic metrics, loop stage status, and potential issues."""
    out = Path(folder)
    manifest = _read_json(out / "manifest.json", cached=True)
    if manifest is None or not isinstance(manifest.get("config"), dict):
        return None
    run_id_val = manifest.get("run_id") or out.name
    analysis = _read_json(out / "analysis.json", cached=True) or {}
    summary = _read_json(out / "request_summary.json", cached=True) or analysis.get("summary") or {}
    diagnosis = _read_json(out / "bottleneck_diagnosis.json", cached=True) or analysis.get("diagnosis") or {}
    monitoring = _read_json(out / "kv_monitoring.json", cached=True) or analysis.get("kv_monitoring") or {}
    telemetry = _read_json(out / "telemetry_summary.json", cached=True) or analysis.get("telemetry") or {}
    record = load_run_decision_record(
        out, manifest=manifest, analysis=analysis, summary=summary, diagnosis=diagnosis, monitoring=monitoring, cached=True,
    )
    if record is None:
        return None

    cfg = manifest.get("config") or {}
    slo = summary.get("slo") or {}
    decision = record.get("final_decision") or {}
    trace_profile = cfg.get("trace_profile", "sampling")

    issues: list[dict[str, Any]] = []
    status = manifest.get("status")
    phase = manifest.get("phase") or ("finished" if status != "running" else "queued")
    if status not in ("completed", "running"):
        issues.append(_issue(
            "critical" if status in ("failed", "orphaned") else "warning",
            "experiment",
            f"实验状态异常：{status}",
            manifest.get("error") or "实验未完整结束，结果仅供排查。",
            status,
        ))
    failed_reqs = summary.get("failed_requests") or 0
    if failed_reqs > 0:
        issues.append(_issue("critical", "requests", f"存在 {failed_reqs} 条失败请求", "部分推理请求未成功完成，需排查服务日志。", failed_reqs))
    unrecorded = (slo.get("unrecorded_planned_requests") or 0) if status != "running" else 0
    if unrecorded > 0:
        issues.append(_issue("warning", "requests", f"有 {unrecorded} 条计划请求未记录", "实际记录请求数少于计划数量。", unrecorded))
    if slo.get("configured"):
        violations = slo.get("violation") or 0
        if violations > 0:
            passed = slo.get("passed") or 0
            planned = slo.get("planned_requests") or (passed + violations)
            violation_ratio = (violations / planned) if planned > 0 else 1.0
            slo_sev = "critical" if (passed == 0 or violation_ratio >= 0.5) else "warning"
            issues.append(_issue(
                slo_sev,
                "slo",
                f"SLO 违约 {violations} 条",
                f"共达标 {passed} / {slo.get('planned_requests', 0)}。",
                violations,
            ))
        if (slo.get("unknown") or 0) > 0:
            issues.append(_issue("info", "slo", f"SLO 未知 {slo['unknown']} 条", "缺少延迟或 token usage 统计。", slo["unknown"]))

    sources = manifest.get("sources") or {}
    for src_name, src_state in sources.items():
        if not isinstance(src_state, dict):
            continue
        s_status = src_state.get("status")
        quality = src_state.get("quality") if isinstance(src_state.get("quality"), dict) else {}
        if src_name == "sched" and quality.get("status") == "degraded":
            q_issues = quality.get("issues") if isinstance(quality.get("issues"), list) else []
            issues.append(_issue("warning", "source:sched", "eBPF 证据不足，暂停自动采纳",
                                 "、".join(str(x) for x in q_issues) or "质量降级", quality.get("dropped_events")))
        if s_status == "failed":
            issues.append(_issue("warning", f"source:{src_name}", f"采集源 {src_name} 失败", src_state.get("error") or "采样过程中断。", s_status))
        elif s_status == "unavailable" and trace_profile != "off" and status != "running":
            if src_name != "sched" or trace_profile == "ebpf":
                issues.append(_issue("info", f"source:{src_name}", f"采集源 {src_name} 不可用", src_state.get("error") or "未获取到有效样本。", s_status))

    for ext_name, ext_state in (telemetry.get("sources") or {}).items():
        if not isinstance(ext_state, dict):
            continue
        if ext_state.get("errors"):
            issues.append(_issue("warning", f"telemetry:{ext_name}", f"外部 {ext_name} 采集报错", "；".join(str(e) for e in ext_state["errors"]), len(ext_state["errors"])))
        for grp in ext_state.get("groups") or []:
            if isinstance(grp, dict) and (grp.get("dropped_events") or 0) > 0:
                issues.append(_issue("warning", f"telemetry:{ext_name}", f"外部 {ext_name} 存在丢事件", f"采集器 {grp.get('collector_id')} 丢失 {grp['dropped_events']} 条。", grp["dropped_events"]))

    diag_primary = diagnosis.get("primary_bottleneck")
    if diag_primary and diag_primary != "NO_RULE_TRIGGERED":
        sev = "critical" if diagnosis.get("severity") == "CRITICAL" else ("info" if diag_primary == "INSUFFICIENT_DATA" else "warning")
        issues.append(_issue(sev, "diagnosis", f"诊断提示：{diag_primary}", diagnosis.get("summary") or "检测到待调查指标特征。", diag_primary))

    insufficient_kv_names: list[str] = []
    for finding in monitoring.get("findings") or []:
        f_status = finding.get("status")
        if f_status == "triggered":
            issues.append(_issue("warning", "kv_monitoring", f"KV 规则触发：{finding.get('name')}", finding.get("next_check") or "触发监测阈值。", finding.get("id")))
        elif f_status == "insufficient_data" and finding.get("applicable") is not False:
            insufficient_kv_names.append(finding.get("name") or finding.get("id") or "未命名规则")
    if insufficient_kv_names:
        issues.append(_issue(
            "info",
            "kv_monitoring",
            f"KV 监测证据不足（{len(insufficient_kv_names)} 项规则）",
            "未达最小采样或 token 阈值：" + "、".join(insufficient_kv_names),
            len(insufficient_kv_names),
        ))

    assessment = analysis.get("recommendation_assessment") or {}
    if assessment.get("status") == "incomparable_configuration":
        issues.append(_issue("warning", "comparability", "配置或环境不可比", "与来源基线在模型、负载、预算或代码状态上存在不一致。", assessment.get("status")))

    for m in record.get("metric_changes") or []:
        pct = m.get("relative_change_pct")
        if pct is None:
            continue
        regressed = (m.get("better_direction") == "lower" and pct > 5.0) or (m.get("better_direction") == "higher" and pct < -5.0)
        if regressed:
            issues.append(_issue("warning", "metrics", f"{m['label']} 出现退化 ({pct:+.2f}%)", f"基线 {_fmt_val(m.get('baseline'))} → 当前 {_fmt_val(m.get('current'))} {m['unit']}。", pct))

    diff_mode, active_diffs, metrics = _select_diffs_and_metrics(record)
    compared_baseline_run_id: str | None = None
    if baseline_folder is not None and not any(m.get("baseline") is not None for m in metrics):
        base_out = Path(baseline_folder)
        base_manifest = _read_json(base_out / "manifest.json", cached=True) or {}
        base_summary = _read_json(base_out / "request_summary.json", cached=True) or {}
        base_monitoring = _read_json(base_out / "kv_monitoring.json", cached=True) or {}
        if isinstance(base_manifest.get("config"), dict):
            base_cfg = base_manifest.get("config") or {}
            active_diffs = build_config_diff(base_cfg, cfg)
            curr_metrics = _extract_run_metrics(summary, monitoring)
            base_metrics = _extract_run_metrics(base_summary, base_monitoring)
            metrics = build_metric_changes(base_metrics, curr_metrics, scope="run")
            diff_mode = "previous_run"
            compared_baseline_run_id = base_manifest.get("run_id") or base_out.name
    eval_branch = _loop_eval_branch(decision.get("decision", ""))
    if summary.get("failed_requests"):
        eval_branch = "insufficient_data"
    recorded_reqs = manifest.get("recorded_requests", summary.get("requests", 0))
    planned_reqs = cfg.get("requests", 0)
    phase_labels = {
        "queued": "队列准备中",
        "starting_server": "加载模型中…",
        "switching_policy": "切换缓存策略中…",
        "warmup": "预热请求中…",
        "attaching": "正在启动内核探针…",
        "measuring": f"采集中 {recorded_reqs}/{planned_reqs}",
        "stopping": "停止并保存数据…",
        "analyzing": "正在分析数据并生成报告…",
        "finished": "实验已结束",
    }
    collect_channels = _build_collect_channels(
        trace_profiles=[trace_profile],
        sources=sources,
        telemetry=telemetry,
        is_running=(status == "running"),
    )
    if cfg.get("backend") == "llama_cpp":
        collect_channels["kv"]["label"] = "llama.cpp /metrics"
    has_report_md = (out / "report.md").is_file()
    if status == "running":
        is_measuring = phase == "measuring"
        is_stopping = phase in ("stopping", "analyzing")
        loop_stages = {
            "collect": {
                "status": _collection_status(collect_channels) if is_stopping else (
                    "off" if trace_profile == "off" else ("running" if is_measuring else "pending")),
                "note": f"采集结束 ({trace_profile})" if is_stopping else (
                    f"实时采集 ({trace_profile})" if is_measuring else f"等待测量 ({trace_profile})"),
                "channels": collect_channels,
            },
            "diagnose": {"status": "running" if is_stopping else "pending", "note": "跨层诊断中…" if is_stopping else "实验结束后诊断"},
            "strategy": {"status": "ok", "note": record.get("strategy_name")},
            "controller": {"status": "running", "note": phase_labels.get(phase, phase)},
            "evaluate": {"status": "running" if is_stopping else "pending", "note": "正在评价结果…" if is_stopping else "运行中待评价"},
            "report": {"status": "running" if is_stopping else "pending", "note": "收尾生成中" if is_stopping else "等待结束"},
        }
        decision = dict(decision, label=f"实验运行中 · {phase_labels.get(phase, phase)}", next_action="wait_completion")
        process_trace = f"运行阶段({phase_labels.get(phase, phase)}) → 策略({record.get('strategy_name')}) → 等待完成后评价"
    else:
        loop_stages = {
            "collect": {
                "status": _collection_status(collect_channels),
                "note": f"采集档位 {trace_profile}",
                "channels": collect_channels,
            },
            "diagnose": {"status": "alert" if diag_primary not in (None, "NO_RULE_TRIGGERED", "INSUFFICIENT_DATA") else ("insufficient" if diag_primary == "INSUFFICIENT_DATA" else "ok"), "note": diag_primary or "未运行诊断"},
            "strategy": {"status": "defer" if decision.get("decision") == "defer_for_cpu_contention" else ("proposed" if active_diffs else "keep"), "note": record.get("strategy_name")},
            "controller": {"status": status or "unknown", "note": f"{summary.get('successful_requests', 0)}/{planned_reqs} 请求"},
            "evaluate": {"status": eval_branch, "note": decision.get("label")},
            "report": {"status": "ready" if has_report_md else "pending", "note": "已生成同源报告"},
        }
        diag_note = diag_primary if diag_primary and diag_primary != "NO_RULE_TRIGGERED" else "未见系统瓶颈"
        process_trace = (
            f"采集({trace_profile}) → 诊断({diag_note}) → 策略({record.get('strategy_name')}) → 结论({decision.get('label')})"
        )

    progress_phase = phase
    if status == "running" and (out / "cancel.flag").exists():
        progress_phase = "stopping"
    progress = dict(run_progress(dict(manifest, phase=progress_phase)), mode="single")
    run_workload_cat = workload_category(cfg.get("workload_path"))

    return {
        "kind": "run",
        "progress_pct": progress["pct"],
        "progress": progress,
        "id": run_id_val,
        "basic": {
            "id": run_id_val,
            "status": status,
            "strategy_id": record.get("strategy_id"),
            "strategy_name": record.get("strategy_name"),
            "trace_profile": trace_profile,
            "backend": cfg.get("backend", "vllm"),
            "gpu_policy": None if cfg.get("backend") == "llama_cpp" else cfg.get("gpu_policy", "gpu_lru"),
            "gpu_cache": manifest.get("gpu_cache"),
            "gpu_kv_blocks": None if cfg.get("backend") == "llama_cpp" else cfg.get("gpu_kv_blocks"),
            "cpu_kv_blocks": cfg.get("cpu_kv_blocks"),
            "successful_requests": summary.get("successful_requests"),
            "planned_requests": cfg.get("requests"),
            "failed_requests": failed_reqs,
            "ttft_p50_ms": _finite_number(summary.get("client_ttft_ms_p50")),
            "ttft_p95_ms": _finite_number(summary.get("client_ttft_ms_p95")),
            "e2e_p50_ms": _finite_number(summary.get("client_e2e_ms_p50")),
            "e2e_p95_ms": _finite_number(summary.get("client_e2e_ms_p95")),
            "tpot_p50_ms": _finite_number(summary.get("client_tpot_estimate_ms_p50")),
            "tpot_p95_ms": _finite_number(summary.get("client_tpot_estimate_ms_p95")),
            "throughput_tok_s": _finite_number(summary.get("successful_output_tokens_per_second")),
            "throughput_req_s": _finite_number(summary.get("successful_requests_per_second")),
            "avg_prompt_tokens": _finite_number(summary.get("avg_prompt_tokens")),
            "avg_completion_tokens": _finite_number(summary.get("avg_completion_tokens")),
            "output_completeness_rate": _output_completeness_rate(summary),
            "output_consistency_rate": None,
            "is_short_probe_like": _is_short_probe_like(
                summary,
                workload_cat=run_workload_cat,
                max_tokens=cfg.get("max_tokens"),
            ),
            "workload_category": run_workload_cat,
            "slo_configured": bool(slo.get("configured")),
            "slo_ttft_ms": _finite_number(cfg.get("slo_ttft_ms")),
            "slo_e2e_ms": _finite_number(cfg.get("slo_e2e_ms")),
            "slo_passed": slo.get("passed"),
            "slo_planned": slo.get("planned_requests"),
            "slo_goodput": _finite_number(slo.get("goodput_requests_per_second")),
            "process_trace": process_trace,
            "final_decision": decision,
        },
        "timing_summary": _build_run_timing_summary(manifest),
        "issues": issues,
        "loop_stages": loop_stages,
        "diff_mode": diff_mode,
        "compared_baseline_run_id": compared_baseline_run_id,
        "config_diff": active_diffs,
        "metric_changes": metrics,
        "urls": {
            "report_md": f"/api/v1/runs/{run_id_val}/files/report.md",
            "report_md_available": has_report_md,
            "report_html": f"/api/v1/runs/{run_id_val}/files/report.html",
            "report_html_available": (out / "report.html").is_file(),
            "decision_json": f"/api/v1/runs/{run_id_val}/decision",
        },
    }


def build_comparison_report_view(
    comp_dir: Path | str,
    results_root: Path | str | None = None,
) -> dict[str, Any] | None:
    """Build a focused view for a multi-round comparison batch."""
    folder = Path(comp_dir)
    if results_root is None and folder.parent.name == ".comparisons":
        results_root = folder.parent.parent
    manifest = _read_json(folder / "manifest.json", cached=True)
    if manifest is None:
        return None
    summary = _read_json(folder / "summary.json", cached=True)
    if summary is None:
        if manifest.get("status") not in ("running", "external_running"):
            return None
        summary = {"cells": {}, "identity_checks": {}, "evaluation_rule": {}, "limitations": []}
        record = build_comparison_decision_record(
            manifest if manifest.get("comparison_id") else dict(manifest, comparison_id=folder.name),
            summary,
            folder=folder,
        )
    else:
        record = load_comparison_decision_record(folder, manifest=manifest, summary=summary, cached=True)
    if record is None:
        return None

    cid = manifest.get("comparison_id") or Path(folder).name
    cells = summary.get("cells") or {}
    decision = record.get("final_decision") or {}
    issues: list[dict[str, Any]] = []
    if manifest.get("status") not in ("completed", "running"):
        issues.append(_issue("critical", "comparison", f"对照批次状态：{manifest.get('status')}", manifest.get("error") or "批次未完整完成。", manifest.get("status")))

    for m in manifest.get("members") or []:
        if m.get("status") not in ("completed", "pending", "running"):
            issues.append(_issue("warning", "member", f"第 {m.get('repeat')} 轮 {m.get('policy')}/{m.get('trace_profile')} 异常", m.get("error") or f"状态为 {m.get('status')}", m.get("run_id")))

    for key, cell in cells.items():
        res = cell.get("comparison_result")
        if res in ("observed_regression", "output_mismatch", "incomparable_or_unverified_identity"):
            issues.append(_issue("critical", f"cell:{key}", f"组合 {key} 结论：{res}", f"完成 {cell.get('completed')} 轮，输出一致={cell.get('output_consistency')}", res))
        elif res == "insufficient_data":
            issues.append(_issue("info", f"cell:{key}", f"组合 {key} 样本或轮次不足", f"当前完成 {cell.get('completed')} 轮，成功请求 {cell.get('successful_requests')}。", res))

    for check_name, check in (summary.get("identity_checks") or {}).items():
        if not check.get("consistent"):
            issues.append(_issue("warning", "identity", f"可比性校验未通过：{check_name}", "不同轮次间存在版本、权重、配置或脏工作区差异。", check_name))

    total_members = len(manifest.get("members") or [])
    completed_members = sum(1 for m in manifest.get("members") or [] if m.get("status") == "completed")
    total_succ = sum(c.get("successful_requests") or 0 for c in cells.values())
    per_run_requests = int(((manifest.get("config") or {}).get("base_config") or {}).get("requests") or 0)
    if per_run_requests > 0:
        total_planned = total_members * per_run_requests
    else:
        cell_planned = sum(
            int((m.get("summary") or {}).get("requests") or 0)
            for cell in cells.values()
            for m in (cell.get("members") or [])
        )
        total_planned = (
            cell_planned
            or sum(int(c.get("recorded_requests_in_completed_rounds") or 0) for c in cells.values())
            or total_succ
        )
    diff_mode, active_diffs, metrics = _select_diffs_and_metrics(record)
    primary_cell = next((c for k, c in cells.items() if c.get("policy") == record.get("strategy_id")), None)
    stats = (primary_cell or {}).get("descriptive_statistics") or {}

    eval_branch = _loop_eval_branch(decision.get("decision", ""))
    is_running = manifest.get("status") in ("running", "external_running")
    running_member = next((m for m in manifest.get("members") or [] if m.get("status") == "running"), None)
    comp_traces = (manifest.get("config") or {}).get("trace_profiles") or ["sampling"]
    comp_channels = _member_channels([m for cell in cells.values() for m in cell.get("members", [])], comp_traces, is_running)
    has_report_md = (folder / "report.md").is_file()
    loop_stages = {
        "collect": {
            "status": _collection_status(comp_channels),
            "note": ", ".join(comp_traces),
            "channels": comp_channels,
        },
        "diagnose": {
            "status": "pending" if is_running and not issues else ("ok" if not issues else "alert"),
            "note": f"{len(issues)} 项异常/提醒",
        },
        "strategy": {"status": "proposed", "note": record.get("strategy_name")},
        "controller": {
            "status": "running" if is_running else manifest.get("status"),
            "note": (
                f"第 {running_member.get('repeat')} 轮 {running_member.get('policy')} 运行中 ({completed_members}/{total_members})"
                if running_member else f"{completed_members}/{total_members} 轮完成"
            ),
        },
        "evaluate": {"status": eval_branch, "note": decision.get("label")},
        "report": {"status": "ready" if has_report_md else "pending", "note": "已生成对照报告" if has_report_md else "等待汇总"},
    }

    process_trace = (
        f"多轮对照({completed_members}/{total_members} 轮) → 候选({record.get('strategy_name')}) → 结论({decision.get('label')})"
    )

    member_runs = _load_run_manifests(
        Path(results_root) if results_root is not None else None,
        [running_member.get("run_id")] if running_member else [],
    )
    progress = comparison_progress(manifest, member_runs)

    manual_decisions = _load_manual_decisions(summary, folder)
    if isinstance(record.get("manual_decisions"), dict):
        for profile, item in record["manual_decisions"].items():
            if isinstance(item, dict) and profile not in manual_decisions:
                manual_decisions[profile] = dict(item)

    return {
        "kind": "comparison",
        "id": cid,
        "manual_decisions": manual_decisions,
        "progress_pct": progress["pct"],
        "progress": progress,
        "basic": {
            "id": cid,
            "status": manifest.get("status"),
            "strategy_id": record.get("strategy_id"),
            "strategy_name": record.get("strategy_name"),
            "trace_profile": ", ".join((manifest.get("config") or {}).get("trace_profiles") or []),
            "gpu_policy": ((manifest.get("config") or {}).get("base_config") or {}).get("gpu_policy", "gpu_lru"),
            "gpu_kv_blocks": ((manifest.get("config") or {}).get("base_config") or {}).get("gpu_kv_blocks"),
            "cpu_kv_blocks": (manifest.get("config") or {}).get("cpu_kv_blocks"),
            "successful_requests": total_succ,
            "planned_requests": total_planned,
            "completed_rounds": completed_members,
            "total_rounds": total_members,
            "ttft_p95_ms": _finite_number((stats.get("client_ttft_ms_p95") or {}).get("mean")),
            "e2e_p95_ms": _finite_number((stats.get("client_e2e_ms_p95") or {}).get("mean")),
            "tpot_p95_ms": _finite_number((stats.get("client_tpot_estimate_ms_p95") or {}).get("mean")),
            "throughput_tok_s": _finite_number((stats.get("successful_output_tokens_per_second") or {}).get("mean")),
            "slo_configured": False,
            "slo_ttft_ms": None,
            "slo_e2e_ms": None,
            "slo_goodput": _finite_number((primary_cell or {}).get("slo_goodput_mean")),
            "process_trace": process_trace,
            "final_decision": decision,
        },
        "issues": issues,
        "loop_stages": loop_stages,
        "diff_mode": diff_mode,
        "config_diff": active_diffs,
        "metric_changes": metrics,
        "urls": {
            "report_md": f"/api/v1/comparisons/{cid}/files/report.md",
            "report_md_available": has_report_md,
            "report_html": f"/api/v1/comparisons/{cid}/files/report.html",
            "report_html_available": (folder / "report.html").is_file(),
            "decision_json": f"/api/v1/comparisons/{cid}/decision",
        },
    }


def extract_diagnostic_next_action(run_dir: Path | str, analysis: dict[str, Any] | None = None) -> dict[str, Any]:
    """Shared structured diagnosis reader for both reports and the optimization controller.

    Reads decision_record.json from the specific run directory first; when absent, derives
    from the same run's analysis.json structured diagnosis without parsing localized prose.
    """
    folder = Path(run_dir)
    dec_path = folder / "decision_record.json"
    record = None
    if dec_path.is_file() and not dec_path.is_symlink():
        parsed = _read_json(dec_path)
        if isinstance(parsed, dict):
            record = parsed
            source = "decision_record.json"
    if record is None and isinstance(analysis, dict) and isinstance(analysis.get("decision_record"), dict):
        record = analysis["decision_record"]
        source = "analysis.decision_record"
    if isinstance(record, dict):
        final = record.get("final_decision") if isinstance(record.get("final_decision"), dict) else {}
        decision = final.get("decision")
        next_action = final.get("next_action") or final.get("recommended_next_action")
        if decision or next_action:
            return {"source": source, "decision": decision, "next_action": next_action}
    diag = (analysis or {}).get("diagnosis") if isinstance(analysis, dict) else None
    diag = diag if isinstance(diag, dict) else {}
    if repeated_contention(diag):
        return {"source": "analysis.diagnosis", "decision": "defer_for_cpu_contention", "next_action": "compare_cpu_contention"}
    return {"source": "none", "decision": None, "next_action": None}


def build_optimization_report_view(
    results_root: Path | str,
    task_id: str,
    active_run: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Translate an App optimization controller state into unified loop_stages & decision view."""
    from app.optimization import status as opt_status
    from tools.results import history_path

    hist_file = history_path(Path(results_root), task_id)
    state = opt_status(hist_file, listing=True)
    has_report_md = (hist_file.parent / "report.md").is_file()
    rounds = state.get("rounds") or []
    runs = state.get("runs") or []
    last_round = rounds[-1] if rounds else None
    last_window = state.get("last_window") or {}
    selected = ((last_round or {}).get("selection") or {}).get("selected")
    opt_status_str = state.get("status") or "unknown"
    is_running = opt_status_str == "running"
    max_rounds = state.get("max_rounds") or (state.get("options") or {}).get("max_rounds") or 3
    current_round = len(rounds)
    last_outcome = (last_round or {}).get("outcome") or ""
    threshold = state.get("minimum_ttft_gain_pct", (state.get("options") or {}).get("threshold"))
    stop = state.get("stop_reason")
    reasons = {
        "user_cancelled": "用户已取消", "user_paused": "用户已暂停", "server_shutdown": "服务已停止",
        "time_budget_reached": "已达到时间上限", "round_budget_reached": "已达到轮次上限",
        "experiment_budget_reached": "已达到实验次数上限",
        "screen_no_eligible_candidate": "没有候选同时通过初筛收益和安全检查，未进入正式对照",
        "ACTIVE_SEARCH": "在允许范围中主动探索尚未验证的策略",
        "insufficient_window_evidence": "当前窗口没有足够的连续监测数据",
        "candidate_already_tested": "候选已测试", "candidates_exhausted": "可用候选已测试完毕",
        "no_supported_candidate": "当前约束下没有可用候选",
        "gpu_only_comparison_requires_restart": "切换到仅 GPU 需重启实例",
        "ebpf_quality_degraded_exploration_only": "eBPF 采集质量不足，本轮仅供参考",
        "compare_gpu_eviction_at_fixed_capacity": "固定 GPU 容量，对照不同淘汰算法",
        "compare_cache_algorithms": "保持工作负载不变，对照不同缓存策略",
        "insufficient_host_memory_evidence_or_headroom": "主机内存记录或可用空间不足",
        "repeat_with_host_contention_controlled": "请在主机资源竞争缓解后复测",
        "no_cpu_budgets": "没有可用的 CPU 缓存预算",
        "reduce_cpu_kv_blocks_or_disable_offload": "需减少 CPU 缓存块数或关闭卸载",
        "monitoring_recommends_offload": "监测结果建议对照 CPU 卸载",
        "monitoring_recommends_disabling_offload": "监测结果建议对照关闭 CPU 卸载",
        "test_larger_budget_after_cache_churn": "缓存频繁淘汰，尝试增加预算",
        "paired_ttft_gain_below_threshold": "至少一组首 token P95 改善率未超过采纳门槛",
        "paired_ttft_gain_above_threshold": "每组首 token P95 改善率均超过采纳门槛",
        "output_mismatch": "输出摘要校验未通过，不能据此采纳候选",
        "insufficient_paired_repeats": "有效对照少于三组",
        "insufficient_successful_requests": "成功请求数不足或存在失败请求",
        "no_gpu_eviction_observed": "未发生 GPU 淘汰，无法比较淘汰策略",
        "candidate_failed_slo": "候选未满足服务目标",
        "candidate_host_memory_below_floor": "候选可用主机内存低于或等于安全下限",
        "candidate_host_memory_unobserved": "缺少候选主机内存记录",
        "unverified_or_changed_experiment_identity": "实验身份无法验证或实验条件发生变化",
        "gpu_policy_unverified": "无法验证 GPU 淘汰策略", "ttft_unavailable": "缺少有效的首 token 延迟",
        "compare_cpu_contention_lower_concurrency": "诊断触发 CPU 竞争，固定其他参数仅降低并发对照",
        "exploration_balanced_gain": "满足探索均衡条件（≥5% 改善且另一指标退化 ≤5%），带入下一轮暂优",
        "exploration_gain_below_threshold": "未满足探索均衡条件，保留本轮基线并换候选",
        "output_truncated_incomplete": "基线输出被截断不完整，请先调整 max_tokens 或关闭思考",
        "output_incomplete_or_truncated": "存在被截断或未结束思考的输出，不采纳该候选",
        "incomplete_successful_requests": "存在失败或未完成的请求，不采纳该候选",
        "pair_configuration_mismatch": "成对实验的模型、负载、请求数或思考设置不一致，无法比较",
        "key_metrics_unavailable": "缺少有效的 TTFT 或吞吐指标",
        "REPLAY_PRESCREEN": "离线轨迹回放零成本预筛候选",
        "output_protection_blocked": "模型输出保护已阻止自动修改推理参数",
    }
    reasons.update(GUARD_REASONS)
    if state.get("scoring") == "balanced_v1":
        reasons.update(screen_no_gain="试跑综合得分未超过零，保留基线",
                       composite_below_threshold="综合得分中位数未超过门槛",
                       composite_unstable="综合得分为正的对照不足三分之二",
                       composite_passed="综合得分中位数和正收益组数均达标")
    stop_text = reasons.get(stop, stop)
    display_rounds = [dict(r, reason_label=reasons.get(r.get("reason"), r.get("reason")),
                           candidate_label=reasons.get(r.get("candidate_reason"), r.get("candidate_reason")))
                      for r in rounds]

    comparison_summary = _derive_comparison_summary(state)
    opt_trace_profile = (state.get("best_config") or {}).get("trace_profile", "sampling")
    opt_channels = _member_channels(runs, [opt_trace_profile], is_running)
    if is_running:
        prev_done = next((r for r in reversed(rounds) if r.get("evaluated")), None)
        prev_eval_stage = {"status": "pending", "note": "等待本轮成对结束"}
        prev_dec_code = None
        if prev_done:
            p_out = prev_done.get("outcome")
            p_round = prev_done.get("round")
            if prev_done.get("reason") == "output_mismatch":
                prev_eval_stage = {"status": "regression", "note": f"第 {p_round} 轮输出不一致"}
                prev_dec_code = "output_mismatch"
            elif p_out == "accept":
                prev_eval_stage = {"status": "accept", "note": f"第 {p_round} 轮已采纳"}
                prev_dec_code = "adopt_candidate"
            elif p_out == "provisional_accept":
                prev_eval_stage = {"status": "accept", "note": f"第 {p_round} 轮探索暂优"}
                prev_dec_code = "provisional_adopt"
            elif p_out == "rollback":
                prev_eval_stage = {"status": "regression", "note": f"第 {p_round} 轮已回退"}
                prev_dec_code = "reject_candidate"
            else:
                prev_eval_stage = {"status": "insufficient_data", "note": f"第 {p_round} 轮证据不足"}
                prev_dec_code = "insufficient_data"
        if last_round and last_outcome == "running":
            pairs = last_round.get("pairs") or []
            candidate = last_round.get("candidate_config") or {}
            candidate_note = (f"{candidate.get('gpu_policy', 'gpu_lru')} / {candidate['policy']}"
                              if candidate.get("policy") else last_round.get("candidate_reason") or "自适应候选")
            if isinstance(selected, dict) and selected.get("id"):
                sel_reason = selected.get("reason")
                candidate_note = f"{selected['id']} · {sel_reason}" if sel_reason else str(selected["id"])
            completed_slots = sum(1 for p in pairs for role in p.get("order", []) if role in p)
            total_slots = sum(len(p.get("order", [])) for p in pairs)
            if not prev_done and completed_slots > 0:
                prev_eval_stage = {"status": "running", "note": f"成对进度 {completed_slots}/{total_slots}"}
            loop_stages = {
                "collect": {
                    "status": "running",
                    "note": f"第 {current_round}/{max_rounds} 轮对照 ({completed_slots}/{total_slots})",
                    "channels": opt_channels,
                },
                "diagnose": {"status": "ok", "note": f"第 {prev_done.get('round')} 轮诊断完成" if prev_done else "基线诊断完成"},
                "strategy": {"status": "ok", "note": candidate_note},
                "controller": {"status": "running", "note": f"第 {current_round}/{max_rounds} 轮执行中"},
                "evaluate": prev_eval_stage,
                "report": {"status": "pending", "note": "运行中"},
            }
        else:
            loop_stages = {
                "collect": {"status": "running", "note": "基线测量中", "channels": opt_channels},
                "diagnose": {"status": "ok" if prev_done else "pending", "note": f"第 {prev_done.get('round')} 轮诊断完成" if prev_done else "等待基线采样"},
                "strategy": {"status": "ok", "note": (state.get("options") or {}).get("strategy") or "adaptive_lru"},
                "controller": {"status": "running", "note": f"准备第 {max(1, current_round + 1)}/{max_rounds} 轮"},
                "evaluate": prev_eval_stage if prev_done else {"status": "pending", "note": "等待对照结果"},
                "report": {"status": "pending", "note": "运行中"},
            }
        decision = {
            "decision": "running",
            "last_round_decision": prev_dec_code,
            "label": f"自适应闭环运行中（第 {max(1, current_round)}/{max_rounds} 轮）",
            "summary": f"已完成 {len([r for r in runs if r.get('status') == 'completed'])} 次子实验，按成对对照推进调优。",
            "next_action": "wait_completion",
        }
    else:
        if last_round is None:
            last_round_evaluated = True
        elif "evaluated" in last_round:
            last_round_evaluated = bool(last_round["evaluated"])
        else:
            interrupted_reasons = (
                "experiment_budget_reached",
                "time_budget_reached",
                "user_cancelled",
                "user_paused",
            )
            pairs = last_round.get("pairs")
            pairs_incomplete = isinstance(pairs, list) and (
                not pairs
                or any(
                    not isinstance(pair, dict)
                    or not all(role in pair for role in (pair.get("order") or ("baseline", "candidate")))
                    for pair in pairs
                )
            )
            last_round_evaluated = (
                last_round.get("reason") not in interrupted_reasons
                and state.get("stop_reason") not in interrupted_reasons
                and not pairs_incomplete
                and (last_round.get("paired_ttft_p95_gain_pct") is not None or state.get("schema_version") == 1)
            )
        pending_screen = bool(state.get("screens") and state["screens"][-1]["round"] > current_round)
        last_accepted = next(
            (r for r in reversed(rounds) if isinstance(r, dict) and r.get("evaluated") is not False and r.get("outcome") in ("accept", "provisional_accept")),
            None,
        )
        if opt_status_str != "completed" or (last_round and not last_round_evaluated):
            status_label = {"cancelled": "已取消", "failed": "执行失败", "paused": "已暂停",
                            "interrupted": "已中断"}.get(opt_status_str, stop_text or "未完成")
            stage = "未执行对照" if not last_round else ("任务停止" if last_round_evaluated else "对照未完成")
            eval_st, dec_code, dec_label = "warning", "run_incomplete", f"{stage} · {status_label}"
        elif pending_screen or (runs and not last_round and stop in ("experiment_budget_reached", "time_budget_reached")):
            eval_st, dec_code, dec_label = "warning", "run_incomplete", stop_text or "未完成正式对照"
        elif (last_round or {}).get("reason") == "output_mismatch" or stop == "output_mismatch":
            eval_st, dec_code, dec_label = "regression", "output_mismatch", "输出不一致，拒绝候选策略"
        elif last_outcome == "accept":
            eval_st = "accept"
            dec_code = "adopt_candidate"
            dec_label = "已采纳更优配置并更新最佳基线"
        elif last_outcome == "provisional_accept":
            eval_st = "accept"
            dec_code = "provisional_adopt"
            dec_label = "探索暂优（待正式验证）"
        elif last_accepted is not None:
            win_round = last_accepted.get("round")
            if last_accepted.get("outcome") == "accept":
                eval_st = "accept"
                dec_code = "adopt_candidate"
                dec_label = f"已采纳更优配置并更新最佳基线（第 {win_round} 轮胜出）"
            else:
                eval_st = "accept"
                dec_code = "provisional_adopt"
                dec_label = f"探索暂优（第 {win_round} 轮胜出，待正式验证）"
        else:
            eval_st, dec_code, dec_label = _classify_baseline_retention(
                state, last_round, comparison_summary, stop, stop_text,
            )

        guard = GUARD_REASONS.get(last_round.get("reason") if last_round else stop)
        if state.get("scoring") == "balanced_v1" and stop in ("screen_no_gain", "screen_no_eligible_candidate"):
            guard = stop_text
        sel_note = None
        if isinstance(selected, dict) and selected.get("id"):
            sel_reason = selected.get("reason")
            sel_note = f"{selected['id']} · {sel_reason}" if sel_reason else str(selected["id"])
        loop_stages = {
            "collect": {"status": _collection_status(opt_channels), "note": f"共 {len(runs)} 次子实验", "channels": opt_channels},
            "diagnose": {"status": "ok" if rounds else "warning", "note": f"已完成 {current_round - int(not last_round_evaluated)} 轮对照"},
            "strategy": {"status": "proposed" if rounds else "insufficient_data",
                         "note": (sel_note or
                                  last_window.get("reason") or (state.get("options") or {}).get("strategy") or "adaptive_lru")},
            "controller": {"status": opt_status_str, "note": stop_text or f"{current_round}/{max_rounds} 轮"},
            "evaluate": {"status": eval_st, "note": dec_label},
            "report": {"status": "ready" if has_report_md else "pending", "note": "闭环报告已归档" if has_report_md else "等待报告"},
        }
        decision = {
            "decision": dec_code,
            "label": dec_label,
            "summary": (stop_text if dec_code == "run_incomplete" else guard) or last_window.get("reason")
                       or (display_rounds and display_rounds[-1]["reason_label"]) or stop_text or dec_label,
            "next_action": ("inspect_mismatch" if dec_code == "output_mismatch" else
                            "resume" if opt_status_str in ("paused", "interrupted", "failed") else "review_report"),
        }

    if is_running and active_run is None:
        live_ids = [r.get("run_id") for r in runs if r.get("status") in LIVE_STATUSES and r.get("run_id")]
        active_run = next(iter(_load_run_manifests(Path(results_root), live_ids[-1:]).values()), None)
    progress = optimization_progress(state, active_run if is_running else None)

    best_cfg = state.get("best_config") or {}
    opt_dir = hist_file.parent

    def _mean_summary(summaries: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        numeric_keys = (
            "client_ttft_ms_p50",
            "client_ttft_ms_p95",
            "client_e2e_ms_p50",
            "client_e2e_ms_p95",
            "client_tpot_estimate_ms_p50",
            "client_tpot_estimate_ms_p95",
            "successful_output_tokens_per_second",
            "successful_requests_per_second",
            "avg_prompt_tokens",
            "avg_completion_tokens",
        )
        for key in numeric_keys:
            vals = [_finite_number(s.get(key)) for s in summaries if isinstance(s, dict)]
            vals = [v for v in vals if v is not None]
            out[key] = sum(vals) / len(vals) if vals else None
        comp_rates = [_output_completeness_rate(s) for s in summaries if isinstance(s, dict)]
        comp_rates = [v for v in comp_rates if v is not None]
        out["output_completeness_rate"] = round(sum(comp_rates) / len(comp_rates), 6) if comp_rates else None
        short_flags = [_is_short_probe_like(s) for s in summaries if isinstance(s, dict)]
        short_flags = [v for v in short_flags if v is not None]
        if short_flags:
            out["is_short_probe_like"] = all(short_flags)
        elif out["avg_completion_tokens"] is not None:
            out["is_short_probe_like"] = out["avg_completion_tokens"] <= 4
        else:
            out["is_short_probe_like"] = None
        return out

    baseline_metrics: dict[str, float | None] | None = None
    current_metrics: dict[str, float | None] | None = None
    metric_changes: list[dict[str, Any]] = []
    config_diff: list[dict[str, Any]] = []

    if last_round:
        pairs = last_round.get("pairs") or []
        base_summaries = [
            (p.get("baseline") or {}).get("request_summary")
            for p in pairs
            if isinstance(p, dict) and isinstance((p.get("baseline") or {}).get("request_summary"), dict)
        ]
        cand_summaries = [
            (p.get("candidate") or {}).get("request_summary")
            for p in pairs
            if isinstance(p, dict) and isinstance((p.get("candidate") or {}).get("request_summary"), dict)
        ]
        if base_summaries:
            baseline_metrics = _mean_summary(base_summaries)
        if cand_summaries:
            current_metrics = _mean_summary(cand_summaries)
        if baseline_metrics and current_metrics:
            metric_changes = [
                row
                for row in build_metric_changes(
                    baseline_metrics,
                    current_metrics,
                    scope=f"round-{last_round.get('round', len(rounds))}",
                )
                if row["baseline"] is not None or row["current"] is not None
            ]
        if last_round.get("baseline_config") and last_round.get("candidate_config"):
            config_diff = build_config_diff(last_round.get("baseline_config"), last_round.get("candidate_config"))

    if not current_metrics and not baseline_metrics:
        initial_summary = (state.get("initial") or {}).get("request_summary")
        if not isinstance(initial_summary, dict):
            completed_runs = [r for r in runs if r.get("status") == "completed" and r.get("run_id")]
            target_run = next((r for r in completed_runs if r.get("role") == "initial"), completed_runs[-1] if completed_runs else None)
            if target_run:
                rid = target_run["run_id"]
                if isinstance(rid, str) and rid and "/" not in rid and "\\" not in rid and not rid.startswith("."):
                    initial_summary = _read_json(Path(results_root) / rid / "request_summary.json", cached=True)
        if isinstance(initial_summary, dict):
            current_metrics = _mean_summary([initial_summary])

    provisional_cfg = state.get("exploration_config") or state.get("provisional_config")
    is_exploration = bool(
        state.get("quick_explore") or state.get("exploration")
        or (state.get("options") or {}).get("quick_explore")
        or (state.get("options") or {}).get("exploration")
    )
    shown_cfg = provisional_cfg if (is_exploration and isinstance(provisional_cfg, dict)) else best_cfg
    # Metrics on the task header must come from the configuration shown there.
    retained = []
    for step in reversed(rounds):
        if step.get("evaluated") is False or step.get("outcome") not in ("accept", "provisional_accept"):
            continue
        cfg = step.get("candidate_config") or {}
        if cfg and all(shown_cfg.get(k) == v for k, v in cfg.items()):
            retained = [p["candidate"] for p in step.get("pairs", []) if p.get("candidate")]
            if retained:
                break
    initial = state.get("initial") or {}
    if not retained and initial.get("config") == shown_cfg and initial.get("request_summary"):
        retained = [initial]
    display_metrics = _mean_summary([r.get("request_summary") for r in retained])
    if not retained and not last_round and not initial:
        display_metrics = current_metrics or {}
    screens = [dict(round=g["round"], selected_run_id=g.get("selected_run_id"), plan=g.get("plan"),
                    trials=[dict(config=t["config"], gain_pct=t.get("gain_pct"), score_pct=t.get("score_pct"),
                                 phase_gains=t.get("phase_gains"), reason_label=reasons.get(t.get("screening_reason")),
                                 reason=t.get("screening_reason"), source=t.get("reason"),
                                 run_id=(t.get("candidate") or {}).get("run_id"))
                            for t in g["trials"]]) for g in state.get("screens", [])]
    timing_summary = _build_optimization_timing_summary(Path(results_root), runs)
    decision_mode = (
        state.get("decision_mode")
        or (state.get("options") or {}).get("decision_mode")
        or "active_explore"
    )
    diagnostics_list = state.get("diagnostics") or []
    blocked_diags = [
        d for d in diagnostics_list
        if isinstance(d, dict) and d.get("kind") == "output_protection_blocked"
    ]
    output_protection = {
        "enforced": True,
        "auto_mutation_disabled": True,
        "blocked_diagnostics": len(blocked_diags),
    }
    opt_issues: list[dict[str, Any]] = []
    if blocked_diags or stop == "output_incomplete_or_truncated":
        comp_rate = display_metrics.get("output_completeness_rate")
        if comp_rate is None:
            comp_rate = _output_completeness_rate(initial.get("request_summary"))
        if comp_rate is None:
            for d in blocked_diags:
                val = _finite_number(d.get("output_completeness_rate") if "output_completeness_rate" in d else d.get("completeness_rate"))
                if val is not None:
                    comp_rate = val
                    break
        prot_sev = "critical" if (comp_rate is not None and comp_rate < 0.5) else "warning"
        comp_desc = f"当前输出完整率为 {comp_rate * 100:.1f}%" if comp_rate is not None else "检测到模型输出不完整或被截断"
        opt_issues.append(_issue(
            prot_sev,
            "output_protection",
            "模型输出保护已拦截（输出不完整或被截断）",
            f"{comp_desc}，优化流程已停止推进。系统未自动改写任何推理参数，请手动调大 max_tokens 或关闭思考模式（disable_thinking）后重试。",
            comp_rate,
        ))
    opt_workload_cat = workload_category(shown_cfg.get("workload_path"))
    return {
        "kind": "optimization",
        "issues": opt_issues,
        "screens": screens,
        "retained_run_ids": [r["run_id"] for r in retained if r.get("run_id")],
        "run_budget": {"used": len(runs), "limit": (state.get("options") or {}).get("max_runs")},
        "id": task_id,
        "progress_pct": progress["pct"],
        "progress": progress,
        "quick_explore": is_exploration,
        "exploration": is_exploration,
        "decision_mode": decision_mode,
        "comparison_summary": comparison_summary,
        "offline_replays": state.get("offline_replays") or [],
        "output_protection": output_protection,
        "timing_summary": timing_summary,
        "basic": {
            "id": task_id,
            "status": opt_status_str,
            "policy": shown_cfg.get("policy") or "gpu_only",
            "strategy_id": (state.get("options") or {}).get("strategy") or "adaptive_lru",
            "strategy_name": strategy_display_name(shown_cfg.get("policy")),
            "gpu_policy": shown_cfg.get("gpu_policy", "gpu_lru"),
            "concurrency": shown_cfg.get("concurrency", 1),
            "trace_profile": shown_cfg.get("trace_profile", "sampling"),
            "gpu_kv_blocks": shown_cfg.get("gpu_kv_blocks"),
            "cpu_kv_blocks": shown_cfg.get("cpu_kv_blocks"),
            "ttft_p50_ms": display_metrics.get("client_ttft_ms_p50"),
            "ttft_p95_ms": display_metrics.get("client_ttft_ms_p95"),
            "e2e_p50_ms": display_metrics.get("client_e2e_ms_p50"),
            "e2e_p95_ms": display_metrics.get("client_e2e_ms_p95"),
            "tpot_p50_ms": display_metrics.get("client_tpot_estimate_ms_p50"),
            "tpot_p95_ms": display_metrics.get("client_tpot_estimate_ms_p95"),
            "throughput_tok_s": display_metrics.get("successful_output_tokens_per_second"),
            "throughput_req_s": display_metrics.get("successful_requests_per_second"),
            "avg_prompt_tokens": display_metrics.get("avg_prompt_tokens"),
            "avg_completion_tokens": display_metrics.get("avg_completion_tokens"),
            "output_completeness_rate": display_metrics.get("output_completeness_rate"),
            "output_consistency_rate": _output_consistency_rate(rounds),
            "is_short_probe_like": _is_short_probe_like(
                display_metrics,
                workload_cat=opt_workload_cat,
                max_tokens=shown_cfg.get("max_tokens"),
            ),
            "workload_category": opt_workload_cat,
            "final_decision": decision,
        },
        "round_progress": {
            "current_round": current_round,
            "minimum_ttft_gain_pct": None if state.get("scoring") else threshold,
            "minimum_score_pct": state.get("minimum_score_pct"),
            "stop_label": stop_text,
            "max_rounds": max_rounds,
            "completed_runs": len([r for r in runs if r.get("status") == "completed"]),
            "total_runs": len(runs),
            "stop_reason": state.get("stop_reason"),
            "last_outcome": last_outcome,
            "paired_ttft_p95_gain_pct": (last_round or {}).get("paired_ttft_p95_gain_pct"),
            "baseline_done": progress["baseline_done"],
            "completed_slots": progress["completed_slots"],
            "total_slots": progress["total_slots"],
            "round_fraction": progress["round_fraction"],
        },
        "loop_stages": loop_stages,
        "rounds": display_rounds,
        "diagnostics": state.get("diagnostics") or [],
        "unexecuted_actions": state.get("unexecuted_actions") or [],
        "last_window": last_window,
        "best_config": best_cfg,
        "exploration_config": provisional_cfg if isinstance(provisional_cfg, dict) else None,
        "exploration_source_run_id": state.get("exploration_source_run_id"),
        "provisional_config": provisional_cfg if isinstance(provisional_cfg, dict) else None,
        "config_diff": config_diff,
        "metric_changes": metric_changes,
        "urls": {
            "report_md": f"/api/v1/optimizations/{task_id}/files/report.md",
            "report_md_available": has_report_md,
            "report_html": f"/api/v1/optimizations/{task_id}/files/report.html",
            "report_html_available": (opt_dir / "report.html").is_file(),
            "decision_json": f"/api/v1/optimizations/{task_id}",
        },
    }


def _comparability_group(cfg: dict[str, Any]) -> tuple[str, str]:
    """Build a comparability group key and readable label for fair historical ranking."""
    model_name = Path(str(cfg.get("model_path") or "")).name or "unknown"
    workload_name = Path(str(cfg.get("workload_path") or "")).name or "unknown"
    category = workload_category(cfg.get("workload_path"))
    req = cfg.get("requests")
    conc = cfg.get("concurrency")
    max_tok = cfg.get("max_tokens")
    max_len = cfg.get("max_model_len")
    gpu_blk = cfg.get("gpu_kv_blocks")
    key = f"{model_name}|{workload_name}|cat={category}|req={req}|conc={conc}|tok={max_tok}|len={max_len}|gpu={gpu_blk}"
    label = f"{model_name} · {workload_name} [{category}] · req={req} · conc={conc} · gpu={gpu_blk} · tok={max_tok}/len={max_len}"
    if cfg.get("disable_thinking"):
        key += "|thinking=off"
        label += " · 关闭思考"
    return key, label


def _trend_task(root, task):
    """Index one controller checkpoint per visible task. Do not trust a manifest path."""
    from tools.results import history_path

    if not isinstance(task, str) or not task.startswith("opt-"):
        return {}, {}
    try:
        state = _read_json(history_path(root, task), cached=True) or {}
    except (OSError, ValueError):
        return {}, {}
    if state.get("optimization_id") != task:
        return {}, {}
    runs, rounds = state.get("runs"), state.get("rounds")
    if not isinstance(runs, list) or not isinstance(rounds, list):
        return {}, {}
    members = {r["run_id"]: r for r in runs if isinstance(r, dict) and isinstance(r.get("run_id"), str)}
    steps = {s["round"]: s for s in rounds if isinstance(s, dict) and type(s.get("round")) is int}
    return members, steps


def _trend_role(task, member, steps):
    role = member.get("role")
    n = member.get("round")
    info = {"id": task, "role": role, "round": n, "repeat": member.get("repeat")}
    if role in ("screen_candidate", "screen_baseline"):
        return dict(info, label="试跑候选" if role == "screen_candidate" else "试跑基线", code="insufficient_data")
    labels = {"initial": "初始基线", "initial_rebuilt": "重建基线",
              "diagnostic_pressure": "压力诊断", "baseline": "基线对照"}
    if role in ("initial", "initial_rebuilt", "diagnostic_pressure", "baseline"):
        return dict(info, label=labels[role], code="baseline")
    if role != "candidate" or type(n) is not int:
        return None
    step = steps.get(n, {})
    outcome = step.get("outcome")
    if outcome == "incomplete" or (outcome == "rollback" and step.get("evaluated") is False):
        return dict(info, label="对照未完成", code="insufficient_data")
    # A finished child can precede the controller's next checkpoint.
    labels = {"running": ("候选验证中", "running"), "paused": ("验证暂停", "insufficient_data"),
              "provisional_accept": ("探索通过，待复验", "insufficient_data"),
              "inconclusive": ("证据不足", "insufficient_data"),
              "stop": ("停止验证", "insufficient_data")}
    label, code = labels.get(outcome, ("待判定", "insufficient_data")) if isinstance(outcome, str) else ("待判定", "insufficient_data")
    pairs = step.get("pairs")
    if outcome in ("accept", "rollback") and isinstance(pairs, list):
        for i, pair in enumerate(pairs):
            candidate = pair.get("candidate") if isinstance(pair, dict) else None
            if not isinstance(candidate, dict) or candidate.get("run_id") != member["run_id"]:
                continue
            label, code = ("已采纳", "accept") if outcome == "accept" else ("已回退", "reject_candidate")
            gains = step.get("paired_ttft_p95_gain_pct")
            if isinstance(gains, list) and i < len(gains):
                info["gain_pct"] = _finite_number(gains[i])
            break
    return dict(info, label=label, code=code)


def build_recent_trend(
    results_root: Path | str,
    limit: int = 10,
    group_by: str | None = None,
    comparability_group: str | None = None,
    optimization_id: str | None = None,
) -> dict[str, Any]:
    """Build a baseline-indexed quantitative score trend within a comparable experiment group."""
    root = Path(results_root)
    capped = max(1, min(30, int(limit)))
    allowed_groups = {"gpu_kv_blocks", "cpu_kv_blocks", "concurrency", "policy", "gpu_policy"}
    active_group_by = group_by if group_by in allowed_groups else None
    candidates: list[dict[str, Any]] = []
    excluded_reasons: dict[str, int] = {}
    excluded_count = 0
    if root.is_dir():
        for folder in sorted(root.iterdir()):
            if folder.is_symlink() or not folder.is_dir() or folder.name.startswith("."):
                continue
            manifest = _read_json(folder / "manifest.json", cached=True)
            if not manifest or not isinstance(manifest.get("config"), dict):
                continue
            if optimization_id and manifest.get("optimization_id") != optimization_id:
                continue
            st = manifest.get("status") or "unknown"
            if st != "completed":
                excluded_count += 1
                excluded_reasons[st] = excluded_reasons.get(st, 0) + 1
                continue
            summary = _read_json(folder / "request_summary.json", cached=True) or {}
            e2e = _finite_number(summary.get("client_e2e_ms_p95"))
            ttft = _finite_number(summary.get("client_ttft_ms_p95"))
            tps = _finite_number(summary.get("successful_output_tokens_per_second"))
            if e2e is None and ttft is None and tps is None:
                excluded_count += 1
                excluded_reasons["missing_summary"] = excluded_reasons.get("missing_summary", 0) + 1
                continue
            cfg = manifest.get("config") or {}
            comp_key, comp_label = _comparability_group(cfg)
            wl_cat = workload_category(cfg.get("workload_path"))
            total_rec = summary.get("requests") or 0
            succ_rec = summary.get("successful_requests") or 0
            success_rate = (succ_rec / total_rec) if total_rec > 0 else 1.0
            candidates.append({
                "_folder": folder,
                "_task": manifest.get("optimization_id"),
                "run_id": manifest.get("run_id") or folder.name,
                "created_at_utc": manifest.get("created_at_utc") or "",
                "policy": cfg.get("policy") or "gpu_only",
                "gpu_policy": cfg.get("gpu_policy", "gpu_lru"),
                "strategy_name": strategy_display_name(cfg.get("policy")),
                "trace_profile": cfg.get("trace_profile", "sampling"),
                "workload_category": wl_cat,
                "gpu_kv_blocks": cfg.get("gpu_kv_blocks"),
                "cpu_kv_blocks": cfg.get("cpu_kv_blocks"),
                "requests": cfg.get("requests"),
                "concurrency": cfg.get("concurrency"),
                "max_tokens": cfg.get("max_tokens"),
                "max_model_len": cfg.get("max_model_len"),
                "comparability_group": comp_key,
                "comparability_label": comp_label,
                "e2e_p95_ms": e2e,
                "ttft_p95_ms": ttft,
                "throughput_tok_s": tps,
                "success_rate": success_rate,
            })

    candidates.sort(key=lambda r: (r["created_at_utc"], r["run_id"]))
    if not candidates:
        return {
            "count": 0,
            "excluded_count": excluded_count,
            "excluded_reasons": excluded_reasons,
            "group_by": active_group_by,
            "grouped_summary": [],
            "comparability_group": None,
            "comparability_label": None,
            "comparability_groups": [],
            "other_groups_count": 0,
            "baseline_run_id": None,
            "best_run_id": None,
            "best_score": None,
            "latest_score": None,
            "latest_vs_baseline_pct": None,
            "formula": "仅在相同模型/负载/请求数/并发/容量/长度条件内，以首个完成实验为基准 100 分（E2E 45% + TTFT 25% + 吞吐 30%，乘以成功率）",
            "items": [],
        }

    comp_buckets: dict[str, list[dict[str, Any]]] = {}
    for row in candidates:
        comp_buckets.setdefault(row["comparability_group"], []).append(row)
    comparability_groups = [
        {
            "key": key,
            "label": rows[-1]["comparability_label"],
            "workload_category": rows[-1]["workload_category"],
            "count": len(rows),
            "latest_run_id": rows[-1]["run_id"],
            "latest_at_utc": rows[-1]["created_at_utc"],
        }
        for key, rows in comp_buckets.items()
    ]
    comparability_groups.sort(key=lambda g: (g["latest_at_utc"], g["latest_run_id"]), reverse=True)
    if comparability_group and comparability_group in comp_buckets:
        active_comp_key = comparability_group
    else:
        active_comp_key = candidates[-1]["comparability_group"]
    group_rows = comp_buckets[active_comp_key]
    active_comp_label = group_rows[-1]["comparability_label"]
    other_groups_count = len(candidates) - len(group_rows)
    recent = group_rows[-capped:]
    tasks = {}
    for row in recent:
        record = _read_json(row["_folder"] / "decision_record.json", cached=True) or {}
        dec = record.get("final_decision") or {}
        row["decision_label"] = dec.get("label") or "已完成"
        row["decision_code"] = dec.get("decision") or "keep_baseline"
        task = row["_task"]
        if isinstance(task, str) and task and row["_folder"].name == row["run_id"]:
            if task not in tasks:
                tasks[task] = _trend_task(root, task)
            members, steps = tasks[task]
            member = members.get(row["run_id"])
            if member:
                row["optimization"] = _trend_role(task, member, steps)
                if row["optimization"]:
                    row["decision_label"] = row["optimization"]["label"]
                    row["decision_code"] = row["optimization"]["code"]

    ref = recent[0]
    ref_e2e = next((r["e2e_p95_ms"] for r in recent if r["e2e_p95_ms"] not in (None, 0.0)), None)
    ref_ttft = next((r["ttft_p95_ms"] for r in recent if r["ttft_p95_ms"] not in (None, 0.0)), None)
    ref_tps = next((r["throughput_tok_s"] for r in recent if r["throughput_tok_s"] not in (None, 0.0)), None)

    prev_score: float | None = None
    items: list[dict[str, Any]] = []
    for idx, row in enumerate(recent, start=1):
        weighted_sum = 0.0
        weight_total = 0.0
        if ref_e2e and row["e2e_p95_ms"] not in (None, 0.0):
            weighted_sum += 0.45 * (ref_e2e / row["e2e_p95_ms"] * 100.0)
            weight_total += 0.45
        if ref_ttft and row["ttft_p95_ms"] not in (None, 0.0):
            weighted_sum += 0.25 * (ref_ttft / row["ttft_p95_ms"] * 100.0)
            weight_total += 0.25
        if ref_tps and row["throughput_tok_s"] is not None:
            weighted_sum += 0.30 * (row["throughput_tok_s"] / ref_tps * 100.0)
            weight_total += 0.30
        score = round((weighted_sum / weight_total) * row["success_rate"], 1) if weight_total > 0 else None
        vs_base = round(score - 100.0, 1) if score is not None else None
        vs_prev = round((score - prev_score) / prev_score * 100.0, 1) if (score is not None and prev_score not in (None, 0.0)) else None
        if score is not None:
            prev_score = score
        items.append({
            "index": idx,
            "run_id": row["run_id"],
            "created_at_utc": row["created_at_utc"],
            "short_label": f"#{idx} {row['policy']}",
            "policy": row["policy"],
            "gpu_policy": row["gpu_policy"],
            "strategy_name": row["strategy_name"],
            "trace_profile": row["trace_profile"],
            "workload_category": row["workload_category"],
            "gpu_kv_blocks": row["gpu_kv_blocks"],
            "cpu_kv_blocks": row["cpu_kv_blocks"],
            "requests": row["requests"],
            "concurrency": row["concurrency"],
            "e2e_p95_ms": row["e2e_p95_ms"],
            "ttft_p95_ms": row["ttft_p95_ms"],
            "throughput_tok_s": row["throughput_tok_s"],
            "composite_score": score,
            "delta_vs_base_pct": vs_base,
            "delta_vs_prev_pct": vs_prev,
            "decision_label": row["decision_label"],
            "decision_code": row["decision_code"],
            **({"optimization": row["optimization"]} if row.get("optimization") else {}),
        })

    grouped_summary: list[dict[str, Any]] = []
    if active_group_by:
        buckets: dict[Any, list[dict[str, Any]]] = {}
        for item in items:
            buckets.setdefault(item.get(active_group_by), []).append(item)
        for val, grp in buckets.items():
            scores_g = [x["composite_score"] for x in grp if x["composite_score"] is not None]
            e2e_g = [x["e2e_p95_ms"] for x in grp if x["e2e_p95_ms"] is not None]
            ttft_g = [x["ttft_p95_ms"] for x in grp if x["ttft_p95_ms"] is not None]
            tps_g = [x["throughput_tok_s"] for x in grp if x["throughput_tok_s"] is not None]
            grouped_summary.append({
                "value": val,
                "count": len(grp),
                "avg_score": round(sum(scores_g) / len(scores_g), 1) if scores_g else None,
                "avg_e2e_p95_ms": round(sum(e2e_g) / len(e2e_g), 1) if e2e_g else None,
                "avg_ttft_p95_ms": round(sum(ttft_g) / len(ttft_g), 1) if ttft_g else None,
                "avg_throughput_tok_s": round(sum(tps_g) / len(tps_g), 1) if tps_g else None,
            })
        grouped_summary.sort(
            key=lambda g: (
                (0, g["value"])
                if isinstance(g["value"], (int, float)) and not isinstance(g["value"], bool)
                else (1, str(g["value"] if g["value"] is not None else ""))
            )
        )

    scored = [item for item in items if item["composite_score"] is not None]
    best = max(scored, key=lambda x: x["composite_score"]) if scored else None
    latest = scored[-1] if scored else None
    previous = scored[-2] if len(scored) >= 2 else None
    return {
        "count": len(items),
        "excluded_count": excluded_count,
        "excluded_reasons": excluded_reasons,
        "group_by": active_group_by,
        "grouped_summary": grouped_summary,
        "comparability_group": active_comp_key,
        "comparability_label": active_comp_label,
        "comparability_groups": comparability_groups,
        "other_groups_count": other_groups_count,
        "baseline_run_id": ref["run_id"],
        "best_run_id": best["run_id"] if best else None,
        "best_score": best["composite_score"] if best else None,
        "latest_run_id": latest["run_id"] if latest else None,
        "previous_run_id": previous["run_id"] if previous else None,
        "latest_score": latest["composite_score"] if latest else None,
        "latest_vs_baseline_pct": latest["delta_vs_base_pct"] if latest else None,
        "latest_vs_previous_pct": latest["delta_vs_prev_pct"] if latest else None,
        "formula": "仅在相同模型/负载/请求数/并发/容量/长度条件内，以首个完成实验为基准 100 分（E2E 45% + TTFT 25% + 吞吐 30%，乘以成功率）",
        "items": items,
    }


def _default_optimization_options() -> dict[str, Any]:
    return {
        "max_runs": 12,
        "screen_candidates": 2,
        "auto_token_limit": 0,
        "max_rounds": 3,
        "repetitions": 3,
        "budgets": [72, 96],
        "threshold": 5,
        "strategy": "adaptive_multi",
        "window_seconds": 60,
        "live": True,
        "decision_mode": "active_explore",
        "use_offline_replay": True,
    }


def load_launch_preset(results_root: Path | str) -> dict[str, Any]:
    path = Path(results_root) / ".launch_preset.json"
    saved = _read_json(path, cached=True)
    if saved and saved.get("mode") in ("single", "fixed_comparison", "long_auto_loop"):
        saved.setdefault("optimization_options", _default_optimization_options())
        return saved
    return {
        "mode": "fixed_comparison",
        "run_config": {
            "policy": "gpu_only",
            "gpu_policy": "gpu_lru",
            "requests": 6,
            "concurrency": 1,
            "warmup": 1,
            "max_tokens": 32,
            "gpu_kv_blocks": 65,
            "cpu_kv_blocks": 0,
            "trace_profile": "sampling",
            "seed": 0,
        },
        "comparison_config": {
            "policies": ["gpu_only", "cpu_lru"],
            "trace_profiles": ["off", "sampling"],
            "repetitions": 3,
            "cpu_kv_blocks": 72,
            "order_seed": 42,
        },
        "optimization_options": _default_optimization_options(),
    }


def save_launch_preset(results_root: Path | str, payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Preset payload must be a JSON object")
    mode = payload.get("mode", "fixed_comparison")
    if mode not in ("single", "fixed_comparison", "long_auto_loop"):
        raise ValueError("mode must be single, fixed_comparison, or long_auto_loop")
    run_cfg = payload.get("run_config")
    cmp_cfg = payload.get("comparison_config", {})
    opt_cfg = payload.get("optimization_options", _default_optimization_options())
    if not isinstance(run_cfg, dict) or not isinstance(cmp_cfg, dict) or not isinstance(opt_cfg, dict):
        raise ValueError("run_config, comparison_config, and optimization_options must be JSON objects")
    from app.optimization import Options
    from app.comparisons import validate_request
    from tools.run_experiment import validate_config
    # Presets may be partial and portable across machines. Resolve paths at launch.
    def with_defaults(config):
        if not isinstance(config, dict):
            raise ValueError("base_config must be an object")
        if config.get("policy", "gpu_only") != "gpu_only":
            return {"cpu_kv_blocks": 72, **config}
        return config

    validate_config(with_defaults(run_cfg), check_paths=False)
    base = cmp_cfg.get("base_config", run_cfg if mode == "fixed_comparison" else {})
    if mode != "fixed_comparison" and base == run_cfg:
        base = {}
    validate_request({**cmp_cfg, "base_config": with_defaults(base)}, preset=True)
    Options.model_validate(opt_cfg)
    preset = {
        "mode": mode,
        "updated_at_utc": utc_now(),
        "run_config": run_cfg,
        "comparison_config": cmp_cfg,
        "optimization_options": opt_cfg,
    }
    target = Path(results_root) / ".launch_preset.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    _write_json(target, preset)
    return preset
