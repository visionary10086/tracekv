"""Unified strategy decision record shared across CLI, Web backend, and reports."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from contracts.platform import DecisionRecord
from contracts.cache import CPU_POLICIES
from contracts.schema import utc_now
from policy.interface import STRATEGIES

STRATEGY_NAMES = {item["id"]: item["name"] for item in STRATEGIES}

CONFIG_FIELDS = (
    ("policy", "缓存策略"),
    ("gpu_kv_blocks", "GPU KV 块预算"),
    ("cpu_kv_blocks", "CPU KV 块预算"),
    ("trace_profile", "采集档位"),
    ("requests", "正式请求数"),
    ("concurrency", "并发数"),
    ("warmup", "预热请求数"),
    ("max_tokens", "最大生成 token"),
    ("seed", "随机种子"),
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

CPU_CONTENTION_BOTTLENECKS = {
    "HOST_SCHEDULING_CONTENTION",
    "CPU_PREEMPTION_CONTENTION",
    "FUTEX_LOCK_CONTENTION",
}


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


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def extract_effective_params(config: dict[str, Any] | None) -> dict[str, Any]:
    cfg = config or {}
    return {field: cfg.get(field) for field, _ in CONFIG_FIELDS if field in cfg}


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
        before = baseline_config.get(field)
        after = current_config.get(field)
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
    defer_cpu = "DEFER_CACHE_TUNING" in advice.get("reason_codes", []) or (
        diag_bottleneck in CPU_CONTENTION_BOTTLENECKS and not changed
    )
    if defer_cpu:
        decision_code, label, next_action = "defer_for_cpu_contention", "先做 CPU 竞争对照，暂缓调整缓存", "compare_cpu_contention"
    elif changed:
        decision_code = "propose_candidate_policy"
        label = f"建议下一轮试验 {strategy_display_name(strategy_id)}"
        next_action = f"compare_{strategy_id}"
    else:
        decision_code, label, next_action = "keep_baseline", "保留当前策略配置", "observe"

    snap_kv = (snapshot or {}).get("kv") or {}
    snap_sys = (snapshot or {}).get("system") or {}
    current_metrics = {
        "prefix_hit_ratio": _finite_number(snap_kv.get("prefix_hit_ratio")),
    }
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
        "metric_changes": build_metric_changes({}, current_metrics, scope="snapshot"),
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
            old_manifest = _read_json(source_dir / "manifest.json")
            baseline_cfg = (old_manifest or {}).get("config")
        baseline_summary = _read_json(source_dir / "request_summary.json")
        baseline_monitoring = _read_json(source_dir / "kv_monitoring.json")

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

    if status != "completed":
        decision_code = "run_incomplete"
        decision_label = "实验未完成，暂不作出策略结论"
        decision_summary = f"当前实验状态为 {status or 'unknown'}，保留配置与已采样本供排查。"
        next_action = "inspect_failure"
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
    elif diag_primary in CPU_CONTENTION_BOTTLENECKS and not next_patch:
        decision_code = "defer_for_cpu_contention"
        decision_label = "先做 CPU 竞争对照，暂缓调整缓存"
        decision_summary = "诊断证据指向 CPU 调度竞争或同步阻塞，建议先执行可控 CPU 竞争对照，暂缓更改 KV 缓存预算。"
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
        decision_code = "keep_baseline"
        decision_label = "维持当前基线配置"
        decision_summary = "当前观测未要求切换缓存策略，建议保持基线或在需要时执行多轮对照。"
        next_action = "observe"
        apply_mode = "next_run"

    limitations = list((monitoring or {}).get("limitations") or [])
    if not limitations:
        limitations = [
            "单次运行结果不建立因果关系，策略收益结论需要固定预算与负载下的多轮随机对照。",
        ]

    record = {
        "schema_version": "1.0",
        "record_kind": "run",
        "record_id": manifest["run_id"],
        "run_id": manifest["run_id"],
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
            "recommended_next_config": next_patch or None,
            "requires_comparison": True,
            "causality_established": False,
            "comparability_ok": comparability_ok,
            "reasons": reason_codes,
        },
    }
    return DecisionRecord.model_validate(record).model_dump()


def build_comparison_decision_record(
    manifest: dict[str, Any],
    summary: dict[str, Any],
) -> dict[str, Any]:
    cfg = manifest.get("config") or {}
    base_cfg = cfg.get("base_config") or {}
    cells = summary.get("cells") or {}
    policies = cfg.get("policies") or sorted({c.get("policy") for c in cells.values() if c.get("policy")})
    candidate_policy = "cpu_lru" if "cpu_lru" in policies else (policies[-1] if policies else "cpu_lru")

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
    primary_key, primary_cell = primary_entry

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

    record = {
        "schema_version": "1.0",
        "record_kind": "comparison",
        "record_id": manifest["comparison_id"],
        "run_id": None,
        "comparison_id": manifest["comparison_id"],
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
                "gpu_kv_blocks": base_cfg.get("gpu_kv_blocks"),
                "cpu_kv_blocks": cfg.get("cpu_kv_blocks", 72) if decision_code == "adopt_candidate" else 0,
            } if base_cfg.get("gpu_kv_blocks") is not None else None,
            "requires_comparison": True,
            "causality_established": False,
            "comparability_ok": comparability_ok,
            "reasons": [result_code.upper()],
        },
    }
    return DecisionRecord.model_validate(record).model_dump()


def write_decision_record(folder: Path | str, record: dict[str, Any]) -> Path:
    validated = DecisionRecord.model_validate(record).model_dump()
    target = Path(folder) / "decision_record.json"
    _write_json(target, validated)
    return target


def load_run_decision_record(folder: Path | str) -> dict[str, Any] | None:
    out = Path(folder)
    saved = _read_json(out / "decision_record.json")
    if saved is not None:
        return saved
    manifest = _read_json(out / "manifest.json")
    if manifest is None or "config" not in manifest:
        return None
    analysis = _read_json(out / "analysis.json") or {}
    summary = _read_json(out / "request_summary.json") or analysis.get("summary")
    diagnosis = _read_json(out / "bottleneck_diagnosis.json") or analysis.get("diagnosis")
    monitoring = _read_json(out / "kv_monitoring.json") or analysis.get("kv_monitoring")
    assessment = analysis.get("recommendation_assessment")
    return build_run_decision_record(out, manifest, summary, diagnosis, monitoring, assessment)


def load_comparison_decision_record(folder: Path | str) -> dict[str, Any] | None:
    comp_dir = Path(folder)
    saved = _read_json(comp_dir / "decision_record.json")
    if saved is not None:
        return saved
    manifest = _read_json(comp_dir / "manifest.json")
    summary = _read_json(comp_dir / "summary.json")
    if manifest is None or summary is None:
        return None
    return build_comparison_decision_record(manifest, summary)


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
    if decision_code in ("adopt_candidate",):
        return "accept"
    if decision_code in ("keep_baseline", "keep"):
        return "keep"
    if decision_code in ("reject_candidate", "output_mismatch"):
        return "regression"
    if decision_code in ("insufficient_data", "incomparable", "requires_repeated_comparison", "defer_for_cpu_contention"):
        return "insufficient_data"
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
    if s in ("unavailable", "warning"):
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
    srcs = sources or {}
    ext_ebpf = bool(((telemetry or {}).get("sources") or {}).get("ebpf"))

    sched_raw = (srcs.get("sched") or {}).get("status")
    if ebpf_enabled and ext_ebpf:
        sched_raw = "ok"
    ebpf_status = _norm_channel_state(sched_raw, enabled=ebpf_enabled, is_running=is_running)

    def _sampling_channel(key: str) -> str:
        raw = (srcs.get(key) or {}).get("status")
        if raw is None and any_sampling and not srcs:
            return "running" if is_running else "ok"
        return _norm_channel_state(raw, enabled=any_sampling, is_running=is_running)

    return {
        "ebpf": {"label": "eBPF 内核", "status": ebpf_status},
        "gpu": {"label": "GPU NVML", "status": _sampling_channel("gpu")},
        "system": {"label": "主机 /proc", "status": _sampling_channel("system")},
        "kv": {"label": "vLLM /metrics", "status": _sampling_channel("kv")},
    }


def find_previous_completed_run(results_root: Path | str, run_id: str) -> Path | None:
    """Return the completed run folder immediately preceding run_id."""
    root = Path(results_root)
    if not root.is_dir():
        return None
    completed: list[tuple[str, str, Path]] = []
    for folder in sorted(root.iterdir()):
        if folder.is_symlink() or not folder.is_dir():
            continue
        manifest = _read_json(folder / "manifest.json")
        if not manifest or "config" not in manifest:
            continue
        rid = manifest.get("run_id") or folder.name
        if manifest.get("status") == "completed" or rid == run_id:
            completed.append((manifest.get("created_at_utc") or "", rid, folder))
    completed.sort(key=lambda item: (item[0], item[1]))
    idx = next((i for i, item in enumerate(completed) if item[1] == run_id), None)
    if idx is None:
        return None
    for j in range(idx - 1, -1, -1):
        cand_manifest = _read_json(completed[j][2] / "manifest.json") or {}
        if cand_manifest.get("status") == "completed":
            return completed[j][2]
    return None


def build_run_report_view(
    folder: Path | str,
    baseline_folder: Path | str | None = None,
) -> dict[str, Any] | None:
    """Build a focused view containing only basic metrics, loop stage status, and potential issues."""
    out = Path(folder)
    manifest = _read_json(out / "manifest.json")
    if manifest is None or "config" not in manifest:
        return None
    analysis = _read_json(out / "analysis.json") or {}
    summary = _read_json(out / "request_summary.json") or analysis.get("summary") or {}
    diagnosis = _read_json(out / "bottleneck_diagnosis.json") or analysis.get("diagnosis") or {}
    monitoring = _read_json(out / "kv_monitoring.json") or analysis.get("kv_monitoring") or {}
    telemetry = _read_json(out / "telemetry_summary.json") or analysis.get("telemetry") or {}
    record = load_run_decision_record(out)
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
        if (slo.get("violation") or 0) > 0:
            issues.append(_issue("warning", "slo", f"SLO 违约 {slo['violation']} 条", f"共达标 {slo.get('passed', 0)} / {slo.get('planned_requests', 0)}。", slo["violation"]))
        if (slo.get("unknown") or 0) > 0:
            issues.append(_issue("info", "slo", f"SLO 未知 {slo['unknown']} 条", "缺少延迟或 token usage 统计。", slo["unknown"]))

    sources = manifest.get("sources") or {}
    for src_name, src_state in sources.items():
        s_status = (src_state or {}).get("status")
        if s_status == "failed":
            issues.append(_issue("warning", f"source:{src_name}", f"采集源 {src_name} 失败", src_state.get("error") or "采样过程中断。", s_status))
        elif s_status == "unavailable" and trace_profile != "off" and status != "running":
            if src_name != "sched" or trace_profile == "ebpf":
                issues.append(_issue("info", f"source:{src_name}", f"采集源 {src_name} 不可用", src_state.get("error") or "未获取到有效样本。", s_status))

    for ext_name, ext_state in (telemetry.get("sources") or {}).items():
        if ext_state.get("errors"):
            issues.append(_issue("warning", f"telemetry:{ext_name}", f"外部 {ext_name} 采集报错", "；".join(ext_state["errors"]), len(ext_state["errors"])))
        for grp in ext_state.get("groups") or []:
            if (grp.get("dropped_events") or 0) > 0:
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
        elif f_status == "insufficient_data":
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
        base_manifest = _read_json(base_out / "manifest.json") or {}
        base_summary = _read_json(base_out / "request_summary.json") or {}
        base_monitoring = _read_json(base_out / "kv_monitoring.json") or {}
        if "config" in base_manifest:
            base_cfg = base_manifest.get("config") or {}
            active_diffs = build_config_diff(base_cfg, cfg)
            curr_metrics = _extract_run_metrics(summary, monitoring)
            base_metrics = _extract_run_metrics(base_summary, base_monitoring)
            metrics = build_metric_changes(base_metrics, curr_metrics, scope="run")
            diff_mode = "previous_run"
            compared_baseline_run_id = base_manifest.get("run_id") or base_out.name
    eval_branch = _loop_eval_branch(decision.get("decision", ""))
    collect_ok = trace_profile == "off" or any((v or {}).get("status") == "ok" for v in sources.values())
    recorded_reqs = manifest.get("recorded_requests", summary.get("requests", 0))
    planned_reqs = cfg.get("requests", 0)
    phase_labels = {
        "queued": "队列准备中",
        "starting_server": "加载模型中…",
        "warmup": "预热请求中…",
        "measuring": f"采集中 {recorded_reqs}/{planned_reqs}",
        "stopping": "停止并保存数据…",
        "finished": "实验已结束",
    }
    collect_channels = _build_collect_channels(
        trace_profiles=[trace_profile],
        sources=sources,
        telemetry=telemetry,
        is_running=(status == "running"),
    )
    if status == "running":
        req_pct = round(recorded_reqs / max(1, planned_reqs) * 100) if planned_reqs else 0
        is_starting = phase in ("queued", "starting_server")
        is_warmup = phase == "warmup"
        is_measuring = phase == "measuring"
        is_analyzing = phase in ("stopping", "analyzing")
        vllm_pct = 20 if phase == "queued" else (45 if phase == "starting_server" else (70 if is_warmup else (max(15, min(98, req_pct)) if is_measuring else 100)))
        collect_pct = 0 if is_starting else (25 if is_warmup else (max(15, min(98, req_pct)) if is_measuring else 100))
        diag_pct = 65 if is_analyzing else 0
        eval_pct = 75 if is_analyzing else 0
        rpt_pct = 45 if is_analyzing else 0
        ctrl_pct = max(12, min(95, round(0.15 * 100 if is_starting else (0.30 * 100 if is_warmup else (0.35 + 0.45 * (req_pct / 100)) * 100 if is_measuring else 90))))
        loop_stages = {
            "scheduler": {
                "status": "running" if phase == "queued" else "ok",
                "note": "排队下发中" if phase == "queued" else "已下发配置",
                "progress": 45 if phase == "queued" else 100,
            },
            "vllm_exp": {
                "status": "ok" if is_analyzing else "running",
                "note": phase_labels.get(phase, phase),
                "progress": vllm_pct,
            },
            "collect": {
                "status": "off" if trace_profile == "off" else ("ok" if is_analyzing else ("running" if (is_warmup or is_measuring) else "pending")),
                "note": f"实时采集 ({trace_profile})" if is_measuring else ("采样已完成" if is_analyzing else f"等待测量 ({trace_profile})"),
                "channels": collect_channels,
                "progress": 100 if trace_profile == "off" and is_analyzing else collect_pct,
            },
            "diagnose": {
                "status": "running" if is_analyzing else "pending",
                "note": "跨层瓶颈诊断中…" if is_analyzing else "待采样结束后诊断",
                "progress": diag_pct,
            },
            "strategy": {
                "status": "running" if is_analyzing else ("ok" if not is_starting else "pending"),
                "note": "策略匹配中…" if is_analyzing else (record.get("strategy_name") or "待运行"),
                "progress": 60 if is_analyzing else (100 if not is_starting else 0),
            },
            "controller": {
                "status": "running",
                "note": phase_labels.get(phase, phase),
                "progress": ctrl_pct,
            },
            "evaluate": {
                "status": "running" if is_analyzing else "pending",
                "note": "量化对比计算中…" if is_analyzing else "等待数据采集完成",
                "progress": eval_pct,
            },
            "report": {
                "status": "running" if is_analyzing else "pending",
                "note": "生成同源报告中…" if is_analyzing else "待评估后输出",
                "progress": rpt_pct,
            },
        }
        decision = dict(decision, label=f"实验运行中 · {phase_labels.get(phase, phase)}", next_action="wait_completion")
        process_trace = f"运行阶段({phase_labels.get(phase, phase)}) → 策略({record.get('strategy_name')}) → 等待完成后评价"
    else:
        loop_stages = {
            "scheduler": {"status": "ok", "note": "配置已执行", "progress": 100},
            "vllm_exp": {"status": "ok" if status == "completed" else "alert", "note": f"{summary.get('successful_requests', 0)}/{planned_reqs} 请求", "progress": 100},
            "collect": {
                "status": "off" if trace_profile == "off" else ("ok" if collect_ok else "warning"),
                "note": f"采集档位 {trace_profile}",
                "channels": collect_channels,
                "progress": 100,
            },
            "diagnose": {"status": "alert" if diag_primary not in (None, "NO_RULE_TRIGGERED", "INSUFFICIENT_DATA") else ("insufficient" if diag_primary == "INSUFFICIENT_DATA" else "ok"), "note": diag_primary or "未运行诊断", "progress": 100},
            "strategy": {"status": "defer" if decision.get("decision") == "defer_for_cpu_contention" else ("proposed" if active_diffs else "keep"), "note": record.get("strategy_name"), "progress": 100},
            "controller": {"status": status or "unknown", "note": f"{summary.get('successful_requests', 0)}/{planned_reqs} 请求", "progress": 100},
            "evaluate": {"status": eval_branch, "note": decision.get("label"), "progress": 100},
            "report": {"status": "ready" if (out / "report.md").is_file() else "pending", "note": "已生成同源报告", "progress": 100 if (out / "report.md").is_file() else 0},
        }
        diag_note = diag_primary if diag_primary and diag_primary != "NO_RULE_TRIGGERED" else "未见系统瓶颈"
        process_trace = (
            f"采集({trace_profile}) → 诊断({diag_note}) → 策略({record.get('strategy_name')}) → 结论({decision.get('label')})"
        )

    last_round_outcome = None
    if status != "running":
        e2e_chg = next((m for m in metrics if m.get("metric") == "client_e2e_ms_p95" and m.get("relative_change_pct") is not None), None)
        last_round_outcome = {
            "round_label": f"{cfg.get('policy', 'run')} ({trace_profile})",
            "branch": eval_branch,
            "delta_pct": e2e_chg.get("relative_change_pct") if e2e_chg else None,
            "summary": decision.get("label") or status,
        }

    return {
        "kind": "run",
        "id": manifest["run_id"],
        "live_progress": {
            "phase": phase,
            "recorded_requests": recorded_reqs,
            "planned_requests": planned_reqs,
        },
        "last_round_outcome": last_round_outcome,
        "basic": {
            "id": manifest["run_id"],
            "status": status,
            "strategy_id": record.get("strategy_id"),
            "strategy_name": record.get("strategy_name"),
            "trace_profile": trace_profile,
            "gpu_kv_blocks": cfg.get("gpu_kv_blocks"),
            "cpu_kv_blocks": cfg.get("cpu_kv_blocks"),
            "successful_requests": summary.get("successful_requests"),
            "planned_requests": cfg.get("requests"),
            "failed_requests": failed_reqs,
            "ttft_p95_ms": _finite_number(summary.get("client_ttft_ms_p95")),
            "e2e_p95_ms": _finite_number(summary.get("client_e2e_ms_p95")),
            "tpot_p95_ms": _finite_number(summary.get("client_tpot_estimate_ms_p95")),
            "throughput_tok_s": _finite_number(summary.get("successful_output_tokens_per_second")),
            "slo_configured": bool(slo.get("configured")),
            "slo_ttft_ms": _finite_number(cfg.get("slo_ttft_ms")),
            "slo_e2e_ms": _finite_number(cfg.get("slo_e2e_ms")),
            "slo_passed": slo.get("passed"),
            "slo_planned": slo.get("planned_requests"),
            "slo_goodput": _finite_number(slo.get("goodput_requests_per_second")),
            "process_trace": process_trace,
            "final_decision": decision,
        },
        "issues": issues,
        "loop_stages": loop_stages,
        "diff_mode": diff_mode,
        "compared_baseline_run_id": compared_baseline_run_id,
        "config_diff": active_diffs,
        "metric_changes": metrics,
        "urls": {
            "report_md": f"/api/v1/runs/{manifest['run_id']}/files/report.md",
            "decision_json": f"/api/v1/runs/{manifest['run_id']}/decision",
        },
    }


def build_comparison_report_view(comp_dir: Path | str) -> dict[str, Any] | None:
    """Build a focused view for a multi-round comparison batch."""
    folder = Path(comp_dir)
    manifest = _read_json(folder / "manifest.json")
    if manifest is None:
        return None
    summary = _read_json(folder / "summary.json")
    if summary is None:
        if manifest.get("status") not in ("running", "external_running"):
            return None
        summary = {"cells": {}, "identity_checks": {}, "evaluation_rule": {}, "limitations": []}
        record = build_comparison_decision_record(manifest, summary)
    else:
        record = load_comparison_decision_record(folder)
    if record is None:
        return None

    cid = manifest["comparison_id"]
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
    diff_mode, active_diffs, metrics = _select_diffs_and_metrics(record)
    primary_cell = next((c for k, c in cells.items() if c.get("policy") == record.get("strategy_id")), None)
    stats = (primary_cell or {}).get("descriptive_statistics") or {}

    eval_branch = _loop_eval_branch(decision.get("decision", ""))
    is_running = manifest.get("status") in ("running", "external_running")
    members = manifest.get("members") or []
    running_member = next((m for m in members if m.get("status") == "running"), None)
    comp_traces = (manifest.get("config") or {}).get("trace_profiles") or ["sampling"]

    results_root = folder.parents[1] if folder.parent.name == ".comparisons" else folder.parent
    active_run_meta: dict[str, Any] = {}
    if running_member and running_member.get("run_id"):
        active_run_meta = _read_json(results_root / str(running_member["run_id"]) / "manifest.json") or {}
    sub_phase = str(active_run_meta.get("phase") or ("measuring" if running_member else "queued"))
    sub_cfg = active_run_meta.get("config") or (manifest.get("config") or {}).get("base_config") or {}
    sub_rec = int(active_run_meta.get("recorded_requests") or 0)
    sub_plan = int(sub_cfg.get("requests") or 0)
    sub_sources = active_run_meta.get("sources") or {}
    active_trace = (running_member or {}).get("trace_profile") or (comp_traces[0] if comp_traces else "sampling")
    comp_channels = _build_collect_channels(
        trace_profiles=[active_trace] if is_running and running_member else comp_traces,
        sources=sub_sources if is_running and sub_sources else None,
        is_running=is_running,
    )

    last_done_member = next((m for m in reversed(members) if m.get("status") in ("completed", "failed")), None)
    last_round_outcome = None
    if last_done_member and last_done_member.get("run_id"):
        ld_dir = results_root / str(last_done_member["run_id"])
        ld_sum = _read_json(ld_dir / "request_summary.json") or {}
        ld_e2e = _finite_number(ld_sum.get("client_e2e_ms_p95"))
        ld_ttft = _finite_number(ld_sum.get("client_ttft_ms_p95"))
        ld_rep = last_done_member.get("repeat")
        ld_pol = last_done_member.get("policy")
        ld_tp = last_done_member.get("trace_profile")
        if last_done_member.get("status") == "failed":
            last_round_outcome = {
                "round_label": f"第 {ld_rep} 轮 {ld_pol}/{ld_tp}",
                "branch": "regression",
                "delta_pct": None,
                "summary": f"第 {ld_rep} 轮 {ld_pol}/{ld_tp} 失败：{last_done_member.get('error') or '异常终止'}",
            }
        elif ld_pol != "gpu_only":
            base_m = next(
                (m for m in members if m.get("repeat") == ld_rep and m.get("policy") == "gpu_only" and m.get("trace_profile") == ld_tp and m.get("status") == "completed" and m.get("run_id")),
                None,
            ) or next(
                (m for m in reversed(members) if m.get("policy") == "gpu_only" and m.get("trace_profile") == ld_tp and m.get("status") == "completed" and m.get("run_id")),
                None,
            )
            base_e2e = _finite_number((_read_json(results_root / str(base_m["run_id"]) / "request_summary.json") or {}).get("client_e2e_ms_p95")) if base_m else None
            if ld_e2e is not None and base_e2e is not None and base_e2e > 0:
                delta_pct = round((ld_e2e - base_e2e) / base_e2e * 100.0, 1)
                if delta_pct <= -2.0:
                    br, desc = "accept", f"第 {ld_rep} 轮 {ld_pol} 对比基线 E2E {delta_pct:+.1f}%（延迟下降）"
                elif delta_pct >= 2.0:
                    br, desc = "regression", f"第 {ld_rep} 轮 {ld_pol} 退化：E2E {delta_pct:+.1f}%（高于基线）"
                else:
                    br, desc = "keep", f"第 {ld_rep} 轮 {ld_pol} 持平基线（E2E {delta_pct:+.1f}%）"
                last_round_outcome = {"round_label": f"第 {ld_rep} 轮 {ld_pol}/{ld_tp}", "branch": br, "delta_pct": delta_pct, "summary": desc}
            else:
                last_round_outcome = {"round_label": f"第 {ld_rep} 轮 {ld_pol}/{ld_tp}", "branch": "keep", "delta_pct": None, "summary": f"第 {ld_rep} 轮 {ld_pol} 已测 (E2E {_fmt_val(ld_e2e)}ms)"}
        else:
            last_round_outcome = {"round_label": f"第 {ld_rep} 轮 {ld_pol}/{ld_tp}", "branch": "keep", "delta_pct": None, "summary": f"第 {ld_rep} 轮基线完成 (E2E {_fmt_val(ld_e2e)}ms · TTFT {_fmt_val(ld_ttft)}ms)"}
    elif not is_running:
        last_round_outcome = {"round_label": f"全部 {completed_members}/{total_members} 轮", "branch": eval_branch, "delta_pct": None, "summary": decision.get("label")}

    if is_running:
        batch_pct = round(completed_members / max(1, total_members) * 100)
        req_pct = round(sub_rec / max(1, sub_plan) * 100) if sub_plan else 0
        is_analyzing = sub_phase in ("stopping", "analyzing")
        is_measuring = sub_phase == "measuring"
        is_warmup = sub_phase == "warmup"
        is_starting = sub_phase in ("queued", "starting_server")
        vllm_pct = 25 if sub_phase == "queued" else (45 if sub_phase == "starting_server" else (70 if is_warmup else (max(15, min(98, req_pct)) if is_measuring else 100)))
        collect_pct = 0 if is_starting else (25 if is_warmup else (max(15, min(98, req_pct)) if is_measuring else 100))
        sub_note = f"{sub_rec}/{sub_plan} 请求" if (is_measuring and sub_plan) else ("加载模型…" if sub_phase == "starting_server" else ("预热…" if is_warmup else ("分析汇总…" if is_analyzing else "准备中")))
        loop_stages = {
            "scheduler": {
                "status": "running" if sub_phase == "queued" else "ok",
                "note": f"第 {completed_members + 1}/{total_members} 轮下发",
                "progress": 50 if sub_phase == "queued" else 100,
            },
            "vllm_exp": {
                "status": "ok" if is_analyzing else "running",
                "note": f"{(running_member or {}).get('policy', '-')} · {sub_note}",
                "progress": vllm_pct,
            },
            "collect": {
                "status": "off" if active_trace == "off" else ("ok" if is_analyzing else ("running" if (is_warmup or is_measuring) else "pending")),
                "note": f"{active_trace} · {sub_note}",
                "channels": comp_channels,
                "progress": 100 if active_trace == "off" and is_analyzing else collect_pct,
            },
            "diagnose": {
                "status": "running" if is_analyzing else ("alert" if issues else ("ok" if last_done_member else "pending")),
                "note": "本轮跨层诊断中…" if is_analyzing else (f"{len(issues)} 项异常/提醒" if issues else "待当前子实验结束"),
                "progress": 65 if is_analyzing else (100 if last_done_member else 0),
            },
            "strategy": {
                "status": "proposed",
                "note": record.get("strategy_name") or (running_member or {}).get("policy"),
                "progress": 100,
            },
            "controller": {
                "status": "running",
                "note": (
                    f"第 {running_member.get('repeat')} 轮 {running_member.get('policy')} ({completed_members}/{total_members})"
                    if running_member else f"执行中 ({completed_members}/{total_members})"
                ),
                "progress": max(8, min(96, batch_pct + round((vllm_pct / 100) * (100 / max(1, total_members))))),
            },
            "evaluate": {
                "status": "running" if is_analyzing else (last_round_outcome["branch"] if last_round_outcome else "pending"),
                "note": "本轮指标对比中…" if is_analyzing else (last_round_outcome["summary"] if last_round_outcome else "等待首轮对比"),
                "progress": 75 if is_analyzing else batch_pct,
            },
            "report": {
                "status": "running" if is_analyzing else "pending",
                "note": "增量更新汇总…" if is_analyzing else f"已完成 {completed_members}/{total_members} 轮",
                "progress": batch_pct,
            },
        }
    else:
        loop_stages = {
            "scheduler": {"status": "ok", "note": f"已调度 {total_members} 轮", "progress": 100},
            "vllm_exp": {"status": "ok" if completed_members == total_members else "warn", "note": f"{completed_members}/{total_members} 轮结束", "progress": 100},
            "collect": {
                "status": "ok",
                "note": ", ".join(comp_traces),
                "channels": comp_channels,
                "progress": 100,
            },
            "diagnose": {
                "status": "alert" if issues else "ok",
                "note": f"{len(issues)} 项异常/提醒",
                "progress": 100,
            },
            "strategy": {"status": "proposed", "note": record.get("strategy_name"), "progress": 100},
            "controller": {
                "status": manifest.get("status"),
                "note": f"{completed_members}/{total_members} 轮完成",
                "progress": 100,
            },
            "evaluate": {"status": eval_branch, "note": decision.get("label"), "progress": 100},
            "report": {"status": "ready" if (folder / "report.md").is_file() else "pending", "note": "已生成对照报告" if (folder / "report.md").is_file() else "等待汇总", "progress": 100 if (folder / "report.md").is_file() else 0},
        }

    process_trace = (
        f"多轮对照({completed_members}/{total_members} 轮) → 候选({record.get('strategy_name')}) → 结论({decision.get('label')})"
    )

    return {
        "kind": "comparison",
        "id": cid,
        "live_progress": {
            "phase": sub_phase if is_running else "finished",
            "recorded_requests": sub_rec,
            "planned_requests": sub_plan,
            "completed_rounds": completed_members,
            "total_rounds": total_members,
        },
        "last_round_outcome": last_round_outcome,
        "basic": {
            "id": cid,
            "status": manifest.get("status"),
            "strategy_id": record.get("strategy_id"),
            "strategy_name": record.get("strategy_name"),
            "trace_profile": ", ".join((manifest.get("config") or {}).get("trace_profiles") or []),
            "gpu_kv_blocks": ((manifest.get("config") or {}).get("base_config") or {}).get("gpu_kv_blocks"),
            "cpu_kv_blocks": (manifest.get("config") or {}).get("cpu_kv_blocks"),
            "successful_requests": total_succ,
            "planned_requests": total_members,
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
            "decision_json": f"/api/v1/comparisons/{cid}/decision",
        },
    }


def build_optimization_report_view(results_root: Path | str, task_id: str) -> dict[str, Any] | None:
    """Translate an App optimization controller state into unified loop_stages & decision view."""
    from app.optimization import status as opt_status
    from tools.results import history_path

    hist_file = history_path(Path(results_root), task_id)
    state = opt_status(hist_file)
    rounds = state.get("rounds") or []
    runs = state.get("runs") or []
    last_round = rounds[-1] if rounds else None
    opt_status_str = state.get("status") or "unknown"
    is_running = opt_status_str == "running"
    max_rounds = state.get("max_rounds") or (state.get("options") or {}).get("max_rounds") or 3
    current_round = len(rounds)
    last_outcome = (last_round or {}).get("outcome") or ""

    opt_trace_profile = (state.get("best_config") or {}).get("trace_profile", "sampling")
    active_sub_run = next((r for r in reversed(runs) if r.get("status") == "running"), None)
    active_sub_meta = _read_json(Path(results_root) / str(active_sub_run["run_id"]) / "manifest.json") if (active_sub_run and active_sub_run.get("run_id")) else {}
    sub_phase = str((active_sub_meta or {}).get("phase") or ("measuring" if active_sub_run else "queued"))
    sub_rec = int((active_sub_meta or {}).get("recorded_requests") or 0)
    sub_plan = int(((active_sub_meta or {}).get("config") or state.get("best_config") or {}).get("requests") or 0)
    opt_channels = _build_collect_channels(
        trace_profiles=[opt_trace_profile],
        sources=(active_sub_meta or {}).get("sources"),
        is_running=is_running,
    )

    prev_finished_round = next((r for r in reversed(rounds) if r.get("outcome") in ("accept", "rollback", "inconclusive", "stop")), None)
    last_round_outcome = None
    if prev_finished_round:
        po = prev_finished_round.get("outcome")
        raw_gains = prev_finished_round.get("paired_ttft_p95_gain_pct")
        if isinstance(raw_gains, (int, float)) and not isinstance(raw_gains, bool):
            avg_gain = round(float(raw_gains), 1)
        elif isinstance(raw_gains, (list, tuple)):
            vals = [float(x) for x in raw_gains if isinstance(x, (int, float)) and not isinstance(x, bool)]
            avg_gain = round(sum(vals) / len(vals), 1) if vals else None
        else:
            avg_gain = None
        br = "accept" if po == "accept" else ("regression" if po == "rollback" else "insufficient")
        lbl = "已采纳更新" if po == "accept" else ("退化/未达标，已回退基线" if po == "rollback" else "样本不足")
        last_round_outcome = {
            "round_label": f"第 {prev_finished_round.get('round')} 轮",
            "branch": br,
            "delta_pct": avg_gain,
            "summary": f"第 {prev_finished_round.get('round')} 轮：{lbl}" + (f" (TTFT 改善 {avg_gain:+.1f}%)" if avg_gain is not None else ""),
        }

    if is_running:
        req_pct = round(sub_rec / max(1, sub_plan) * 100) if sub_plan else 0
        is_analyzing = sub_phase in ("stopping", "analyzing")
        is_measuring = sub_phase == "measuring"
        is_warmup = sub_phase == "warmup"
        is_starting = sub_phase in ("queued", "starting_server")
        vllm_pct = 25 if sub_phase == "queued" else (45 if sub_phase == "starting_server" else (70 if is_warmup else (max(15, min(98, req_pct)) if is_measuring else 100)))
        collect_pct = 0 if is_starting else (25 if is_warmup else (max(15, min(98, req_pct)) if is_measuring else 100))
        sub_note = f"{sub_rec}/{sub_plan} 请求" if (is_measuring and sub_plan) else ("加载模型…" if sub_phase == "starting_server" else ("预热…" if is_warmup else ("分析汇总…" if is_analyzing else "准备中")))
        if last_round and last_outcome == "running":
            pairs = last_round.get("pairs") or []
            completed_slots = sum(1 for p in pairs for role in p.get("order", []) if role in p)
            total_slots = sum(len(p.get("order", [])) for p in pairs)
            round_pct = round((completed_slots / max(1, total_slots)) * 100)
            loop_stages = {
                "scheduler": {"status": "running" if sub_phase == "queued" else "ok", "note": f"第 {current_round}/{max_rounds} 轮 ({completed_slots}/{total_slots})", "progress": 50 if sub_phase == "queued" else 100},
                "vllm_exp": {"status": "ok" if is_analyzing else "running", "note": f"{(active_sub_run or {}).get('policy', '-')} · {sub_note}", "progress": vllm_pct},
                "collect": {
                    "status": "ok" if is_analyzing else ("running" if (is_warmup or is_measuring) else "pending"),
                    "note": f"第 {current_round}/{max_rounds} 轮 ({completed_slots}/{total_slots})",
                    "channels": opt_channels,
                    "progress": collect_pct,
                },
                "diagnose": {"status": "running" if is_analyzing else "ok", "note": "分析本轮子实验…" if is_analyzing else "已触发闭环推荐", "progress": 65 if is_analyzing else 100},
                "strategy": {"status": "ok", "note": (last_round.get("candidate_reason") or "自适应候选"), "progress": 100},
                "controller": {"status": "running", "note": f"第 {current_round}/{max_rounds} 轮 ({completed_slots}/{total_slots})", "progress": max(10, round_pct)},
                "evaluate": {"status": "running" if is_analyzing else (last_round_outcome["branch"] if last_round_outcome else "pending"), "note": (last_round_outcome["summary"] if last_round_outcome else "等待本轮成对结束"), "progress": 75 if is_analyzing else round_pct},
                "report": {"status": "running" if is_analyzing else "pending", "note": "运行中", "progress": round_pct},
            }
        else:
            loop_stages = {
                "scheduler": {"status": "running" if sub_phase == "queued" else "ok", "note": "基线初始化", "progress": 50 if sub_phase == "queued" else 100},
                "vllm_exp": {"status": "ok" if is_analyzing else "running", "note": f"基线 · {sub_note}", "progress": vllm_pct},
                "collect": {"status": "ok" if is_analyzing else ("running" if (is_warmup or is_measuring) else "pending"), "note": f"基线测量 · {sub_note}", "channels": opt_channels, "progress": collect_pct},
                "diagnose": {"status": "running" if is_analyzing else "pending", "note": "诊断基线中…" if is_analyzing else "等待基线采样", "progress": 60 if is_analyzing else 0},
                "strategy": {"status": "ok", "note": (state.get("options") or {}).get("strategy") or "adaptive_lru", "progress": 100},
                "controller": {"status": "running", "note": f"准备第 1/{max_rounds} 轮", "progress": max(12, round(vllm_pct * 0.4))},
                "evaluate": {"status": "pending", "note": "等待对照结果", "progress": 0},
                "report": {"status": "pending", "note": "运行中", "progress": 0},
            }
        decision = {
            "decision": "running",
            "label": f"自适应闭环运行中（第 {max(1, current_round)}/{max_rounds} 轮）",
            "summary": f"已完成 {len([r for r in runs if r.get('status') == 'completed'])} 次子实验，按成对对照推进调优。",
            "next_action": "wait_completion",
        }
    else:
        if last_outcome == "accept":
            eval_st = "accept"
            dec_code = "adopt_candidate"
            dec_label = "已采纳更优配置并更新最佳基线"
        elif last_outcome == "rollback":
            eval_st = "regression"
            dec_code = "reject_candidate"
            dec_label = "候选退化或无显著收益，已自动回退"
        elif last_outcome == "inconclusive":
            eval_st = "insufficient_data"
            dec_code = "insufficient_data"
            dec_label = "统计证据不足，建议补充样本"
        else:
            eval_st = "keep" if opt_status_str == "completed" else "warning"
            dec_code = "keep_baseline" if opt_status_str == "completed" else "run_incomplete"
            dec_label = state.get("stop_reason") or opt_status_str

        report_file = hist_file.parent / "report.md"
        loop_stages = {
            "scheduler": {"status": "ok", "note": f"共 {len(runs)} 次子实验", "progress": 100},
            "vllm_exp": {"status": "ok" if opt_status_str == "completed" else "warn", "note": f"{len([r for r in runs if r.get('status') == 'completed'])}/{len(runs)} 完成", "progress": 100},
            "collect": {"status": "ok" if runs else "warning", "note": f"共 {len(runs)} 次子实验", "channels": opt_channels, "progress": 100},
            "diagnose": {"status": "ok" if rounds else "warning", "note": f"完成 {current_round} 轮闭环", "progress": 100},
            "strategy": {"status": "proposed" if rounds else "keep", "note": (state.get("options") or {}).get("strategy") or "adaptive_lru", "progress": 100},
            "controller": {"status": opt_status_str, "note": state.get("stop_reason") or f"{current_round}/{max_rounds} 轮", "progress": 100},
            "evaluate": {"status": eval_st, "note": dec_label, "progress": 100},
            "report": {"status": "ready" if report_file.is_file() else "pending", "note": "闭环报告已归档" if report_file.is_file() else "等待报告", "progress": 100 if report_file.is_file() else 0},
        }
        decision = {
            "decision": dec_code,
            "label": dec_label,
            "summary": (last_round or {}).get("reason") or state.get("stop_reason") or f"闭环任务状态：{opt_status_str}",
            "next_action": "resume" if opt_status_str in ("paused", "interrupted") else "review_report",
        }

    best_cfg = state.get("best_config") or {}
    return {
        "kind": "optimization",
        "id": task_id,
        "basic": {
            "id": task_id,
            "status": opt_status_str,
            "strategy_id": (state.get("options") or {}).get("strategy") or "adaptive_lru",
            "strategy_name": strategy_display_name(best_cfg.get("policy")),
            "trace_profile": best_cfg.get("trace_profile", "sampling"),
            "gpu_kv_blocks": best_cfg.get("gpu_kv_blocks"),
            "cpu_kv_blocks": best_cfg.get("cpu_kv_blocks"),
            "final_decision": decision,
        },
        "round_progress": {
            "current_round": current_round,
            "max_rounds": max_rounds,
            "completed_runs": len([r for r in runs if r.get("status") == "completed"]),
            "total_runs": len(runs),
            "stop_reason": state.get("stop_reason"),
            "last_outcome": last_outcome,
            "paired_ttft_p95_gain_pct": (last_round or {}).get("paired_ttft_p95_gain_pct"),
        },
        "loop_stages": loop_stages,
        "last_round_outcome": last_round_outcome,
        "live_progress": {
            "phase": sub_phase if is_running else "finished",
            "recorded_requests": sub_rec,
            "planned_requests": sub_plan,
        },
        "rounds": rounds,
        "best_config": best_cfg,
    }


def build_recent_trend(
    results_root: Path | str,
    limit: int = 10,
    group_by: str | None = None,
) -> dict[str, Any]:
    """Build a baseline-indexed quantitative score trend across the most recent completed runs."""
    root = Path(results_root)
    capped = max(1, min(30, int(limit)))
    allowed_groups = {"gpu_kv_blocks", "cpu_kv_blocks", "concurrency", "policy"}
    active_group_by = group_by if group_by in allowed_groups else None
    candidates: list[dict[str, Any]] = []
    excluded_reasons: dict[str, int] = {}
    excluded_count = 0
    if root.is_dir():
        for folder in sorted(root.iterdir()):
            if folder.is_symlink() or not folder.is_dir() or folder.name.startswith("."):
                continue
            manifest = _read_json(folder / "manifest.json")
            if not manifest or "config" not in manifest:
                continue
            st = manifest.get("status") or "unknown"
            if st != "completed":
                excluded_count += 1
                excluded_reasons[st] = excluded_reasons.get(st, 0) + 1
                continue
            summary = _read_json(folder / "request_summary.json") or {}
            e2e = _finite_number(summary.get("client_e2e_ms_p95"))
            ttft = _finite_number(summary.get("client_ttft_ms_p95"))
            tps = _finite_number(summary.get("successful_output_tokens_per_second"))
            if e2e is None and ttft is None and tps is None:
                excluded_count += 1
                excluded_reasons["missing_summary"] = excluded_reasons.get("missing_summary", 0) + 1
                continue
            cfg = manifest.get("config") or {}
            record = _read_json(folder / "decision_record.json") or {}
            dec = record.get("final_decision") or {}
            total_rec = summary.get("requests") or 0
            succ_rec = summary.get("successful_requests") or 0
            success_rate = (succ_rec / total_rec) if total_rec > 0 else 1.0
            candidates.append({
                "run_id": manifest.get("run_id") or folder.name,
                "created_at_utc": manifest.get("created_at_utc") or "",
                "policy": cfg.get("policy") or "gpu_only",
                "strategy_name": strategy_display_name(cfg.get("policy")),
                "trace_profile": cfg.get("trace_profile", "sampling"),
                "gpu_kv_blocks": cfg.get("gpu_kv_blocks"),
                "cpu_kv_blocks": cfg.get("cpu_kv_blocks"),
                "requests": cfg.get("requests"),
                "concurrency": cfg.get("concurrency"),
                "e2e_p95_ms": e2e,
                "ttft_p95_ms": ttft,
                "throughput_tok_s": tps,
                "success_rate": success_rate,
                "decision_label": dec.get("label") or "已完成",
                "decision_code": dec.get("decision") or "keep_baseline",
            })

    candidates.sort(key=lambda r: (r["created_at_utc"], r["run_id"]))
    recent = candidates[-capped:]
    if not recent:
        return {
            "count": 0,
            "excluded_count": excluded_count,
            "excluded_reasons": excluded_reasons,
            "group_by": active_group_by,
            "grouped_summary": [],
            "baseline_run_id": None,
            "best_run_id": None,
            "best_score": None,
            "latest_score": None,
            "latest_vs_baseline_pct": None,
            "formula": "以窗口内首个完成实验为基准 100 分（E2E 45% + TTFT 25% + 吞吐 30%，乘以请求成功率）",
            "items": [],
        }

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
            "strategy_name": row["strategy_name"],
            "trace_profile": row["trace_profile"],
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
        "baseline_run_id": ref["run_id"],
        "best_run_id": best["run_id"] if best else None,
        "best_score": best["composite_score"] if best else None,
        "latest_run_id": latest["run_id"] if latest else None,
        "previous_run_id": previous["run_id"] if previous else None,
        "latest_score": latest["composite_score"] if latest else None,
        "latest_vs_baseline_pct": latest["delta_vs_base_pct"] if latest else None,
        "latest_vs_previous_pct": latest["delta_vs_prev_pct"] if latest else None,
        "formula": "以窗口内首个完成实验为基准 100 分（E2E 45% + TTFT 25% + 吞吐 30%，乘以请求成功率）",
        "items": items,
    }


def _default_optimization_options() -> dict[str, Any]:
    return {
        "max_rounds": 3,
        "repetitions": 3,
        "budgets": [72, 96],
        "threshold": 5,
        "strategy": "adaptive_lru",
    }


def load_launch_preset(results_root: Path | str) -> dict[str, Any]:
    path = Path(results_root) / ".launch_preset.json"
    saved = _read_json(path)
    if saved and saved.get("mode") in ("single", "fixed_comparison", "long_auto_loop"):
        saved.setdefault("optimization_options", _default_optimization_options())
        return saved
    return {
        "mode": "fixed_comparison",
        "run_config": {
            "policy": "gpu_only",
            "requests": 6,
            "concurrency": 1,
            "warmup": 1,
            "max_tokens": 32,
            "gpu_kv_blocks": 64,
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
    cmp_cfg = payload.get("comparison_config") or {}
    opt_cfg = payload.get("optimization_options") or _default_optimization_options()
    if not isinstance(run_cfg, dict) or not isinstance(cmp_cfg, dict) or not isinstance(opt_cfg, dict):
        raise ValueError("run_config, comparison_config, and optimization_options must be JSON objects")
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
