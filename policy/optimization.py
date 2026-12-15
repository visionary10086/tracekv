"""In-process extension points. Only the scheduler owns experiment execution."""
from dataclasses import dataclass
from typing import Callable

from contracts.cache import CPU_POLICIES, GPU_POLICIES


@dataclass(frozen=True)
class Strategy:
    propose: Callable[[dict, dict, list[int]], tuple[dict | None, str]]
    evaluate: Callable[[list[dict], float], tuple[str, str, list[float]]]
    continue_on_rejection: bool = False


strategies: dict[str, Strategy] = {}
monitors: dict[str, Callable[[dict], dict]] = {}


def register_strategy(name, propose, evaluate, *, continue_on_rejection=False):
    if not name or name in strategies or not callable(propose) or not callable(evaluate):
        raise ValueError("Invalid or duplicate optimization strategy")
    strategies[name] = Strategy(propose, evaluate, continue_on_rejection)


def register_monitor(name, analyze):
    if not name or name in monitors or not callable(analyze):
        raise ValueError("Invalid or duplicate monitor")
    monitors[name] = analyze


def _memory_reclaim(analysis):
    findings = (analysis.get("diagnosis") or {}).get("cross_layer", {}).get("findings") or []
    return any(isinstance(f, dict) and f.get("category") == "memory_reclaim" for f in findings)


def propose(config, analysis, budgets):
    if not budgets:
        return None, "no_cpu_budgets"
    if not isinstance(analysis, dict):
        return None, "missing_analysis"
    monitoring = analysis.get("kv_monitoring")
    if not isinstance(monitoring, dict):
        return None, "missing_kv_monitoring"
    next_detection = monitoring.get("next_detection")
    if not isinstance(next_detection, dict):
        return None, "missing_next_detection"
    patch = next_detection.get("cache_config_patch")
    if not isinstance(patch, dict):
        return None, "missing_cache_config_patch"
    if patch.get("policy") == "gpu_only":
        return dict(config, **patch), "monitoring_recommends_disabling_offload"
    if _memory_reclaim(analysis):
        return None, "reduce_cpu_kv_blocks_or_disable_offload"
    decision = ((analysis.get("decision_record") or {}).get("final_decision")) or {}
    diagnosis = analysis.get("diagnosis") if isinstance(analysis.get("diagnosis"), dict) else {}
    cross_layer = diagnosis.get("cross_layer") if isinstance(diagnosis.get("cross_layer"), dict) else {}
    if decision.get("decision") == "defer_for_cpu_contention" or cross_layer.get("findings"):
        return None, "repeat_with_host_contention_controlled"
    metrics = monitoring.get("metrics") if isinstance(monitoring.get("metrics"), dict) else {}
    host_metric = metrics.get("host_available_mb_min") if isinstance(metrics.get("host_available_mb_min"), dict) else {}
    free = host_metric.get("value")
    profile = monitoring.get("profile") if isinstance(monitoring.get("profile"), dict) else {}
    thresholds = profile.get("thresholds") if isinstance(profile.get("thresholds"), dict) else {}
    offload_floor = thresholds.get("host_available_mb_for_offload")
    if free is None or offload_floor is None or free < offload_floor:
        return None, "insufficient_host_memory_evidence_or_headroom"
    if patch.get("policy") == "cpu_lru":
        desired = patch.get("cpu_kv_blocks")
        if desired is None:
            return None, "missing_cpu_kv_blocks_recommendation"
        blocks = min(budgets, key=lambda b: (abs(b - desired), b))
        return dict(config, policy="cpu_lru", cpu_kv_blocks=blocks), "monitoring_recommends_offload"
    triggered = next_detection.get("triggered_rules") or []
    if config.get("policy") == "cpu_lru" and "cache_churn" in triggered:
        for blocks in sorted(budgets):
            if blocks > config.get("cpu_kv_blocks", 0):
                return dict(config, cpu_kv_blocks=blocks), "test_larger_budget_after_cache_churn"
    return None, "no_supported_candidate"


def _window_candidate(config, analysis, budgets):
    """Filter the preview ranking without changing the baseline or running trials."""
    if not isinstance(analysis, dict):
        return None, "missing_analysis"
    search = analysis.get("search") if isinstance(analysis.get("search"), dict) else {}
    advice = analysis.get("window_advice")
    if not isinstance(advice, dict):
        return None, "missing_window_advice"
    evidence = advice.get("evidence")
    if not isinstance(evidence, dict):
        return None, "missing_window_evidence"
    monitoring = analysis.get("kv_monitoring")
    if not isinstance(monitoring, dict):
        return None, "missing_kv_monitoring"
    metrics = monitoring.get("metrics") if isinstance(monitoring.get("metrics"), dict) else {}
    host_metric = metrics.get("host_available_mb_min") if isinstance(metrics.get("host_available_mb_min"), dict) else {}
    free = host_metric.get("value")
    profile = monitoring.get("profile") if isinstance(monitoring.get("profile"), dict) else {}
    thresholds = profile.get("thresholds") if isinstance(profile.get("thresholds"), dict) else {}
    live = bool(search.get("live", False))
    ranked = list(evidence.get("ranked") or [])
    # Whole-run safety and explicitly configured rules take priority over a short window.
    low_floor = thresholds.get("host_available_mb_low")
    offload_floor = thresholds.get("host_available_mb_for_offload")
    low = free is not None and low_floor is not None and free <= low_floor
    explicit_disable = any(isinstance(f, dict) and f.get("status") == "triggered" and f.get("next_action") == "compare_gpu_only"
                           and f.get("id") != "offload_cost" for f in (monitoring.get("findings") or []))
    if config.get("policy") != "gpu_only" and (low or explicit_disable):
        ranked = [dict(id="gpu_only", code="HOST_MEMORY_LOW" if low else "MONITOR_GPU_ONLY",
                       reason="整轮主机内存触及下限，需对照关闭卸载。" if low else "监测规则指定对照关闭卸载。")]
    blocked = free is None or offload_floor is None or free < offload_floor
    skipped = []
    ev_metrics = evidence.get("metrics") if isinstance(evidence.get("metrics"), dict) else {}
    selection = analysis["selection"] = {
        "source_run_id": advice.get("run_id"), "window_seconds": evidence.get("window_seconds"),
        "start": evidence.get("start"), "end": evidence.get("end"), "samples": evidence.get("samples"),
        "preview": (list(evidence.get("ranked") or []) or [None])[0], "skipped": skipped,
        "case_reuse": evidence.get("case_reuse"), "cost_warning": evidence.get("cost_warning"),
        "metrics": {name: (row.get("value") if isinstance(row, dict) else row) for name, row in ev_metrics.items()},
        "block_reuse": evidence.get("block_reuse"),
    }
    policies = search.get("policies") or []
    gpu_policies = search.get("gpu_policies") or []
    mismatched = search.get("mismatched") or set()
    tested_gpu = search.get("tested_gpu") or set()
    tested = search.get("tested") or set()
    config_patch = advice.get("config_patch") if isinstance(advice.get("config_patch"), dict) else {}
    for item in ranked:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        name = item["id"]
        gpu = name in GPU_POLICIES
        disable = name == "gpu_only"
        if live and (gpu or disable):
            skipped.append(dict(item, skip="需重启推理服务"))
            continue
        if (gpu and name not in gpu_policies) or (
                not gpu and (not policies or not disable and name not in policies)):
            skipped.append(dict(item, skip="不在候选范围"))
            continue
        if blocked and not disable and (not gpu or config.get("policy") != "gpu_only"):
            skipped.append(dict(item, skip="主机内存证据或余量不足"))
            continue
        if not gpu and name in mismatched:
            skipped.append(dict(item, skip="此前输出不一致"))
            continue
        if gpu:
            candidate = dict(config, gpu_policy=name)
            tried = name in tested_gpu
        else:
            if not disable and not budgets:
                skipped.append(dict(item, skip="未配置 CPU KV 预算"))
                continue
            desired = config_patch.get("cpu_kv_blocks") or config.get("cpu_kv_blocks") or (budgets[0] if budgets else 0)
            blocks = 0 if disable else min(budgets, key=lambda b: (abs(b - desired), b))
            candidate = dict(config, policy=name, cpu_kv_blocks=blocks)
            tried = (name, blocks) in tested
        if tried or candidate == config:
            skipped.append(dict(item, skip="已对照或当前配置"))
            continue
        selection.update(selected=item, reason=item.get("reason", ""))
        return candidate, item.get("code") or "window_candidate"
    selection["reason"] = advice.get("reason", "") if not skipped else "没有可执行的窗口候选。"
    if live and any(isinstance(i, dict) and i.get("id") == "gpu_only" for i in skipped):
        return None, "gpu_only_comparison_requires_restart"
    reason_codes = advice.get("reason_codes") or []
    if not ranked and reason_codes and reason_codes[0] == "INSUFFICIENT_DATA":
        return None, "insufficient_window_evidence"
    return None, "candidates_exhausted" if skipped else "no_supported_candidate"


def propose_multi(config, analysis, budgets):
    """Use the current incumbent's evidence, constrained by the configured search space."""
    if not isinstance(analysis, dict):
        return None, "missing_analysis"
    search = analysis.get("search") if isinstance(analysis.get("search"), dict) else {}
    monitoring = analysis.get("kv_monitoring")
    if not isinstance(monitoring, dict):
        return None, "missing_kv_monitoring"
    diagnosis = analysis.get("diagnosis") if isinstance(analysis.get("diagnosis"), dict) else {}
    if _memory_reclaim(analysis):
        return None, "reduce_cpu_kv_blocks_or_disable_offload"
    decision = ((analysis.get("decision_record") or {}).get("final_decision")) or {}
    cross_layer = diagnosis.get("cross_layer") if isinstance(diagnosis.get("cross_layer"), dict) else {}
    has_contention = (decision.get("decision") == "defer_for_cpu_contention"
                      or bool(cross_layer.get("findings")))
    explore = bool(search.get("explore_candidates", False))
    caveat = ""
    if has_contention:
        if not explore or diagnosis.get("severity") == "CRITICAL":
            return None, "repeat_with_host_contention_controlled"
        caveat = ":with_diagnostic_caveat"
    if "window_advice" in analysis:
        candidate, reason = _window_candidate(config, analysis, budgets)
        return candidate, reason + caveat if candidate else reason
    # Backwards compatibility for aggregate-only analysis providers.
    next_detection = monitoring.get("next_detection")
    if not isinstance(next_detection, dict):
        return None, "missing_next_detection"
    patch = next_detection.get("cache_config_patch")
    if not isinstance(patch, dict):
        return None, "missing_cache_config_patch"
    policies = search.get("policies") or []
    tested = search.get("tested") or set()
    tested_gpu = search.get("tested_gpu") or set()
    mismatched = search.get("mismatched") or set()
    if policies and patch.get("policy") == "gpu_only" and config.get("policy") != "gpu_only":
        if search.get("live"):
            return None, "gpu_only_comparison_requires_restart"
        if ("gpu_only", 0) not in tested and "gpu_only" not in mismatched:
            return dict(config, policy="gpu_only", cpu_kv_blocks=0), "monitoring_recommends_disabling_offload" + caveat
    metrics = monitoring.get("metrics") if isinstance(monitoring.get("metrics"), dict) else {}
    host_metric = metrics.get("host_available_mb_min") if isinstance(metrics.get("host_available_mb_min"), dict) else {}
    free = host_metric.get("value")
    profile = monitoring.get("profile") if isinstance(monitoring.get("profile"), dict) else {}
    thresholds = profile.get("thresholds") if isinstance(profile.get("thresholds"), dict) else {}
    offload_floor = thresholds.get("host_available_mb_for_offload")
    can_offload = free is not None and offload_floor is not None and free >= offload_floor
    if not search.get("live") and (config.get("policy") == "gpu_only" or can_offload):
        for gpu_policy in search.get("gpu_policies", []):
            if gpu_policy not in tested_gpu:
                return dict(config, gpu_policy=gpu_policy), "compare_gpu_eviction_at_fixed_capacity" + caveat
        if not policies:
            return None, "candidates_exhausted"
    if not can_offload:
        return None, "insufficient_host_memory_evidence_or_headroom"
    if not budgets:
        return None, "no_cpu_budgets"
    desired = patch.get("cpu_kv_blocks") or config.get("cpu_kv_blocks") or min(budgets)
    reuse = analysis.get("block_reuse") if isinstance(analysis.get("block_reuse"), dict) else {}
    preferred = reuse.get("preferred", {}) if reuse.get("status") == "ranked" else {}
    order = [policy for policy in preferred if policy in policies]
    order.extend(policy for policy in policies if policy not in preferred)
    for blocks in sorted(set(budgets), key=lambda b: (abs(b - desired), b)):
        for policy in order:
            if (policy, blocks) not in tested and policy not in mismatched:
                reason = preferred.get(policy, "compare_cache_algorithms") + caveat
                return dict(config, policy=policy, cpu_kv_blocks=blocks), reason
    return None, "candidates_exhausted"


def evaluate_pairs(pairs, threshold):
    gains = []
    if not pairs:
        return "inconclusive", "insufficient_paired_repeats", gains
    identity = pairs[0]["baseline"]["identities"]
    for pair in pairs:
        base, candidate = pair["baseline"], pair["candidate"]
        for run in (base, candidate):
            ids = run["identities"]
            if ids != identity or ids["git_worktree_dirty"] is not False or any(v is None for v in ids.values()):
                return "inconclusive", "unverified_or_changed_experiment_identity", gains
            metrics = run["request_summary"]
            if (metrics["successful_requests"] < 100 or metrics["successful_requests"] != run["config"]["requests"]
                    or run["output_count"] != metrics["successful_requests"] or metrics.get("failed_requests") != 0):
                return "inconclusive", "insufficient_successful_requests", gains
        if not base["output_digest"] or base["output_digest"] != candidate["output_digest"]:
            return "inconclusive", "output_mismatch", gains
        if base["config"].get("gpu_policy", "gpu_lru") != candidate["config"].get("gpu_policy", "gpu_lru"):
            for run in (base, candidate):
                observed = run.get("gpu_cache") or {}
                if observed.get("gpu_policy") != run["config"].get("gpu_policy", "gpu_lru"):
                    return "inconclusive", "gpu_policy_unverified", gains
            if not any(run["gpu_cache"].get("evicted_blocks") for run in (base, candidate)):
                return "rollback", "no_gpu_eviction_observed", gains
        before, after = base["request_summary"], candidate["request_summary"]
        if candidate["config"]["policy"] in CPU_POLICIES:
            available = candidate["host_available_mb_min"]
            if available is None:
                return "inconclusive", "candidate_host_memory_unobserved", gains
            if available <= candidate["host_memory_floor_mb"]:
                return "rollback", "candidate_host_memory_below_floor", gains
        a, b = before.get("client_ttft_ms_p95"), after.get("client_ttft_ms_p95")
        if a is None or b is None or a <= 0:
            return "inconclusive", "ttft_unavailable", gains
        gains.append((a - b) / a * 100)
        if before["slo"]["configured"]:
            if (after["slo"]["unknown"] or after["slo"]["violation"] or not after["slo"]["configured"]):
                return "rollback", "candidate_failed_slo", gains
    if len(gains) < 3:
        return "inconclusive", "insufficient_paired_repeats", gains
    if min(gains) <= threshold:
        return "rollback", "paired_ttft_gain_below_threshold", gains
    return "accept", "paired_ttft_gain_above_threshold", gains


register_strategy("adaptive_lru", propose, evaluate_pairs)
register_strategy("adaptive_multi", propose_multi, evaluate_pairs, continue_on_rejection=True)
