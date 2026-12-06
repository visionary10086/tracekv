"""In-process extension points. Only the scheduler owns experiment execution."""
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Strategy:
    propose: Callable[[dict, dict, list[int]], tuple[dict | None, str]]
    evaluate: Callable[[list[dict], float], tuple[str, str, list[float]]]


strategies: dict[str, Strategy] = {}
monitors: dict[str, Callable[[dict], dict]] = {}


def register_strategy(name, propose, evaluate):
    if not name or name in strategies or not callable(propose) or not callable(evaluate):
        raise ValueError("Invalid or duplicate optimization strategy")
    strategies[name] = Strategy(propose, evaluate)


def register_monitor(name, analyze):
    if not name or name in monitors or not callable(analyze):
        raise ValueError("Invalid or duplicate monitor")
    monitors[name] = analyze


def propose(config, analysis, budgets):
    monitoring = analysis["kv_monitoring"]
    patch = monitoring["next_detection"]["cache_config_patch"]
    if patch.get("policy") == "gpu_only":
        return dict(config, **patch), "monitoring_recommends_disabling_offload"
    decision = analysis.get("decision_record", {}).get("final_decision", {})
    if decision.get("decision") == "defer_for_cpu_contention" or analysis["diagnosis"].get("cross_layer", {}).get("findings"):
        return None, "repeat_with_host_contention_controlled"
    free = monitoring["metrics"]["host_available_mb_min"]["value"]
    if free is None or free < monitoring["profile"]["thresholds"]["host_available_mb_for_offload"]:
        return None, "insufficient_host_memory_evidence_or_headroom"
    if patch.get("policy") == "cpu_lru":
        desired = patch["cpu_kv_blocks"]
        blocks = min(budgets, key=lambda b: (abs(b - desired), b))
        return dict(config, policy="cpu_lru", cpu_kv_blocks=blocks), "monitoring_recommends_offload"
    triggered = monitoring["next_detection"]["triggered_rules"]
    if config["policy"] == "cpu_lru" and "cache_churn" in triggered:
        for blocks in sorted(budgets):
            if blocks > config["cpu_kv_blocks"]:
                return dict(config, cpu_kv_blocks=blocks), "test_larger_budget_after_cache_churn"
    return None, "no_supported_candidate"


def evaluate_pairs(pairs, threshold):
    gains = []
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
        before, after = base["request_summary"], candidate["request_summary"]
        if candidate["config"]["policy"] == "cpu_lru":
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
