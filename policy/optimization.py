"""In-process extension points. Only the scheduler owns experiment execution."""
from dataclasses import dataclass
import math
from statistics import median
from typing import Callable

from contracts.cache import CPU_POLICIES, GPU_POLICIES
from policy.acceptance import output_problem, performance_problem


def _finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _finite_positive(value):
    return _finite_number(value) and value > 0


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


def repeated_contention(diagnosis):
    """One stalled thread or a busy time bucket alone is not a request bottleneck."""
    cross = diagnosis.get("cross_layer") if isinstance(diagnosis, dict) else None
    if not isinstance(cross, dict):
        return False
    windows, requests = set(), set()
    for f in cross.get("findings") or []:
        if (not isinstance(f, dict) or f.get("category") not in ("scheduling_contention", "sync_contention")
                or f.get("coverage") != "full_three_layer" or not f.get("slow_overlap_request_ids")):
            continue
        windows.add(f.get("window_start_utc"))
        requests.update(f["slow_overlap_request_ids"])
    return len(windows - {None}) >= 2 and len(requests - {None}) >= 2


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
    diagnosis = analysis.get("diagnosis") if isinstance(analysis.get("diagnosis"), dict) else {}
    if repeated_contention(diagnosis):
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
    decision_mode = search.get("decision_mode")
    if decision_mode not in ("conservative", "active_explore"):
        decision_mode = "active_explore" if (search.get("explore_candidates") or search.get("screen")) else "conservative"
    quick_explore = bool(search.get("quick_explore", False))
    policies = search.get("policies") or []
    gpu_policies = search.get("gpu_policies") or []
    window_ranked = list(evidence.get("ranked") or [])
    ranked = list(window_ranked)
    offline_replay = analysis.get("offline_replay")
    replay_summary = search.get("replay_ranking")
    replay_ok = isinstance(offline_replay, dict) and offline_replay.get("status") == "ok"
    replay_delta_map: dict[str, float] = {}
    replay_hit_map: dict[str, float] = {}
    replay_candidates_ranked: list[tuple[float, float, str, dict]] = []
    if replay_ok:
        gpu_rows = [r for r in (offline_replay.get("gpu_results") or []) if isinstance(r, dict) and r.get("policy")]
        cpu_rows = [r for r in (offline_replay.get("cpu_results") or []) if isinstance(r, dict) and r.get("policy")]
        incumbent_gpu = config.get("gpu_policy", "gpu_lru")
        incumbent_cpu = config.get("policy", "gpu_only")
        incumbent_gpu_row = next((r for r in gpu_rows if r.get("policy") == incumbent_gpu), None)
        gpu_had_evictions = any((r.get("evictions") or 0) > 0 for r in gpu_rows)
        for row in gpu_rows:
            pol = row["policy"]
            hit = float(row.get("hit_rate") or 0.0)
            delta = float(row.get("hit_rate_delta_vs_incumbent") or 0.0)
            replay_delta_map[pol] = delta
            replay_hit_map[pol] = hit
            if pol != incumbent_gpu and pol in gpu_policies and delta > 0.0:
                replay_candidates_ranked.append((delta, hit, pol, row))
        for row in cpu_rows:
            pol = row["policy"]
            hit = float(row.get("hit_rate") or 0.0)
            raw_delta = float(row.get("hit_rate_delta_vs_incumbent") or 0.0)
            if incumbent_cpu == "gpu_only" and gpu_rows:
                if not gpu_had_evictions:
                    eff_delta = 0.0
                elif incumbent_gpu_row is not None:
                    eff_delta = round(hit - float(incumbent_gpu_row.get("hit_rate") or 0.0), 6)
                else:
                    eff_delta = raw_delta
            else:
                eff_delta = raw_delta
            replay_delta_map[pol] = eff_delta
            replay_hit_map[pol] = hit
            if pol != incumbent_cpu and pol in policies and eff_delta > 0.0:
                replay_candidates_ranked.append((eff_delta, hit, pol, row))
        replay_candidates_ranked.sort(key=lambda entry: (-entry[0], -entry[1], entry[2]))
    # Whole-run safety and explicitly configured rules take priority over a short window.
    low_floor = thresholds.get("host_available_mb_low")
    offload_floor = thresholds.get("host_available_mb_for_offload")
    low = free is not None and low_floor is not None and free <= low_floor
    explicit_disable = any(isinstance(f, dict) and f.get("status") == "triggered" and f.get("next_action") == "compare_gpu_only"
                           and f.get("id") != "offload_cost" for f in (monitoring.get("findings") or []))
    if config.get("policy") != "gpu_only" and (low or explicit_disable):
        ranked = [dict(id="gpu_only", code="HOST_MEMORY_LOW" if low else "MONITOR_GPU_ONLY",
                       reason="整轮主机内存触及下限，需对照关闭卸载。" if low else "监测规则指定对照关闭卸载。")]
    else:
        merged = []
        seen_ids = set()
        for eff_delta, hit, pol, _ in replay_candidates_ranked:
            seen_ids.add(pol)
            merged.append(dict(
                id=pol,
                code="REPLAY_PRESCREEN",
                reason=f"离线轨迹回放预测命中率 {hit:.1%}（相对当前策略 {eff_delta:+.1%}），优先进入真实对照。",
            ))
        for item in window_ranked:
            if isinstance(item, dict) and item.get("id") and item["id"] not in seen_ids:
                seen_ids.add(item["id"])
                merged.append(item)
        ranked = merged
        kv_obs = ((evidence.get("metrics") or {}).get("kv_usage_peak") or {}).get("observations")
        has_window_samples = (evidence.get("samples") or 0) >= 3 and (kv_obs is None or kv_obs >= 3)
        if (decision_mode == "active_explore"
                and not explicit_disable
                and search.get("telemetry_confidence") != "degraded"
                and (has_window_samples or quick_explore)):
            # Extend the ranking only. All candidates still pass the normal checks below.
            known = {i["id"] for i in ranked if isinstance(i, dict) and i.get("id")}
            names = [*gpu_policies, *policies]
            history = search.get("previous_gains", {})
            order_index = {name: idx for idx, name in enumerate(names)}
            for name in sorted(
                names,
                key=lambda n: (
                    -replay_delta_map.get(n, 0.0),
                    -history.get(n, 0.0),
                    order_index[n],
                ),
            ):
                if name not in known:
                    known.add(name)
                    ranked.append(dict(id=name, code="ACTIVE_SEARCH",
                                       reason="在原负载上主动探索允许范围内尚未验证的代表性策略。"))
        # S1: with a gpu_only incumbent, exhaust same-tier zero-restart GPU policies before
        # cross-tier CPU offload (restart + PCIe cost), unless a GPU pressure rule fired.
        gpu_pressure = any(
            isinstance(f, dict) and f.get("id") == "capacity_pressure" and f.get("status") == "triggered"
            for f in (monitoring.get("findings") or [])
        ) or any(isinstance(i, dict) and i.get("code") == "TRIAL_CPU_OFFLOAD" for i in window_ranked)
        tested_gpu_now = search.get("tested_gpu") or set()
        incumbent_gpu_now = config.get("gpu_policy", "gpu_lru")
        pending_gpu = [p for p in gpu_policies
                       if p in GPU_POLICIES and p != incumbent_gpu_now and p not in tested_gpu_now]
        if config.get("policy") == "gpu_only" and pending_gpu and not gpu_pressure:
            def _same_tier(item):
                return isinstance(item, dict) and item.get("id") in GPU_POLICIES and item.get("id") in gpu_policies
            ranked = [i for i in ranked if _same_tier(i)] + [i for i in ranked if not _same_tier(i)]
    blocked = free is None or offload_floor is None or free < offload_floor
    if search.get("screen"):
        host = (evidence.get("metrics") or {}).get("host_available_mb_min") or {}
        blocked |= ((host.get("observations") or 0) < 3 or host.get("value") is None
                    or offload_floor is None or host["value"] < offload_floor)
    skipped = []
    ev_metrics = evidence.get("metrics") if isinstance(evidence.get("metrics"), dict) else {}
    selection = analysis["selection"] = {
        "source_run_id": advice.get("run_id"), "window_seconds": evidence.get("window_seconds"),
        "start": evidence.get("start"), "end": evidence.get("end"), "samples": evidence.get("samples"),
        "decision_mode": decision_mode,
        "preview": (window_ranked or [None])[0], "skipped": skipped,
        "case_reuse": evidence.get("case_reuse"), "cost_warning": evidence.get("cost_warning"),
        "metrics": {name: (row.get("value") if isinstance(row, dict) else row) for name, row in ev_metrics.items()},
        "block_reuse": evidence.get("block_reuse"),
    }
    if replay_summary is not None:
        selection["offline_replay"] = replay_summary
    elif isinstance(offline_replay, dict):
        selection["offline_replay"] = {
            "source_run_id": offline_replay.get("source_run_id"),
            "status": offline_replay.get("status"),
            "trace_source": offline_replay.get("trace_source"),
            "recommended_gpu": list(offline_replay.get("recommended_gpu") or []),
            "recommended_cpu": list(offline_replay.get("recommended_cpu") or []),
        }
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
        if live and disable:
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
            if tried or candidate == config:
                skipped.append(dict(item, skip="已对照或当前配置"))
                continue
            selection.update(selected=item, reason=item.get("reason", ""))
            return candidate, item.get("code") or "window_candidate"
        if disable:
            candidate = dict(config, policy=name, cpu_kv_blocks=0)
            if (name, 0) in tested or candidate == config:
                skipped.append(dict(item, skip="已对照或当前配置"))
                continue
            selection.update(selected=item, reason=item.get("reason", ""))
            return candidate, item.get("code") or "window_candidate"
        if not budgets:
            skipped.append(dict(item, skip="未配置 CPU KV 预算"))
            continue
        desired = config_patch.get("cpu_kv_blocks") or config.get("cpu_kv_blocks") or (budgets[0] if budgets else 0)
        chosen = None
        for blocks in sorted(set(budgets), key=lambda b: (abs(b - desired), b)):
            candidate = dict(config, policy=name, cpu_kv_blocks=blocks)
            if (name, blocks) not in tested and candidate != config:
                chosen = candidate
                break
        if chosen is None:
            skipped.append(dict(item, skip="已对照或当前配置"))
            continue
        selection.update(selected=item, reason=item.get("reason", ""))
        return chosen, item.get("code") or "window_candidate"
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
    has_contention = repeated_contention(diagnosis)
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
    if config.get("policy") == "gpu_only" or can_offload:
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


NONDETERMINISTIC_VERBATIM_STRICT = 0.80
NONDETERMINISTIC_VERBATIM_MIN = 0.65
NONDETERMINISTIC_SIMILARITY_MIN = 0.77


def nondeterministic_drift_acceptable(verbatim_rate, similarity_rate=None, *,
                                      min_nondeterministic_consistency=NONDETERMINISTIC_VERBATIM_STRICT):
    """FP16 cache-hit micro drift:  >=80% verbatim, or >=65% verbatim with >=77% mean similarity."""
    if not _finite_number(verbatim_rate):
        return False
    if verbatim_rate >= min_nondeterministic_consistency:
        return True
    return (verbatim_rate >= NONDETERMINISTIC_VERBATIM_MIN and _finite_number(similarity_rate)
            and similarity_rate >= NONDETERMINISTIC_SIMILARITY_MIN)


def strict_output_required(*runs):
    """batch_invariant or expected_output checks demand byte-identical outputs."""
    for run in runs:
        if not isinstance(run, dict):
            continue
        if (run.get("config") or {}).get("batch_invariant"):
            return True
        if ((run.get("output_completeness") or {}).get("checked") or 0) > 0:
            return True
    return False


def _pair_outputs_acceptable(pair, base, candidate, *, min_nondeterministic_consistency=NONDETERMINISTIC_VERBATIM_STRICT):
    if base.get("output_digest") and base.get("output_digest") == candidate.get("output_digest"):
        return True
    # When batch_invariant is disabled on free-text workloads (no expected_output),
    # tolerate FP16 cache-hit micro drift; real corruption / rewrites stay rejected.
    if strict_output_required(base, candidate):
        return False
    return nondeterministic_drift_acceptable(
        pair.get("output_consistency_rate"), pair.get("output_similarity_rate"),
        min_nondeterministic_consistency=min_nondeterministic_consistency,
    )


def score_pair(pair):
    """Combine main-path (P50) and tail (P95) latency with throughput; count throughput once."""
    a, b = (pair[k]["request_summary"] for k in ("baseline", "candidate"))
    def change(key):
        return 100 * (b[key] - a[key]) / a[key]
    ttft_p95 = -change("client_ttft_ms_p95")
    if _finite_positive(a.get("client_ttft_ms_p50")) and _finite_positive(b.get("client_ttft_ms_p50")):
        ttft_p50 = -change("client_ttft_ms_p50")
        ttft = 0.6 * ttft_p50 + 0.4 * ttft_p95
    else:
        ttft_p50 = None
        ttft = ttft_p95
    phases = pair.get("phase_gains") or []
    if phases:
        # A strong phase must not hide a weak phase in the TTFT component.
        ttft = min(ttft, *phases)
    end_p95 = -change("client_e2e_ms_p95")
    if _finite_positive(a.get("client_e2e_ms_p50")) and _finite_positive(b.get("client_e2e_ms_p50")):
        end_p50 = -change("client_e2e_ms_p50")
        end = 0.6 * end_p50 + 0.4 * end_p95
    else:
        end_p50 = None
        end = end_p95
    tokens = change("successful_output_tokens_per_second")
    requests = change("successful_requests_per_second")
    capacity = (tokens + requests) / 2
    return dict(ttft=ttft, ttft_p50=ttft_p50, ttft_p95=ttft_p95,
                e2e=end, e2e_p50=end_p50, e2e_p95=end_p95,
                tokens=tokens, requests=requests, throughput=capacity,
                score=(ttft + end + capacity) / 3)


def _same_capacity_gpu_cache_gain(base, candidate):
    """Return (prefix_hit_gain_pct, eviction_reduction) for same-capacity GPU policy pairs."""
    b_cfg = base.get("config") or {}
    c_cfg = candidate.get("config") or {}
    if (b_cfg.get("gpu_policy", "gpu_lru") == c_cfg.get("gpu_policy", "gpu_lru")
            or b_cfg.get("policy") != c_cfg.get("policy")):
        return None, None
    if (b_cfg.get("gpu_kv_blocks") is not None and c_cfg.get("gpu_kv_blocks") is not None
            and b_cfg.get("gpu_kv_blocks") != c_cfg.get("gpu_kv_blocks")):
        return None, None
    b_cache = base.get("gpu_cache")
    c_cache = candidate.get("gpu_cache")
    if not isinstance(b_cache, dict) or not isinstance(c_cache, dict):
        return None, None
    base_hits = b_cache.get("prefix_block_hits")
    cand_hits = c_cache.get("prefix_block_hits")
    base_evict = b_cache.get("evicted_blocks")
    cand_evict = c_cache.get("evicted_blocks")
    if not (_finite_positive(base_hits) and _finite_number(cand_hits)
            and _finite_number(base_evict) and _finite_number(cand_evict)):
        return None, None
    return (cand_hits - base_hits) / base_hits * 100.0, base_evict - cand_evict


def evaluate_pairs(pairs, threshold, *, balanced=False, allow_dirty_worktree=False):
    gains = []
    if not pairs:
        return "inconclusive", "insufficient_paired_repeats", gains
    identity = pairs[0]["baseline"]["identities"]
    for pair in pairs:
        base, candidate = pair["baseline"], pair["candidate"]
        for run in (base, candidate):
            ids = run["identities"]
            dirty_bad = (not allow_dirty_worktree) and (ids["git_worktree_dirty"] is not False)
            if ids != identity or dirty_bad or any(v is None for v in ids.values()):
                return "inconclusive", "unverified_or_changed_experiment_identity", gains
            metrics = run["request_summary"]
            if (metrics["successful_requests"] < 100 or metrics["successful_requests"] != run["config"]["requests"]
                    or run["output_count"] != metrics["successful_requests"] or metrics.get("failed_requests") != 0):
                return "inconclusive", "insufficient_successful_requests", gains
        if base["config"].get("concurrency", 1) != candidate["config"].get("concurrency", 1):
            return "inconclusive", "load_change_diagnostic_only", gains
        if not _pair_outputs_acceptable(pair, base, candidate):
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
            available = candidate.get("host_available_mb_min")
            floor = candidate.get("host_memory_floor_mb")
            if not _finite_number(available):
                return "inconclusive", "candidate_host_memory_unobserved", gains
            if _finite_number(floor) and available <= floor:
                return "rollback", "candidate_host_memory_below_floor", gains
        a, b = before.get("client_ttft_ms_p95"), after.get("client_ttft_ms_p95")
        if not (_finite_positive(a) and _finite_positive(b)):
            return "inconclusive", "ttft_unavailable", gains
        for run in (base, candidate):
            problem = output_problem(run.get("output_completeness"), run["config"]["requests"])
            if problem:
                return "inconclusive", problem, gains
        gains.append((a - b) / a * 100)
        problem = performance_problem(before, after, evidence_only=balanced)
        if problem:
            return ("inconclusive" if problem == "performance_evidence_missing" else "rollback"), problem, gains
    if len(gains) < 3:
        return "inconclusive", "insufficient_paired_repeats", gains
    if balanced:
        if any(p.get("phase_missing") for p in pairs):
            return "inconclusive", "phase_evidence_missing", gains
        components = [score_pair(p) for p in pairs]
        scores = [c["score"] for c in components]
        if not all(math.isfinite(v) for v in scores):
            return "inconclusive", "performance_evidence_missing", gains
        eps = 1e-9
        majority_positive = sum(s > eps for s in scores) * 3 >= len(scores) * 2
        if median(scores) > threshold + eps and majority_positive:
            return "accept", "composite_passed", gains
        cache_gains = [_same_capacity_gpu_cache_gain(p["baseline"], p["candidate"]) for p in pairs]
        all_cache_gain = all(
            h is not None and ev is not None and h >= 20.0 - eps and ev > 0
            for h, ev in cache_gains
        )
        e2e_comp_gains = [c["e2e"] for c in components]
        ttft_comp_gains = [c["ttft"] for c in components]
        throughput_comp_gains = [c["throughput"] for c in components]
        if (all_cache_gain
                and median(scores) > eps
                and majority_positive
                and max(median(ttft_comp_gains), median(e2e_comp_gains), median(throughput_comp_gains)) >= 1.5 - eps
                and min(scores) >= -3.0 - eps
                and min(ttft_comp_gains) >= -3.0 - eps
                and min(gains) >= -3.0 - eps):
            return "accept", "composite_passed_with_cache_hit_gain", gains
        if median(scores) <= threshold + eps:
            return "rollback", "composite_below_threshold", gains
        return "rollback", "composite_unstable", gains
    if min(gains) <= threshold:
        return "rollback", "paired_ttft_gain_below_threshold", gains
    return "accept", "paired_ttft_gain_above_threshold", gains


def diagnostic_action(config, analysis, *, tried_concurrencies=None, live=False, run_action=None):
    """Map structured diagnosis findings into a single-variable experiment candidate."""
    if not isinstance(analysis, dict) or live:
        return None, None, None
    # Safety priority: never bypass memory reclaim or low host memory checks.
    if _memory_reclaim(analysis):
        return None, "reduce_cpu_kv_blocks_or_disable_offload", {"trigger": "memory_reclaim"}
    monitoring = analysis.get("kv_monitoring") if isinstance(analysis.get("kv_monitoring"), dict) else {}
    metrics = monitoring.get("metrics") if isinstance(monitoring.get("metrics"), dict) else {}
    free = (metrics.get("host_available_mb_min") or {}).get("value") if isinstance(metrics.get("host_available_mb_min"), dict) else None
    thresholds = (monitoring.get("profile") or {}).get("thresholds") if isinstance(monitoring.get("profile"), dict) else {}
    low_floor = thresholds.get("host_available_mb_low") if isinstance(thresholds, dict) else None
    if free is not None and low_floor is not None and free <= low_floor and config.get("policy") != "gpu_only":
        return None, None, None

    action_info = run_action if isinstance(run_action, dict) else {}
    decision_record = analysis.get("decision_record") if isinstance(analysis.get("decision_record"), dict) else {}
    final_decision = decision_record.get("final_decision") if isinstance(decision_record.get("final_decision"), dict) else {}
    diagnosis = analysis.get("diagnosis") if isinstance(analysis.get("diagnosis"), dict) else {}
    dec_code = action_info.get("decision") or final_decision.get("decision")
    next_act = action_info.get("next_action") or final_decision.get("next_action") or final_decision.get("recommended_next_action")
    if not repeated_contention(diagnosis):
        return None, None, None
    cur = int(config.get("concurrency", 1))
    tried = set(tried_concurrencies or ())
    if cur <= 1:
        return None, "concurrency_already_minimal", {
            "trigger": "cpu_contention",
            "source": action_info.get("source", "analysis"),
            "from_concurrency": cur,
            "decision": dec_code,
            "next_action": next_act,
        }
    target = cur - 1 if cur <= 3 else max(1, cur // 2)
    meta = {
        "trigger": "cpu_contention",
        "source": action_info.get("source", "analysis"),
        "from_concurrency": cur,
        "to_concurrency": target,
        "decision": dec_code,
        "next_action": next_act,
    }
    if target in tried:
        return None, "concurrency_already_tested", meta
    return dict(config, concurrency=target), "compare_cpu_contention_lower_concurrency", meta


def _balanced_pair_passes(ttft_gain_pct, throughput_gain_pct, threshold):
    if not (_finite_number(ttft_gain_pct) and _finite_number(throughput_gain_pct) and _finite_number(threshold)):
        return False
    eps = 1e-9
    return (
        max(ttft_gain_pct, throughput_gain_pct) >= threshold - eps
        and min(ttft_gain_pct, throughput_gain_pct) >= -threshold - eps
    )


def evaluate_quick_pair(pairs, threshold=5.0):
    """Balanced exploration judgment for short paired runs. Does NOT grant formal acceptance."""
    gains = []
    throughput_gains = []
    req_s_gains = []
    pair_details = []
    if not pairs:
        return "inconclusive", "insufficient_paired_repeats", {
            "ttft_p95_gain_pct": gains,
            "throughput_gain_pct": throughput_gains,
            "req_s_gain_pct": req_s_gains,
            "pairs": pair_details,
        }
    for pair in pairs:
        base, candidate = pair["baseline"], pair["candidate"]
        b_cfg, c_cfg = base.get("config") or {}, candidate.get("config") or {}
        if (b_cfg.get("requests") != c_cfg.get("requests")
                or b_cfg.get("model_path") != c_cfg.get("model_path")
                or b_cfg.get("workload_path") != c_cfg.get("workload_path")
                or bool(b_cfg.get("disable_thinking")) != bool(c_cfg.get("disable_thinking"))):
            return "inconclusive", "pair_configuration_mismatch", {
                "ttft_p95_gain_pct": gains,
                "throughput_gain_pct": throughput_gains,
                "req_s_gain_pct": req_s_gains,
                "pairs": pair_details,
            }
        for run in (base, candidate):
            metrics = run.get("request_summary") or {}
            expected_n = run["config"]["requests"]
            if (not metrics.get("successful_requests")
                    or metrics.get("successful_requests") != expected_n
                    or run.get("output_count") != metrics.get("successful_requests")
                    or metrics.get("failed_requests", 0) != 0):
                return "inconclusive", "incomplete_successful_requests", {
                    "ttft_p95_gain_pct": gains,
                    "throughput_gain_pct": throughput_gains,
                    "req_s_gain_pct": req_s_gains,
                    "pairs": pair_details,
                }
            comp = run.get("output_completeness")
            problem = output_problem(comp, expected_n)
            if problem:
                return "inconclusive", problem, {
                    "ttft_p95_gain_pct": gains,
                    "throughput_gain_pct": throughput_gains,
                    "req_s_gain_pct": req_s_gains,
                    "pairs": pair_details,
                }
        if not _pair_outputs_acceptable(pair, base, candidate):
            return "inconclusive", "output_mismatch", {
                "ttft_p95_gain_pct": gains,
                "throughput_gain_pct": throughput_gains,
                "req_s_gain_pct": req_s_gains,
                "pairs": pair_details,
            }
        if base["config"].get("gpu_policy", "gpu_lru") != candidate["config"].get("gpu_policy", "gpu_lru"):
            for run in (base, candidate):
                observed = run.get("gpu_cache") or {}
                if observed.get("gpu_policy") != run["config"].get("gpu_policy", "gpu_lru"):
                    return "inconclusive", "gpu_policy_unverified", {
                        "ttft_p95_gain_pct": gains,
                        "throughput_gain_pct": throughput_gains,
                        "req_s_gain_pct": req_s_gains,
                        "pairs": pair_details,
                    }
            if not any((run.get("gpu_cache") or {}).get("evicted_blocks") for run in (base, candidate)):
                return "rollback", "no_gpu_eviction_observed", {
                    "ttft_p95_gain_pct": gains,
                    "throughput_gain_pct": throughput_gains,
                    "req_s_gain_pct": req_s_gains,
                    "pairs": pair_details,
                }
        before, after = base["request_summary"], candidate["request_summary"]
        if candidate["config"]["policy"] in CPU_POLICIES:
            available = candidate.get("host_available_mb_min")
            floor = candidate.get("host_memory_floor_mb")
            if not _finite_number(available):
                return "inconclusive", "candidate_host_memory_unobserved", {
                    "ttft_p95_gain_pct": gains,
                    "throughput_gain_pct": throughput_gains,
                    "req_s_gain_pct": req_s_gains,
                    "pairs": pair_details,
                }
            if _finite_number(floor) and available <= floor:
                return "rollback", "candidate_host_memory_below_floor", {
                    "ttft_p95_gain_pct": gains,
                    "throughput_gain_pct": throughput_gains,
                    "req_s_gain_pct": req_s_gains,
                    "pairs": pair_details,
                }
        if (before.get("slo") or {}).get("configured"):
            after_slo = after.get("slo") or {}
            if after_slo.get("unknown") or after_slo.get("violation") or not after_slo.get("configured"):
                return "rollback", "candidate_failed_slo", {
                    "ttft_p95_gain_pct": gains,
                    "throughput_gain_pct": throughput_gains,
                    "req_s_gain_pct": req_s_gains,
                    "pairs": pair_details,
                }
        ttft_a, ttft_b = before.get("client_ttft_ms_p95"), after.get("client_ttft_ms_p95")
        tok_a = before.get("successful_output_tokens_per_second")
        tok_b = after.get("successful_output_tokens_per_second")
        if not (_finite_positive(ttft_a) and _finite_positive(ttft_b)
                and _finite_positive(tok_a) and _finite_positive(tok_b)):
            return "inconclusive", "key_metrics_unavailable", {
                "ttft_p95_gain_pct": gains,
                "throughput_gain_pct": throughput_gains,
                "req_s_gain_pct": req_s_gains,
                "pairs": pair_details,
            }
        ttft_gain = (ttft_a - ttft_b) / ttft_a * 100.0
        p50_a, p50_b = before.get("client_ttft_ms_p50"), after.get("client_ttft_ms_p50")
        if _finite_positive(p50_a) and _finite_positive(p50_b):
            ttft_p50_gain = (p50_a - p50_b) / p50_a * 100.0
            effective_ttft_gain = 0.6 * ttft_p50_gain + 0.4 * ttft_gain
        else:
            ttft_p50_gain = None
            effective_ttft_gain = ttft_gain
        tok_gain = (tok_b - tok_a) / tok_a * 100.0
        req_a = before.get("successful_requests_per_second")
        req_b = after.get("successful_requests_per_second")
        req_gain = ((req_b - req_a) / req_a * 100.0) if (_finite_positive(req_a) and _finite_number(req_b)) else None
        gains.append(ttft_gain)
        throughput_gains.append(tok_gain)
        if req_gain is not None:
            req_s_gains.append(req_gain)
        passed = _balanced_pair_passes(effective_ttft_gain, tok_gain, threshold) and ttft_gain >= -threshold - 1e-9
        hit_gain_pct, eviction_reduction = _same_capacity_gpu_cache_gain(base, candidate)
        eps = 1e-9
        cache_hit_pass = (
            hit_gain_pct is not None
            and eviction_reduction is not None
            and hit_gain_pct >= 20.0 - eps
            and eviction_reduction > 0
            and max(effective_ttft_gain, tok_gain) >= 1.5 - eps
            and min(effective_ttft_gain, ttft_gain, tok_gain) >= -3.0 - eps
        )
        pair_details.append({
            "repeat": pair.get("repeat"),
            "baseline_ttft_p95_ms": ttft_a,
            "candidate_ttft_p95_ms": ttft_b,
            "ttft_p95_gain_pct": ttft_gain,
            "ttft_p50_gain_pct": ttft_p50_gain,
            "effective_ttft_gain_pct": effective_ttft_gain,
            "baseline_tok_s": tok_a,
            "candidate_tok_s": tok_b,
            "throughput_gain_pct": tok_gain,
            "baseline_req_s": req_a,
            "candidate_req_s": req_b,
            "req_s_gain_pct": req_gain,
            "prefix_hit_gain_pct": round(hit_gain_pct, 4) if hit_gain_pct is not None else None,
            "eviction_reduction": eviction_reduction,
            "balanced_pass": passed,
            "cache_hit_pass": cache_hit_pass,
        })
    details = {
        "ttft_p95_gain_pct": gains,
        "throughput_gain_pct": throughput_gains,
        "req_s_gain_pct": req_s_gains,
        "pairs": pair_details,
    }
    if all(p["balanced_pass"] for p in pair_details):
        return "provisional_accept", "exploration_balanced_gain", details
    if all(p["cache_hit_pass"] for p in pair_details):
        return "provisional_accept", "exploration_cache_hit_gain", details
    return "rollback", "exploration_gain_below_threshold", details


register_strategy("adaptive_lru", propose, evaluate_pairs)
register_strategy("adaptive_multi", propose_multi, evaluate_pairs, continue_on_rejection=True)
