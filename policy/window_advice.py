"""Choose one next-run change from observed reuse, pressure and transfer cost."""
from collections import Counter

from contracts.cache import CPU_POLICIES, GPU_POLICIES
from contracts.schema import utc_now
from policy.monitoring import epoch


REUSE_REASONS = {
    "stable_frequent_blocks": "少量块在前后半段均反复加载，优先保留高频块。",
    "one_time_loads_and_post_eviction_misses": "单次访问多，曾反复加载的块淘汰后又被请求，试用两次访问历史。",
    "recent_reuse_with_store_cpu_cost": "短期复用多，且写入管理占用较高，试用 CLOCK 降低维护成本。",
    "recent_reuse": "重复加载间隔较短，优先保留最近访问的块。",
    "loads_concentrated_on_new_admissions": "复用集中在新写入的块，且未观察到淘汰后再次请求。",
    "evicted_without_load": "至少 75% 已结束驻留的块未被加载，试用 SIEVE 保护访问过的块。",
    "control_without_clear_reuse_pattern": "复用规律不明确，随机替换仅作为对照。",
}


def request_reuse(records, start, end):
    """Case IDs are workload proxies, never treated as GPU block identities."""
    cases = sorted((epoch(r["started_at_utc"]), str(r["case_id"])) for r in records
                   if r.get("success") and r.get("case_id") is not None)
    halves = [Counter(), Counter()]
    last = {}
    repeats = recent = 0
    for i, (ts, key) in enumerate(cases):
        halves[int(ts >= (start + end) / 2)][key] += 1
        if key in last:
            repeats += 1
            recent += i - last[key] <= 2
        last[key] = i
    counts = halves[0] + halves[1]
    hot = {k for k in halves[0] if min(halves[0][k], halves[1][k]) >= 2}
    return {
        "requests": len(cases), "distinct_cases": len(counts),
        "stable_hot_share": min(sum(h[k] for k in hot) / max(1, h.total()) for h in halves)
                            if len(hot) * 4 <= len(counts) else 0,
        "single_share": sum(v == 1 for v in counts.values()) / max(1, len(counts)),
        "repeats": repeats, "short_repeats": recent,
    }


def choose(current, evidence, thresholds, budget):
    metrics = evidence["metrics"]
    reuse = evidence["block_reuse"]
    cases = evidence["case_reuse"]
    cpu = current["policy"]
    gpu = current["gpu_policy"]
    reasons = {}

    def value(key):
        return metrics[key]["value"]

    def result(key, code, why):
        candidate = current.copy()
        if key in GPU_POLICIES:
            candidate["gpu_policy"] = key
        elif key:
            candidate.update(policy=key, cpu_kv_blocks=0 if key == "gpu_only" else current["cpu_kv_blocks"] or budget)
        if key:
            reasons[key] = why
        evidence["candidates"] = [
            {"id": name, "selected": name == key, "current": name in (cpu, gpu),
             "reason": reasons.get(name)}
            for name in (*GPU_POLICIES, "gpu_only", *CPU_POLICIES)
        ]
        return {
            "interface_version": "1.0", "run_id": evidence["run_id"], "created_at_utc": utc_now(),
            "apply_mode": "next_run", "strategy_id": candidate["policy"], "config_patch": candidate,
            "reason": why, "reason_codes": [code], "evidence": evidence,
            "requires_comparison": True, "causality_established": False,
            "limitations": ["按窗口特征推荐下一轮对照，未实测其他策略的性能。",
                            "请求用例只反映负载重复规律，不能证明 GPU 块复用。",
                            "CPU 块预算为实验参数，需核实可用内存。"],
        }

    if evidence["samples"] < 3:
        return result(None, "INSUFFICIENT_DATA", "连续有效采样不足 3 次，请延长窗口或选择其他实验。")
    memory = value("host_available_mb_min")
    if cpu != "gpu_only" and memory is not None and memory <= thresholds.host_available_mb_low:
        return result("gpu_only", "HOST_MEMORY_LOW", "窗口内整机可用内存触及下限，优先对照关闭 CPU 卸载。")
    if metrics["kv_usage_peak"]["observations"] < 3:
        return result(None, "INSUFFICIENT_DATA", "有效的单一 vLLM 实例 KV 使用率不足 3 次，暂不调整。")

    queried = (value("prefix_queries") or 0) >= thresholds.min_query_tokens
    low_hits = queried and value("prefix_hit_ratio") is not None and value("prefix_hit_ratio") <= thresholds.prefix_hit_ratio_low
    pressure = (value("kv_high_usage_streak") or 0) >= max(2, thresholds.pressure_consecutive_samples)
    pressure |= (value("preemptions") or 0) > 0
    if cpu != "gpu_only":
        slow = (metrics["reload_ms_p95"]["observations"] >= thresholds.min_transfer_jobs
                and (value("reload_ms_p95") or 0) >= thresholds.reload_ms_p95_high)
        if slow:
            reasons["gpu_only"] = "CPU 回载 P95 较高，可对照关闭卸载并测量重算代价。"
        if slow and metrics["total_hit_ratio"]["queried_tokens"] >= thresholds.min_query_tokens and (
                value("total_hit_ratio") or 0) <= thresholds.prefix_hit_ratio_low:
            return result("gpu_only", "SLOW_LOW_REUSE", "CPU 回载慢且总命中率低，优先比较关闭卸载的效果。")
        for name, reason in reuse.get("preferred", {}).items():
            reasons[name] = REUSE_REASONS[reason]
        # Specific signals take precedence over generic recency. Random is a control.
        for name in ("cpu_lfu", "cpu_lru2", "cpu_clock", "cpu_sieve", "cpu_fifo", "cpu_lru"):
            if name in reasons:
                return result(name, reuse["preferred"][name], reasons[name])

    if pressure or low_hits:
        if cases["requests"] >= 16 and cases["distinct_cases"] >= 4:
            if cases["stable_hot_share"] >= .5:
                return result("gpu_lfu", "STABLE_CASES", "少量用例在前后半段各占至少一半请求，优先保留高频前缀。")
            if cases["single_share"] >= .5 and cases["repeats"] >= 4:
                return result("gpu_slru", "SCAN_AND_REUSE", "一次性用例和重复请求并存，分段 LRU 可隔离扫描流量。")
            if cases["repeats"] >= 8 and cases["short_repeats"] >= .75 * cases["repeats"]:
                return result("gpu_lru", "RECENT_CASES", "重复用例多在两次请求内返回，优先保留近期前缀。")
        if cpu == "gpu_only" and (pressure or cases["repeats"] >= 8):
            headroom = (metrics["host_available_mb_min"]["observations"] >= 3
                        and memory is not None and memory >= thresholds.host_available_mb_for_offload)
            if headroom:
                return result("cpu_lru", "TRIAL_CPU_OFFLOAD",
                              ("连续高占用或发生抢占" if pressure else "请求重复但本地前缀命中率低")
                              + "，且主机内存有余量，先试 CPU LRU 并采集块事件。")
        if pressure and low_hits:
            return result("gpu_clock", "PRESSURE_LOW_HITS", "缓存承压且本地命中率低，试用 CLOCK 给近期访问块第二次机会。")
    if cpu != "gpu_only" and not reuse.get("preferred"):
        return result(None, "INSUFFICIENT_DATA", "块级复用证据不足，保留当前策略。可延长采样或启用块事件采集。")
    return result(None, "KEEP_BASELINE", "窗口内没有充分证据支持切换策略，保留当前配置。")
