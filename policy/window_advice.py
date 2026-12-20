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
    """Group by tokenized inputs only. Old runs without fingerprints supply no reuse signal."""
    cases = []
    for r in records:
        if not isinstance(r, dict) or not r.get("success") or not r.get("input_prefix_sha256"):
            continue
        ts = epoch(r.get("started_at_utc"))
        if ts is not None:
            cases.append((ts, r["input_prefix_sha256"]))
    cases.sort()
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
    ranked = []
    signals = {}

    def value(key):
        return metrics[key]["value"]

    def offer(name, code, why):
        # Keep matches for the incumbent visible, but never schedule a no-op.
        if name not in signals:
            signals[name] = why
            if name not in (cpu, gpu):
                ranked.append({"id": name, "code": code, "reason": why})

    def result(code="KEEP_BASELINE", why="窗口内没有充分证据支持切换策略，保留当前配置。"):
        candidate = current.copy()
        key = None
        if ranked:
            first = ranked[0]
            key, code, why = first["id"], first["code"], first["reason"]
            if key in GPU_POLICIES:
                candidate["gpu_policy"] = key
            else:
                candidate.update(policy=key, cpu_kv_blocks=0 if key == "gpu_only" else current["cpu_kv_blocks"] or budget)
        evidence["ranked"] = ranked
        evidence["candidates"] = [
            {"id": name, "selected": name == key, "current": name in (cpu, gpu),
             "reason": signals.get(name)}
            for name in (*GPU_POLICIES, "gpu_only", *CPU_POLICIES)
        ]
        return {
            "interface_version": "1.0", "run_id": evidence["run_id"], "created_at_utc": utc_now(),
            "apply_mode": "next_run", "strategy_id": candidate["policy"], "config_patch": candidate,
            "reason": why, "reason_codes": [code], "evidence": evidence,
            "requires_comparison": True, "causality_established": False,
            "limitations": ["按窗口特征推荐下一轮对照，未实测其他策略的性能。",
                            "按输入前 128 个 Token 的指纹统计重复，短输入取全文。指纹相同不代表缓存命中。",
                            "CPU 块预算为实验参数，需核实可用内存。"],
        }

    memory = value("host_available_mb_min")
    if cpu != "gpu_only" and memory is not None and memory <= thresholds.host_available_mb_low:
        offer("gpu_only", "HOST_MEMORY_LOW", f"窗口最低可用内存 {memory:.0f} MB 触及下限，优先对照关闭 CPU 卸载。")
        return result()
    if evidence["samples"] < 3 or metrics["kv_usage_peak"]["observations"] < 3:
        return result("INSUFFICIENT_DATA", "连续窗口内有效 KV 采样不足 3 次，请延长窗口或检查采集。")

    queried = (value("prefix_queries") or 0) >= thresholds.min_query_tokens
    hits = value("prefix_hit_ratio")
    low_hits = queried and hits is not None and hits <= thresholds.prefix_hit_ratio_low
    pressure = (value("kv_high_usage_streak") or 0) >= max(2, thresholds.pressure_consecutive_samples)
    pressure |= (value("preemptions") or 0) > 0
    headroom = (metrics["host_available_mb_min"]["observations"] >= 3
                and memory is not None and memory >= thresholds.host_available_mb_for_offload)
    if cpu != "gpu_only":
        slow = (metrics["reload_ms_p95"]["observations"] >= thresholds.min_transfer_jobs
                and (value("reload_ms_p95") or 0) >= thresholds.reload_ms_p95_high)
        total = value("total_hit_ratio")
        if slow and metrics["total_hit_ratio"]["queried_tokens"] >= thresholds.min_query_tokens and (
                total is not None and total <= thresholds.prefix_hit_ratio_low):
            offer("gpu_only", "SLOW_LOW_REUSE",
                  f"回载 P95 为 {value('reload_ms_p95'):.1f} ms，总命中率仅 {total:.1%}，先对照关闭卸载。")
        elif slow:
            evidence["cost_warning"] = "回载偏慢，但未证实总命中率低，单凭回载耗时无法判定卸载收益。"
        if not headroom:
            return result("INSUFFICIENT_DATA", "主机可用内存证据或余量不足，暂停新增对照。")
        if reuse.get("status") == "ranked":
            for name in ("cpu_lfu", "cpu_lru2", "cpu_clock", "cpu_sieve", "cpu_fifo", "cpu_lru", "cpu_random"):
                reason = reuse["preferred"].get(name)
                if reason:
                    offer(name, reason, REUSE_REASONS[reason])

    if pressure or low_hits:
        if cases["requests"] >= 16 and cases["distinct_cases"] >= 4:
            if cases["stable_hot_share"] >= .5:
                offer("gpu_lfu", "STABLE_CASES",
                      f"热点前缀在前后半段的占比均达到 {cases['stable_hot_share']:.1%}，优先保留高频前缀。")
            elif cases["single_share"] >= .5 and cases["repeats"] >= 4:
                offer("gpu_slru", "SCAN_AND_REUSE",
                      f"仅访问一次的前缀占 {cases['single_share']:.1%}，又有 {cases['repeats']} 次重访，用分段 LRU 隔离扫描流量。")
            elif cases["repeats"] >= 8 and cases["short_repeats"] >= .75 * cases["repeats"]:
                offer("gpu_lru", "RECENT_CASES",
                      f"{cases['repeats']} 次重访中有 {cases['short_repeats']} 次间隔不超过两次请求，优先保留近期前缀。")
        repeated = cases["repeats"] >= 8
        if cpu == "gpu_only" and headroom and (pressure or repeated):
            cause = "连续高占用或发生抢占" if pressure else f"重访 {cases['repeats']} 次，本地命中率仅 {hits:.1%}"
            offer("cpu_lru", "TRIAL_CPU_OFFLOAD",
                  f"{cause}，最低可用内存 {memory:.0f} MB，先试 CPU LRU 并采集块事件。")
        if low_hits and (pressure or repeated) and not any(name in signals for name in GPU_POLICIES):
            offer("gpu_clock", "PRESSURE_LOW_HITS" if pressure else "REPEATED_LOW_HITS",
                  f"本地命中率仅 {hits:.1%}，且存在{'缓存压力' if pressure else '重复访问'}，试用 CLOCK 给近期访问块第二次机会。")
    if cpu != "gpu_only" and not signals:
        return result("INSUFFICIENT_DATA", "块级复用证据不足，保留当前策略。可延长采样或启用块事件采集。")
    return result()
