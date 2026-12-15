"""Rank CPU eviction policies from one measured window of offload-manager events."""
from collections import Counter
import json
from statistics import median


def summarize(path, start, end, capacity, *, run_id=None):
    result = {"status": "insufficient_data", "preferred": {}, "source": path.name, "corrupt_lines": 0}
    if start is None or end is None or end <= start or not capacity or capacity < 0 or not path.is_file():
        return result
    halves = [Counter(), Counter()]
    admitted, loaded, evicted = {}, {}, {}
    admission_seq = completed = unused = returns = hot_returns = cpu_ns = evictions = corrupt_lines = 0
    gaps, ages = [], []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise TypeError("Event line must be a JSON object")
                if row.get("synthetic") or (run_id and row.get("run_id") != run_id):
                    continue
                t = row["monotonic_ns"]
                op = row["operation"]
                keys = row["keys"]
                if (isinstance(t, bool) or not isinstance(t, (int, float))
                        or not isinstance(keys, list) or any(not isinstance(k, str) for k in keys)):
                    raise TypeError("Invalid block reuse event fields")
                mgr_cpu = row.get("manager_cpu_ns", 0)
                if isinstance(mgr_cpu, bool) or not isinstance(mgr_cpu, (int, float)):
                    raise TypeError("Invalid manager_cpu_ns")
            except (json.JSONDecodeError, KeyError, TypeError):
                corrupt_lines += 1
                continue
            if not start <= t < end:
                continue
            cpu_ns += mgr_cpu
            for key in keys:
                if op == "store" and key not in admitted:
                    admitted[key] = [admission_seq, 0]
                    admission_seq += 1
                    evicted.pop(key, None)
                elif op == "reserve":
                    life = admitted.pop(key, None)
                    if life is not None:
                        completed += 1
                        unused += life[1] == 0
                    evictions += 1
                    evicted[key] = bool(life and life[1] >= 2)
                elif op == "miss" and key in evicted:
                    returns += 1
                    hot_returns += evicted.pop(key)
                elif op == "load":
                    halves[int(2 * (t - start) >= end - start)][key] += 1
                    if key in loaded:
                        gaps.append(t - loaded[key])
                    loaded[key] = t
                    if key in admitted:
                        seq, hits = admitted[key]
                        ages.append(admission_seq - seq - 1)
                        admitted[key][1] = hits + 1

    counts = halves[0] + halves[1]
    loads = counts.total()
    single = sum(n == 1 for n in counts.values()) / len(counts) if counts else None
    # Repeatedly loaded in BOTH time halves. A one-time scan cannot count as a stable hot set.
    hot = {k for k in halves[0] if min(halves[0][k], halves[1][k]) >= 2}
    hot_share = min(sum(half[k] for k in hot) / max(1, half.total()) for half in halves)
    recent = sum(g <= (end - start) / 8 for g in gaps) / len(gaps) if gaps else None
    young = sum(age < max(1, capacity // 4) for age in ages) / len(ages) if ages else None
    unused_share = unused / completed if completed else None
    result.update(loads=loads, distinct_loaded=len(counts), repeated_intervals=len(gaps),
                  median_reload_gap_ms=median(gaps) / 1e6 if gaps else None,
                  recent_repeat_fraction=recent, stable_hot_load_fraction=hot_share,
                  single_load_fraction=single, completed_residencies=completed,
                  unused_eviction_fraction=unused_share, observed_evictions=evictions,
                  post_eviction_misses=returns, repeatedly_loaded_then_missed=hot_returns,
                  young_load_fraction=young, store_manager_cpu_fraction=cpu_ns / (end - start),
                  corrupt_lines=corrupt_lines)
    preferred = result["preferred"]
    if evictions and loads >= 16 and len(counts) >= 4:
        if 0 < len(hot) <= len(counts) / 4 and hot_share >= .5:
            preferred["cpu_lfu"] = "stable_frequent_blocks"
        if single >= .5 and hot_returns:
            preferred["cpu_lru2"] = "one_time_loads_and_post_eviction_misses"
        if len(gaps) >= 8 and recent >= .75:
            if result["store_manager_cpu_fraction"] >= .02:
                preferred["cpu_clock"] = "recent_reuse_with_store_cpu_cost"
            preferred["cpu_lru"] = "recent_reuse"
        if len(ages) >= 16 and completed >= 8 and young >= .8 and not returns:
            preferred["cpu_fifo"] = "loads_concentrated_on_new_admissions"
    if completed >= 8 and unused_share >= .75:
        preferred["cpu_sieve"] = "evicted_without_load"
    if loads >= 16 and len(counts) >= 4 and not preferred and completed >= 8:
        preferred["cpu_random"] = "control_without_clear_reuse_pattern"
    result["status"] = "ranked" if preferred else "insufficient_data"
    return result
