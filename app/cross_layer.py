"""Run-scoped temporal evidence joining kernel, cache and request observations."""
import math
from collections import defaultdict
from sys import maxsize

from app.timeline import build, stamp
from policy.monitoring import epoch, number


def correlate(out, manifest, monitoring):
    start = epoch(manifest.get("measurement_started_at_utc"))
    end = epoch(manifest.get("measurement_finished_at_utc"))
    width = manifest["config"].get("sample_interval_ms", 1000) / 1000
    result = {"version": 1, "status": "insufficient_data", "run_id": out.name,
              "causality_established": False, "window_ms": width * 1000,
              "findings": [], "missing": [], "source_counts": {}}
    sched = manifest.get("sources", {}).get("sched") or {}
    if (sched.get("quality") or {}).get("status") == "degraded":
        result["missing"].append("reliable_target_ebpf")
        result["quality_issues"] = sched["quality"]["issues"]
        return result
    if start is None or end is None or end <= start:
        result["missing"].append("measurement_window")
        return result
    timeline = build(out, stamp(start), stamp(end), limit=maxsize)
    result["invalid_records"] = timeline["invalid_records"]
    bins = defaultdict(lambda: {"kernel": [], "cache": [], "requests": []})
    target_windows = set()
    thresholds = monitoring["profile"]["thresholds"]
    seen = set()
    for event in timeline["events"]:
        source, data, metric = event["source"], event["data"], event["metric"]
        index = max(0, math.floor((event["epoch_s"] - start) / width))
        result["source_counts"][source] = result["source_counts"].get(source, 0) + 1
        if source == "ebpf" and data.get("scope") == "target_threads":
            seen.add("target_ebpf")
            target_windows.add(index)
            duration = number(data.get("value"))
            limit_ms = {"wakeup_to_run_latency": 5, "runnable_wait": 8,
                        "direct_reclaim": 10, "compaction": 15, "blocked": 25}.get(metric)
            if metric == "blocked" and (data.get("ret") == -110 or (duration is not None and duration >= 500_000_000)):
                continue
            if limit_ms and duration is not None and duration >= limit_ms * 1_000_000:
                bins[index]["kernel"].append({
                    "metric": metric, "value_ms": duration / 1_000_000, "threshold_ms": limit_ms,
                    "tid": data.get("tid"), "collector_id": data.get("collector_id"),
                    "batch_id": data.get("batch_id"), "dropped_events": data.get("dropped_events"),
                    "timestamp": event["timestamp"], "scope": data["scope"],
                })
        elif source == "snapshot" and data.get("sources", {}).get("kv") == "vllm":
            usage = number(data.get("kv", {}).get("usage_ratio"))
            if usage is not None and 0 <= usage <= 1:
                seen.add("kv")
                bins[index]["cache"].append({"metric": "kv_usage_ratio", "value": usage,
                                             "source": "snapshots.jsonl", "timestamp": event["timestamp"]})
        elif source in ("cache", "cache_hook") and metric == "transfer" and data.get("status") == "completed":
            if data.get("direction") == "cpu_to_gpu":
                seen.add("kv")
                ms = number(data.get("elapsed_ms"))
                if source == "cache" and data.get("elapsed_ns") is not None:
                    ms = data["elapsed_ns"] / 1_000_000
                bins[index]["cache"].append({"metric": "reload_ms", "value": ms,
                                             "source": data.get("batch_id") or "kv_transfers.jsonl",
                                             "timestamp": event["timestamp"]})
        elif source == "request" and data.get("success"):
            ttft = number(data.get("ttft_ms"))
            if ttft is None or ttft < 0:
                continue
            first_token = min(end, event["epoch_s"] + ttft / 1000)
            if first_token < start:
                continue
            seen.add("ttft")
            last = math.floor((first_token - start) / width)
            for i in range(index, min(last + 1, math.ceil((end - start) / width))):
                bins[i]["requests"].append({"request_id": data.get("request_id"), "ttft_ms": ttft})
    result["missing"] = sorted({"target_ebpf", "kv", "ttft"} - seen)
    result["aligned_windows"] = sum(1 for i in target_windows
                                    if bins[i]["cache"] and bins[i]["requests"])
    categories = set()
    for index, evidence in sorted(bins.items()):
        if not evidence["kernel"] or not evidence["cache"]:
            continue
        high_kv = any(x["value"] is not None and x["value"] >= (
            thresholds["gpu_pressure_ratio"] if x["metric"] == "kv_usage_ratio" else thresholds["reload_ms_p95_high"]
        ) for x in evidence["cache"])
        k_metrics = {x["metric"] for x in evidence["kernel"]}
        if k_metrics & {"direct_reclaim", "compaction"}:
            category = "memory_reclaim"
            next_action = "reduce_cpu_kv_blocks_or_disable_offload"
        elif k_metrics & {"wakeup_to_run_latency", "runnable_wait"}:
            category = "scheduling_contention"
            next_action = "repeat_with_host_contention_controlled"
        else:
            category = "sync_contention"
            next_action = "compare_concurrency_with_fixed_cache"
        categories.add(category)
        result["findings"].append({
            "category": category,
            "coverage": "full_three_layer" if evidence["requests"] else "kernel_cache_only",
            "hypothesis": "kernel_stall_with_kv_pressure_or_reload" if high_kv else "kernel_stall_with_kv_observation",
            "window_start_utc": stamp(start + index * width), "window_end_utc": stamp(min(end, start + (index + 1) * width)),
            "evidence": evidence, "next_action": next_action,
        })
    result["categories"] = sorted(categories)
    if result["findings"]:
        result["status"] = "co_observed"
    elif not result["missing"]:
        result["status"] = "no_joint_threshold_observed"
    return result
