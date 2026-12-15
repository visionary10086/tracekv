"""Run-scoped temporal evidence joining kernel, cache and request observations."""
import json
import math
from collections import defaultdict
from pathlib import Path

from app.integrations import read_batches
from app.timeline import calibrate, epoch as timeline_epoch, records, stamp
from policy.monitoring import epoch, number


def correlate(out, manifest, monitoring, *, requests=None, samples=None, transfers=None, preloaded_invalid=0):
    out = Path(out)
    start = epoch(manifest.get("measurement_started_at_utc"))
    end = epoch(manifest.get("measurement_finished_at_utc"))
    raw_interval = (manifest.get("config") or {}).get("sample_interval_ms", 1000)
    try:
        width = max(0.1, float(raw_interval) / 1000)
    except (TypeError, ValueError):
        width = 1.0
    result = {"version": 1, "status": "insufficient_data", "run_id": out.name,
              "causality_established": False, "window_ms": width * 1000,
              "findings": [], "missing": [], "source_counts": {}}
    sched = (manifest.get("sources") or {}).get("sched") or {}
    if isinstance(sched, dict) and (sched.get("quality") or {}).get("status") == "degraded":
        result["missing"].append("reliable_target_ebpf")
        result["quality_issues"] = (sched.get("quality") or {}).get("issues") or []
        return result
    if start is None or end is None or end <= start:
        result["missing"].append("measurement_window")
        return result

    bins = defaultdict(lambda: {"kernel": [], "cache": [], "requests": []})
    target_windows = set()
    thresholds = monitoring["profile"]["thresholds"]
    seen = set()
    invalid = int(preloaded_invalid or 0)
    max_bins = math.ceil((end - start) / width)
    kernel_limits = {
        "wakeup_to_run_latency": 5, "runnable_wait": 8,
        "direct_reclaim": 10, "compaction": 15, "blocked": 25,
    }

    def _in_window(seconds, ended=None):
        if ended is not None:
            if ended <= start:
                return False
        elif seconds < start:
            return False
        return seconds < end

    def _record_ebpf(seconds, metric, data):
        if not _in_window(seconds):
            return
        index = max(0, math.floor((seconds - start) / width))
        result["source_counts"]["ebpf"] = result["source_counts"].get("ebpf", 0) + 1
        if data.get("scope") != "target_threads":
            return
        seen.add("target_ebpf")
        target_windows.add(index)
        duration = number(data.get("value"))
        limit_ms = kernel_limits.get(metric)
        if metric == "blocked" and (data.get("ret") == -110 or (duration is not None and duration >= 500_000_000)):
            return
        if limit_ms and duration is not None and duration >= limit_ms * 1_000_000:
            bins[index]["kernel"].append({
                "metric": metric, "value_ms": duration / 1_000_000, "threshold_ms": limit_ms,
                "tid": data.get("tid"), "collector_id": data.get("collector_id"),
                "batch_id": data.get("batch_id"), "dropped_events": data.get("dropped_events"),
                "timestamp": stamp(seconds), "scope": data["scope"],
            })

    req_iter = records(out / "requests.jsonl") if requests is None else requests
    for row in req_iter:
        try:
            if not isinstance(row, dict) or row.get("_invalid_line"):
                invalid += 1
                continue
            if row.get("synthetic"):
                continue
            if row.get("run_id", out.name) != out.name:
                raise ValueError("Request run_id mismatch")
            a, b = timeline_epoch(row["started_at_utc"]), timeline_epoch(row["finished_at_utc"])
            if b < a:
                raise ValueError("Negative request interval")
            if not _in_window(a, b):
                continue
            result["source_counts"]["request"] = result["source_counts"].get("request", 0) + 1
            if not row.get("success"):
                continue
            ttft = number(row.get("ttft_ms"))
            if ttft is None or ttft < 0:
                continue
            first_token = min(end, a + ttft / 1000)
            if first_token < start:
                continue
            seen.add("ttft")
            index = max(0, math.floor((a - start) / width))
            last = math.floor((first_token - start) / width)
            for i in range(index, min(last + 1, max_bins)):
                bins[i]["requests"].append({"request_id": row.get("request_id"), "ttft_ms": ttft})
        except (KeyError, TypeError, ValueError, AttributeError):
            invalid += 1

    snap_iter = records(out / "snapshots.jsonl") if samples is None else samples
    for row in snap_iter:
        try:
            if not isinstance(row, dict) or row.get("_invalid_line"):
                invalid += 1
                continue
            if row.get("synthetic"):
                continue
            if row.get("run_id", out.name) != out.name:
                invalid += 1
                continue
            ts = timeline_epoch(row["timestamp"])
            if not _in_window(ts):
                continue
            result["source_counts"]["snapshot"] = result["source_counts"].get("snapshot", 0) + 1
            if (row.get("sources") or {}).get("kv") == "vllm":
                usage = number((row.get("kv") or {}).get("usage_ratio"))
                if usage is not None and 0 <= usage <= 1:
                    seen.add("kv")
                    index = max(0, math.floor((ts - start) / width))
                    bins[index]["cache"].append({"metric": "kv_usage_ratio", "value": usage,
                                                 "source": "snapshots.jsonl", "timestamp": stamp(ts)})
        except (KeyError, TypeError, ValueError, AttributeError):
            invalid += 1

    external_ebpf = False
    for source in ("ebpf", "cache"):
        for receipt in read_batches(out, source):
            packet = receipt["payload"]
            if packet.get("synthetic") or packet.get("run_id") != out.name or packet.get("status") != "ok":
                continue
            if source == "ebpf" and packet.get("collector_id") in (
                "managed-scheduler-v1", "managed-full-telemetry-v1", "managed-custom-v1"
            ):
                external_ebpf = True
            clock = packet.get("clock")
            collector_id = packet.get("collector_id")
            scope = packet.get("scope")
            dropped = packet.get("dropped_events")
            batch_id = packet.get("batch_id")
            for row in packet.get("events") or ():
                try:
                    ts = calibrate(row["timestamp_ns"], clock)
                    metric = row["metric"]
                    if source == "ebpf":
                        _record_ebpf(ts, metric, {
                            "scope": scope, "value": row.get("value"), "ret": row.get("ret"),
                            "tid": row.get("tid"), "collector_id": collector_id,
                            "batch_id": batch_id, "dropped_events": dropped,
                        })
                    else:
                        if not _in_window(ts):
                            continue
                        result["source_counts"]["cache"] = result["source_counts"].get("cache", 0) + 1
                        if metric == "transfer" and row.get("status") == "completed" and row.get("direction") == "cpu_to_gpu":
                            seen.add("kv")
                            ms = number(row.get("elapsed_ms"))
                            if row.get("elapsed_ns") is not None:
                                ms = row["elapsed_ns"] / 1_000_000
                            index = max(0, math.floor((ts - start) / width))
                            bins[index]["cache"].append({"metric": "reload_ms", "value": ms,
                                                         "source": batch_id or "kv_transfers.jsonl",
                                                         "timestamp": stamp(ts)})
                except (KeyError, TypeError, ValueError, AttributeError):
                    invalid += 1

    anchor = manifest.get("clock_anchor")
    if isinstance(anchor, dict):
        tr_iter = records(out / "kv_transfers.jsonl") if transfers is None else transfers
        for row in tr_iter:
            try:
                if not isinstance(row, dict) or row.get("_invalid_line"):
                    invalid += 1
                    continue
                if row.get("synthetic"):
                    continue
                if row.get("run_id", out.name) != out.name:
                    raise ValueError("Cache run_id mismatch")
                ns = row.get("observed_ns") or row.get("submitted_ns")
                ts = calibrate(ns, anchor)
                if not _in_window(ts):
                    continue
                result["source_counts"]["cache_hook"] = result["source_counts"].get("cache_hook", 0) + 1
                if row.get("status") == "completed" and row.get("direction") == "cpu_to_gpu":
                    seen.add("kv")
                    ms = number(row.get("elapsed_ms"))
                    index = max(0, math.floor((ts - start) / width))
                    bins[index]["cache"].append({"metric": "reload_ms", "value": ms,
                                                 "source": "kv_transfers.jsonl",
                                                 "timestamp": stamp(ts)})
            except (KeyError, TypeError, ValueError, AttributeError):
                invalid += 1

    summary_path = out / "sched_summary.json"
    if not external_ebpf and summary_path.exists() and (not isinstance(sched, dict) or sched.get("status") != "failed"):
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            summary = None
        if isinstance(summary, dict):
            sched_anchor = {"wall_ns": summary.get("start_wall_ns"), "monotonic_ns": summary.get("start_monotonic_ns")}
            for row in records(out / "sched_events.jsonl"):
                try:
                    if not isinstance(row, dict) or row.get("_invalid_line"):
                        invalid += 1
                        continue
                    if row.get("is_target") and not row.get("synthetic") and row.get("run_id", out.name) == out.name:
                        ts = calibrate(row["timestamp_ns"], sched_anchor)
                        _record_ebpf(ts, row["metric"], {
                            "scope": "target_threads", "value": row.get("value"), "ret": row.get("ret"),
                            "tid": row.get("tid"), "collector_id": "managed-scheduler-v1",
                            "batch_id": None, "dropped_events": None,
                        })
                except (KeyError, TypeError, ValueError, AttributeError):
                    invalid += 1

    result["invalid_records"] = invalid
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
