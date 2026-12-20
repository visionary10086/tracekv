"""Cross-layer time-series alignment and correlation engine for TraceKV.

Aligns high-frequency eBPF scheduler latency events, GPU telemetry samples,
Linux system memory metrics, vLLM Prometheus metrics, and inference requests into
synchronized time windows conforming strictly to TraceKV v0.2 integration contract.

Supports:
- Clock anchoring: `wall_ns = start_wall_ns + event_monotonic_ns - start_monotonic_ns`
- Left-closed, right-open time windows `[window_start_utc, window_end_utc)`
- Generating `aligned_snapshots.jsonl` passing `contracts/schema.py:validate_snapshot`
- Pearson correlation analysis between CPU scheduling contention and TTFT

Zero third-party dependencies beyond standard Python 3.12.

Author: 邓智文 (DAGER)
Project: TraceKV
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

from collector.gpu import parse_legacy_gpu_sample
from contracts.schema import validate_snapshot


def _iso_to_epoch_sec(iso_str: str) -> float:
    """Parse ISO 8601 string to UTC epoch seconds float."""
    clean = iso_str.replace("Z", "+00:00")
    dt = datetime.fromisoformat(clean)
    return dt.timestamp()


def _epoch_to_iso_utc(sec: float) -> str:
    """Convert UTC epoch seconds float to ISO 8601 UTC string ending in 'Z'."""
    dt = datetime.fromtimestamp(sec, tz=timezone.utc)
    return dt.isoformat().replace("+00:00", "Z")


def _percentile(values: list[float], p: float) -> float | None:
    """Calculate p-th percentile from an already sorted list of floats."""
    if not values:
        return None
    k = math.ceil((p / 100.0) * len(values)) - 1
    k = max(0, min(k, len(values) - 1))
    return round(values[k], 2)


def _load_clock_anchor(sched_summary_path: Path | str | None) -> tuple[dict[str, Any], int | None, int | None]:
    summary: dict[str, Any] = {}
    wall_anchor_ns: int | None = None
    mono_anchor_ns: int | None = None
    if sched_summary_path and Path(sched_summary_path).exists():
        try:
            with open(sched_summary_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                summary = loaded
                wall_anchor_ns = summary.get("start_wall_ns")
                mono_anchor_ns = summary.get("start_monotonic_ns")
                anchor = summary.get("kernel_clock_anchor")
                if wall_anchor_ns is None and isinstance(anchor, dict):
                    wall_anchor_ns = anchor.get("wall_ns")
                    mono_anchor_ns = anchor.get("monotonic_ns")
        except (OSError, ValueError):
            pass
    if not (_finite(wall_anchor_ns) and _finite(mono_anchor_ns)):
        wall_anchor_ns = None
        mono_anchor_ns = None
    return summary, wall_anchor_ns, mono_anchor_ns


def _compute_window_count(min_t: float, max_t: float, bucket_sec: float, label: str = "windows") -> int:
    count = max(1, math.floor((max_t - min_t) / bucket_sec) + 1)
    while min_t + count * bucket_sec <= max_t:
        count += 1
    if count > 100_000:
        raise ValueError(
            f"Time span ({max_t - min_t:.1f}s) creates {count} {label}, "
            "exceeding safety limit (100,000). Check source timestamps."
        )
    return count


def _bucket_index(t: float, min_t: float, bucket_sec: float, count: int) -> int:
    idx = math.floor((t - min_t) / bucket_sec)
    if idx < 0:
        idx = 0
    elif idx >= count:
        idx = count - 1
    while idx > 0 and t < min_t + idx * bucket_sec:
        idx -= 1
    while idx + 1 < count and t >= min_t + (idx + 1) * bucket_sec:
        idx += 1
    return idx


def correlate_experiment_data(
    sched_events_path: Path | str | None = None,
    sched_summary_path: Path | str | None = None,
    gpu_samples_path: Path | str | None = None,
    system_samples_path: Path | str | None = None,
    kv_samples_path: Path | str | None = None,
    requests_path: Path | str | None = None,
    bucket_sec: float = 1.0,
    strict_anchor: bool = False,
) -> list[dict[str, Any]]:
    """Align scheduler, GPU, system, KV, and request logs into uniform time buckets.

    Parameters
    ----------
    sched_events_path:
        Path to JSONL file containing `wakeup_to_run_latency` events.
    sched_summary_path:
        Path to summary JSON with `start_wall_ns` and `start_monotonic_ns` anchors.
    gpu_samples_path:
        Path to JSONL file with `gpu_samples.jsonl`.
    system_samples_path:
        Path to JSONL file with `system_samples.jsonl`.
    kv_samples_path:
        Path to JSONL file with `kv_samples.jsonl`.
    requests_path:
        Path to JSONL file with client request records (`requests.jsonl`).
    bucket_sec:
        Aggregation time bucket width in seconds (default 1.0s).
    strict_anchor:
        If True, raise ValueError when eBPF events cannot be calibrated to UTC.

    Returns
    -------
    list[dict]
        Chronologically sorted list of bucket dictionaries with aligned metrics.
    """
    _check_bucket(bucket_sec)
    # 1. Load time anchor for eBPF clock calibration
    _, wall_anchor_ns, mono_anchor_ns = _load_clock_anchor(sched_summary_path)
    has_calibrated_anchor = wall_anchor_ns is not None and mono_anchor_ns is not None

    min_t: float | None = None
    max_t: float | None = None

    def _track(ts: float) -> None:
        nonlocal min_t, max_t
        if min_t is None or ts < min_t:
            min_t = ts
        if max_t is None or ts > max_t:
            max_t = ts

    # 2. Ingest eBPF scheduler events
    sched_items: list[tuple[float, float]] = []  # (epoch_sec, latency_us)
    if sched_events_path and Path(sched_events_path).exists():
        if strict_anchor and not has_calibrated_anchor:
            raise ValueError(
                "Missing clock calibration anchors (start_wall_ns / start_monotonic_ns) "
                "in sched_summary.json; refusing uncalibrated cross-layer alignment."
            )

        if has_calibrated_anchor:
            assert wall_anchor_ns is not None and mono_anchor_ns is not None
            with open(sched_events_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                        if not isinstance(record, dict):
                            continue
                        raw_mono_ns = record.get("timestamp_ns")
                        lat_ns = record.get("value")
                        if _finite(raw_mono_ns) and raw_mono_ns >= 0 and _finite(lat_ns) and lat_ns >= 0:
                            wall_ns = wall_anchor_ns + (raw_mono_ns - mono_anchor_ns)
                            epoch_sec = wall_ns / 1e9
                            sched_items.append((epoch_sec, lat_ns / 1000.0))
                            _track(epoch_sec)
                    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                        continue

    # 3. Ingest GPU samples (supporting v0.2 and legacy formats)
    gpu_items: list[tuple[float, float | None, float | None]] = []  # (epoch_sec, mem_mb, util_pct)
    if gpu_samples_path and Path(gpu_samples_path).exists():
        with open(gpu_samples_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    norm = parse_legacy_gpu_sample(line)
                    t_str = norm.get("timestamp")
                    if t_str:
                        sec = _iso_to_epoch_sec(t_str)
                        gpu_items.append((sec, norm.get("memory_used_mb"), norm.get("utilization_pct")))
                        _track(sec)
                except Exception:
                    continue

    # 4. Ingest system samples (contribute to time bounds)
    if system_samples_path and Path(system_samples_path).exists():
        with open(system_samples_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if not isinstance(rec, dict):
                        continue
                    t_str = rec.get("timestamp")
                    if t_str and rec.get("mem_available_mb") is not None:
                        float(rec["mem_available_mb"])
                        _track(_iso_to_epoch_sec(t_str))
                except Exception:
                    continue

    # 5. Ingest vLLM KV samples (contribute to time bounds)
    if kv_samples_path and Path(kv_samples_path).exists():
        with open(kv_samples_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if not isinstance(rec, dict):
                        continue
                    t_str = rec.get("timestamp")
                    if t_str:
                        _track(_iso_to_epoch_sec(t_str))
                except Exception:
                    continue

    # 6. Ingest request events
    req_items: list[tuple[float, float, int]] = []  # (epoch_sec, ttft_ms, tokens)
    if requests_path and Path(requests_path).exists():
        with open(requests_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if not isinstance(rec, dict):
                        continue
                    t_str = rec.get("started_at_utc")
                    ttft = rec.get("ttft_ms")
                    tokens = rec.get("completion_tokens") or 0
                    if t_str and ttft is not None:
                        sec = _iso_to_epoch_sec(t_str)
                        req_items.append((sec, float(ttft), int(tokens)))
                        _track(sec)
                except Exception:
                    continue

    if min_t is None or max_t is None:
        return []

    num_buckets = _compute_window_count(min_t, max_t, bucket_sec, label="buckets")

    sched_buckets: list[list[float]] = [[] for _ in range(num_buckets)]
    for t, lat in sched_items:
        sched_buckets[_bucket_index(t, min_t, bucket_sec, num_buckets)].append(lat)

    gpu_mem_buckets: list[list[float]] = [[] for _ in range(num_buckets)]
    gpu_util_buckets: list[list[float]] = [[] for _ in range(num_buckets)]
    for t, mem, util in gpu_items:
        b = _bucket_index(t, min_t, bucket_sec, num_buckets)
        if mem is not None:
            gpu_mem_buckets[b].append(mem)
        if util is not None:
            gpu_util_buckets[b].append(util)

    req_ttft_buckets: list[list[float]] = [[] for _ in range(num_buckets)]
    req_tok_buckets: list[int] = [0] * num_buckets
    for t, ttft, tok in req_items:
        b = _bucket_index(t, min_t, bucket_sec, num_buckets)
        req_ttft_buckets[b].append(ttft)
        req_tok_buckets[b] += tok

    buckets: list[dict[str, Any]] = []
    for b_idx in range(num_buckets):
        b_start = min_t + b_idx * bucket_sec
        b_sched = sched_buckets[b_idx]
        if b_sched:
            b_sched.sort()
        b_gpu_mem = gpu_mem_buckets[b_idx]
        b_gpu_util = gpu_util_buckets[b_idx]
        b_req_ttft = req_ttft_buckets[b_idx]
        if b_req_ttft:
            b_req_ttft.sort()
        b_req_tokens = req_tok_buckets[b_idx]

        iso_time = _epoch_to_iso_utc(b_start)

        buckets.append({
            "bucket_index": b_idx,
            "timestamp_utc": iso_time,
            "window_duration_sec": bucket_sec,
            "sched": {
                "event_count": len(b_sched),
                "p50_us": _percentile(b_sched, 50),
                "p95_us": _percentile(b_sched, 95),
                "p99_us": _percentile(b_sched, 99),
                "mean_us": round(sum(b_sched) / len(b_sched), 2) if b_sched else None,
            },
            "gpu": {
                "sample_count": len(b_gpu_mem),
                "memory_used_mb": round(sum(b_gpu_mem) / len(b_gpu_mem), 2) if b_gpu_mem else None,
                "utilization_pct": round(sum(b_gpu_util) / len(b_gpu_util), 1) if b_gpu_util else None,
            },
            "requests": {
                "request_count": len(b_req_ttft),
                "ttft_p50_ms": _percentile(b_req_ttft, 50),
                "ttft_p95_ms": _percentile(b_req_ttft, 95),
                "completion_tokens": b_req_tokens,
            },
        })

    return buckets


def generate_aligned_snapshots(
    run_id: str,
    sched_events_path: Path | str | None = None,
    sched_summary_path: Path | str | None = None,
    gpu_samples_path: Path | str | None = None,
    system_samples_path: Path | str | None = None,
    kv_samples_path: Path | str | None = None,
    bucket_sec: float = 1.0,
    strict_anchor: bool = False,
) -> list[dict[str, Any]]:
    """Generate windowed aligned snapshots strictly conforming to TraceKV v0.2 contract.

    Each window produces one snapshot validated against `contracts/schema.py:validate_snapshot`.
    Preserves all extension fields:
        `window_start_utc`, `window_end_utc`, `sched.scope: "system"`, `sched.p50_us`, etc.
    """
    _check_bucket(bucket_sec)
    # 1. Ingest calibrated anchors
    summary, wall_anchor_ns, mono_anchor_ns = _load_clock_anchor(sched_summary_path)
    has_anchor = wall_anchor_ns is not None and mono_anchor_ns is not None

    from collector.ebpf.probe_registry import PROFILES
    enabled = summary.get("probes", PROFILES.get(summary.get("probe_set")))

    min_t: float | None = None
    max_t: float | None = None

    def _track(ts: float) -> None:
        nonlocal min_t, max_t
        if min_t is None or ts < min_t:
            min_t = ts
        if max_t is None or ts > max_t:
            max_t = ts

    # 2. Ingest scheduler and multi-subsystem kernel stall events
    sched_events: list[tuple[float, float, bool]] = []   # (epoch_sec, latency_us, is_target)
    runwait_events: list[tuple[float, float, bool]] = [] # (epoch_sec, wait_us, is_target)
    oncpu_events: list[tuple[float, float, bool]] = []   # (epoch_sec, dur_us, is_target)
    reclaim_events: list[tuple[float, float, bool]] = [] # (epoch_sec, stall_ms, is_target)
    compact_events: list[tuple[float, float, bool]] = [] # (epoch_sec, stall_ms, is_target)
    minor_fault_events: list[tuple[float, bool]] = []
    major_fault_events: list[tuple[float, bool]] = []
    user_fault_events: list[tuple[float, bool]] = []
    kernel_fault_events: list[tuple[float, bool]] = []
    futex_events: list[tuple[float, float, bool, int | None]] = []   # (epoch_sec, stall_ms, is_target, ret)
    sched_source = "unavailable"
    has_target_events = summary.get("scope") in ("target_process", "target_threads", "comm_match")
    begin = summary.get("measurement_start_ns")
    finish = summary.get("measurement_end_ns")
    if sched_events_path and Path(sched_events_path).exists():
        if strict_anchor and not has_anchor:
            raise ValueError("Cannot align eBPF events to UTC: missing start_wall_ns / start_monotonic_ns.")
        if has_anchor:
            assert wall_anchor_ns is not None and mono_anchor_ns is not None
            with open(sched_events_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                        if not isinstance(record, dict):
                            continue
                        mono_ns = record.get("timestamp_ns")
                        if not _finite(mono_ns) or mono_ns < 0:
                            continue
                        if (begin is not None and mono_ns < begin) or (finish is not None and mono_ns >= finish):
                            continue
                        val_ns = record.get("value")
                        metric = record.get("metric", "wakeup_to_run_latency")
                        is_tgt = bool(record.get("is_target", False))
                        if "is_target" in record and summary.get("scope") != "system":
                            has_target_events = True
                        if val_ns is None or (_finite(val_ns) and val_ns >= 0):
                            wall_ns = wall_anchor_ns + (mono_ns - mono_anchor_ns)
                            epoch_sec = wall_ns / 1e9
                            _track(epoch_sec)
                            lat_or_dur = (val_ns or 0) / 1000.0
                            if metric == "runnable_wait":
                                runwait_events.append((epoch_sec, lat_or_dur, is_tgt))
                            elif metric == "on_cpu":
                                oncpu_events.append((epoch_sec, lat_or_dur, is_tgt))
                            elif metric == "direct_reclaim":
                                reclaim_events.append((epoch_sec, (val_ns or 0) / 1e6, is_tgt))
                            elif metric == "compaction":
                                compact_events.append((epoch_sec, (val_ns or 0) / 1e6, is_tgt))
                            elif metric == "minor_fault":
                                minor_fault_events.append((epoch_sec, is_tgt))
                            elif metric == "major_fault":
                                major_fault_events.append((epoch_sec, is_tgt))
                            elif metric == "user_page_fault":
                                user_fault_events.append((epoch_sec, is_tgt))
                            elif metric == "kernel_page_fault":
                                kernel_fault_events.append((epoch_sec, is_tgt))
                            elif metric in ("blocked", "futex_wait"):
                                futex_events.append((epoch_sec, (val_ns or 0) / 1e6, is_tgt, record.get("ret")))
                            else:
                                sched_events.append((epoch_sec, lat_or_dur, is_tgt))
                    except Exception:
                        continue
            sched_source = "ebpf_sched"

    # 3. Ingest GPU samples
    gpu_samples: list[tuple[float, dict[str, Any]]] = []
    if gpu_samples_path and Path(gpu_samples_path).exists():
        with open(gpu_samples_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    norm = parse_legacy_gpu_sample(line)
                    t_str = norm.get("timestamp")
                    if t_str:
                        sec = _iso_to_epoch_sec(t_str)
                        gpu_samples.append((sec, norm))
                        _track(sec)
                except Exception:
                    continue

    # 4. Ingest system samples
    sys_samples: list[tuple[float, dict[str, Any]]] = []
    if system_samples_path and Path(system_samples_path).exists():
        with open(system_samples_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if not isinstance(rec, dict):
                        continue
                    t_str = rec.get("timestamp")
                    if t_str and rec.get("mem_available_mb") is not None:
                        sec = _iso_to_epoch_sec(t_str)
                        sys_samples.append((sec, rec))
                        _track(sec)
                except Exception:
                    continue

    # Ratios refer to each sample's actual counter-difference interval.
    kv_samples: list[tuple[float, dict[str, Any]]] = []
    if kv_samples_path and Path(kv_samples_path).exists():
        with open(kv_samples_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if not isinstance(rec, dict):
                        continue
                    sec = _iso_to_epoch_sec(rec["timestamp"])
                    kv_samples.append((sec, rec))
                    _track(sec)
                except (ValueError, KeyError, TypeError):
                    continue
    for samples in (gpu_samples, sys_samples, kv_samples):
        samples.sort(key=lambda item: item[0])

    if min_t is None or max_t is None:
        return []

    num_windows = _compute_window_count(min_t, max_t, bucket_sec, label="windows")
    window_ms = int(round(bucket_sec * 1000))

    # Pre-bucket all sources in O(N) instead of scanning per window in O(W * N).
    sys_buckets: list[list[dict[str, Any]]] = [[] for _ in range(num_windows)]
    for t, rec in sys_samples:
        sys_buckets[_bucket_index(t, min_t, bucket_sec, num_windows)].append(rec)

    gpu_buckets: list[list[dict[str, Any]]] = [[] for _ in range(num_windows)]
    for t, norm in gpu_samples:
        gpu_buckets[_bucket_index(t, min_t, bucket_sec, num_windows)].append(norm)

    kv_buckets: list[list[dict[str, Any]]] = [[] for _ in range(num_windows)]
    for t, rec in kv_samples:
        kv_buckets[_bucket_index(t, min_t, bucket_sec, num_windows)].append(rec)

    sched_buckets: list[list[float]] = [[] for _ in range(num_windows)]
    sched_tgt_buckets: list[list[float]] = [[] for _ in range(num_windows)]
    for t, lat, is_tgt in sched_events:
        b = _bucket_index(t, min_t, bucket_sec, num_windows)
        sched_buckets[b].append(lat)
        if is_tgt:
            sched_tgt_buckets[b].append(lat)

    rw_buckets: list[list[float]] = [[] for _ in range(num_windows)]
    rw_tgt_buckets: list[list[float]] = [[] for _ in range(num_windows)]
    for t, lat, is_tgt in runwait_events:
        b = _bucket_index(t, min_t, bucket_sec, num_windows)
        rw_buckets[b].append(lat)
        if is_tgt:
            rw_tgt_buckets[b].append(lat)

    oncpu_buckets: list[list[float]] = [[] for _ in range(num_windows)]
    oncpu_tgt_buckets: list[list[float]] = [[] for _ in range(num_windows)]
    for t, lat, is_tgt in oncpu_events:
        b = _bucket_index(t, min_t, bucket_sec, num_windows)
        oncpu_buckets[b].append(lat)
        if is_tgt:
            oncpu_tgt_buckets[b].append(lat)

    reclaim_buckets: list[list[float]] = [[] for _ in range(num_windows)]
    for t, ms, is_tgt in reclaim_events:
        if not has_target_events or is_tgt:
            reclaim_buckets[_bucket_index(t, min_t, bucket_sec, num_windows)].append(ms)

    compact_buckets: list[list[float]] = [[] for _ in range(num_windows)]
    for t, ms, is_tgt in compact_events:
        if not has_target_events or is_tgt:
            compact_buckets[_bucket_index(t, min_t, bucket_sec, num_windows)].append(ms)

    minor_fault_counts = [0] * num_windows
    for t, is_tgt in minor_fault_events:
        if not has_target_events or is_tgt:
            minor_fault_counts[_bucket_index(t, min_t, bucket_sec, num_windows)] += 1

    major_fault_counts = [0] * num_windows
    for t, is_tgt in major_fault_events:
        if not has_target_events or is_tgt:
            major_fault_counts[_bucket_index(t, min_t, bucket_sec, num_windows)] += 1

    user_fault_counts = [0] * num_windows
    for t, is_tgt in user_fault_events:
        if not has_target_events or is_tgt:
            user_fault_counts[_bucket_index(t, min_t, bucket_sec, num_windows)] += 1

    kernel_fault_counts = [0] * num_windows
    for t, is_tgt in kernel_fault_events:
        if not has_target_events or is_tgt:
            kernel_fault_counts[_bucket_index(t, min_t, bucket_sec, num_windows)] += 1

    futex_buckets: list[list[float]] = [[] for _ in range(num_windows)]
    futex_idle_buckets: list[list[float]] = [[] for _ in range(num_windows)]
    for t, ms, is_tgt, ret in futex_events:
        if not has_target_events or is_tgt:
            b = _bucket_index(t, min_t, bucket_sec, num_windows)
            if ret == -110 or ms >= 500.0:
                futex_idle_buckets[b].append(ms)
            else:
                futex_buckets[b].append(ms)

    snapshots: list[dict[str, Any]] = []

    for idx in range(num_windows):
        w_start = min_t + idx * bucket_sec
        w_end = min_t + (idx + 1) * bucket_sec
        w_start_utc = _epoch_to_iso_utc(w_start)
        w_end_utc = _epoch_to_iso_utc(w_end)

        # 1. System section
        w_sys = sys_buckets[idx]
        if w_sys:
            mems = [v for rec in w_sys for v in (rec.get("mem_available_mb"),) if _finite(v) and v >= 0]
            mem_avail = round(sum(mems) / len(mems), 3) if mems else None
            disk_r = [v for rec in w_sys for v in (rec.get("disk_read_bytes_per_s"),) if _finite(v) and v >= 0]
            disk_r_bytes = round(sum(disk_r) / len(disk_r), 1) if disk_r else None
            sys_src = "proc"
        else:
            mem_avail = None
            disk_r_bytes = None
            sys_src = "unavailable"

        system_section: dict[str, Any] = {
            "mem_available_mb": mem_avail,
            "disk_read_p95_ms": None,
            "disk_read_bytes_per_s": disk_r_bytes,
        }
        if w_sys:
            latest_sys = w_sys[-1]
            for ext_k in ("cpu", "memory", "psi", "io", "target_process"):
                if ext_k in latest_sys and latest_sys[ext_k] is not None:
                    system_section[ext_k] = latest_sys[ext_k]

        # 2. GPU section
        w_gpu = gpu_buckets[idx]
        if w_gpu:
            m_used = [v for norm in w_gpu for v in (norm.get("memory_used_mb"),) if _finite(v) and v >= 0]
            gpu_mem = round(sum(m_used) / len(m_used), 2) if m_used else None
            gpu_src = w_gpu[-1].get("source", "nvidia-smi")
        else:
            gpu_mem = None
            gpu_src = "unavailable"

        gpu_section: dict[str, Any] = {"memory_used_mb": gpu_mem}
        if w_gpu:
            latest_gpu = w_gpu[-1]
            for ext_g in (
                "memory_total_mb",
                "memory_free_mb",
                "memory_used_pct",
                "utilization_pct",
                "utilization_memory_pct",
                "temperature_c",
                "power_w",
                "pstate",
                "sm_clock_mhz",
                "mem_clock_mhz",
                "pcie_tx_kb_per_s",
                "pcie_rx_kb_per_s",
            ):
                if ext_g in latest_gpu and latest_gpu[ext_g] is not None:
                    gpu_section[ext_g] = latest_gpu[ext_g]

        # Last gauge, while retaining every counter-ratio interval unchanged.
        w_kvs = kv_buckets[idx]
        latest_kv = w_kvs[-1] if w_kvs else {}
        kv_src = "vllm" if w_kvs else "unavailable"
        raw_usage = latest_kv.get("usage_ratio")
        usage_ratio = raw_usage if (_finite(raw_usage) and 0 <= raw_usage <= 1) else None
        raw_running = latest_kv.get("running_requests")
        running_reqs = raw_running if (isinstance(raw_running, int) and not isinstance(raw_running, bool) and raw_running >= 0) else None
        kv_section = {
            "usage_ratio": usage_ratio,
            "prefix_hit_ratio": None,
            "running_requests": running_reqs,
        }
        kv_intervals = [
            {"ended_at_utc": rec["timestamp"], "window_ms": rec.get("window_ms"),
             "prefix_hit_ratio": rec.get("prefix_hit_ratio"),
             "counter_deltas": rec.get("counter_deltas")}
            for rec in w_kvs
        ]

        # 4. Sched & stall sections (windowed)
        w_sched = sched_buckets[idx]
        if w_sched:
            w_sched.sort()
        w_target = sched_tgt_buckets[idx]
        if w_target:
            w_target.sort()

        # Runnable wait (preemption stall)
        w_rw = rw_buckets[idx]
        if w_rw:
            w_rw.sort()
        w_rw_tgt = rw_tgt_buckets[idx]
        if w_rw_tgt:
            w_rw_tgt.sort()

        # On-CPU execution slice
        w_oncpu = oncpu_buckets[idx]
        if w_oncpu:
            w_oncpu.sort()
        w_oncpu_tgt = oncpu_tgt_buckets[idx]
        if w_oncpu_tgt:
            w_oncpu_tgt.sort()

        # Direct memory reclaim stall (ms)
        w_reclaim = reclaim_buckets[idx]
        reclaim_stall_ms = round(sum(w_reclaim), 2) if w_reclaim else None
        if reclaim_stall_ms is not None:
            system_section["direct_reclaim_stall_ms"] = reclaim_stall_ms

        # Memory Compaction stall (ms)
        w_compact = compact_buckets[idx]
        compact_stall_ms = round(sum(w_compact), 2) if w_compact else None
        if compact_stall_ms is not None:
            system_section["compaction_stall_ms"] = compact_stall_ms

        # Page fault events in this window
        minor_fault_count = minor_fault_counts[idx]
        major_fault_count = major_fault_counts[idx]
        user_fault_count = user_fault_counts[idx]
        kernel_fault_count = kernel_fault_counts[idx]
        if minor_fault_count or major_fault_count or user_fault_count or kernel_fault_count:
            system_section["page_faults"] = {"minor": minor_fault_count, "major": major_fault_count,
                                             "user": user_fault_count, "kernel": kernel_fault_count}

        # Thread synchronization / Futex blocking stalls (ms).
        # Separate timed-out polls (ret == -110 / -ETIMEDOUT, e.g. queue.get(timeout=0.1)
        # or watchdog threads) and long idle waits (>= 500 ms) from actual lock contention.
        w_futex_idle = futex_idle_buckets[idx]
        w_futex = futex_buckets[idx]
        if w_futex:
            w_futex.sort()
        futex_stall_ms = round(sum(w_futex), 2) if w_futex else None

        rw_tgt_p99 = _percentile(w_rw_tgt if has_target_events else w_rw, 99)
        oncpu_tgt_p99 = _percentile(w_oncpu_tgt if has_target_events else w_oncpu, 99)

        # Multi-subsystem structured telemetry sections
        memory_stalls_section: dict[str, Any] = {
            "minor_page_faults": minor_fault_count,
            "major_page_faults": major_fault_count,
            "user_page_faults": user_fault_count,
            "kernel_page_faults": kernel_fault_count,
            "direct_reclaim_stall_ms": reclaim_stall_ms or 0.0,
            "compaction_stall_ms": compact_stall_ms or 0.0,
        }
        sync_section: dict[str, Any] = {
            "blocked_count": len(w_futex),
            "blocked_stall_ms": futex_stall_ms or 0.0,
            "blocked_p95_ms": _percentile(w_futex, 95) if w_futex else None,
            "blocked_p99_us": _percentile([m * 1000.0 for m in w_futex], 99) if w_futex else None,
            "idle_wait_count": len(w_futex_idle),
            "idle_wait_ms": round(sum(w_futex_idle), 2) if w_futex_idle else 0.0,
        }

        if has_target_events:
            sched_section: dict[str, Any] = {
                "scope": summary.get("scope", "target_threads"),
                "event_count": len(w_target),
                "p50_us": _percentile(w_target, 50),
                "p95_us": _percentile(w_target, 95),
                "p99_us": _percentile(w_target, 99),
                "runwait_p99_us": rw_tgt_p99,
                "on_cpu_p99_us": oncpu_tgt_p99,
                "system_baseline": {
                    "event_count": len(w_sched),
                    "p50_us": _percentile(w_sched, 50),
                    "p95_us": _percentile(w_sched, 95),
                    "p99_us": _percentile(w_sched, 99),
                    "runwait_p99_us": _percentile(w_rw, 99) if w_rw else None,
                    "on_cpu_p99_us": _percentile(w_oncpu, 99) if w_oncpu else None,
                },
            }
        else:
            sched_section: dict[str, Any] = {
                "scope": "system",
                "event_count": len(w_sched),
                "p50_us": _percentile(w_sched, 50),
                "p95_us": _percentile(w_sched, 95),
                "p99_us": _percentile(w_sched, 99),
                "runwait_p99_us": rw_tgt_p99,
                "on_cpu_p99_us": oncpu_tgt_p99,
            }

        # Sources dictionary
        sources = {
            "system": f"{sys_src}+{sched_source}" if sched_source != "unavailable" else sys_src,
            "gpu": gpu_src,
            "kv": kv_src,
        }

        snapshot: dict[str, Any] = {
            "schema_version": "0.1",
            "run_id": run_id,
            "timestamp": w_end_utc,
            "window_start_utc": w_start_utc,
            "window_end_utc": w_end_utc,
            "window_ms": window_ms,
            "aggregation": "mean system/GPU memory; last extended gauges; KV ratios kept as intervals",
            "system": system_section,
            "gpu": gpu_section,
            "kv": kv_section,
            "sources": sources,
            "sched": sched_section,
            "memory_stalls": memory_stalls_section,
            "synchronization": sync_section,
            "kv_intervals": kv_intervals,
        }

        if enabled is not None:
            if "scheduler" not in enabled:
                snapshot.pop("sched")
            else:
                sources["sched"] = sched_source
                if (summary.get("collector") or {}).get("access_mode") == "systemd":
                    sched_section.pop("system_baseline", None)
            if "page_fault" not in enabled:
                snapshot.pop("memory_stalls")
            else:
                # The built-in tracepoints have no major/minor classification.
                memory_stalls_section.update(minor_page_faults=None, major_page_faults=None)
                if "page_faults" in system_section:
                    system_section["page_faults"].update(minor=None, major=None)
            if "futex" not in enabled:
                snapshot.pop("synchronization")
        else:
            # Legacy files without a profile only establish probes with observed events.
            if not reclaim_events:
                memory_stalls_section["direct_reclaim_stall_ms"] = None
            if not compact_events:
                memory_stalls_section["compaction_stall_ms"] = None
            if not (minor_fault_events or major_fault_events):
                memory_stalls_section.update(minor_page_faults=None, major_page_faults=None)
            if not (user_fault_events or kernel_fault_events):
                memory_stalls_section.update(user_page_faults=None, kernel_page_faults=None)
            if not futex_events:
                snapshot["synchronization"] = dict.fromkeys(sync_section)
        # Strict validation
        validated = validate_snapshot(snapshot)
        snapshots.append(validated)

    return snapshots


def write_aligned_snapshots(snapshots: list[dict[str, Any]], output_path: str | Path) -> int:
    """Write list of snapshots to an aligned_snapshots.jsonl file."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for snap in snapshots:
            f.write(json.dumps(snap, ensure_ascii=False) + "\n")
    return len(snapshots)


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_bucket(bucket_sec):
    if not _finite(bucket_sec) or bucket_sec < 0.001:
        raise ValueError("bucket_sec must be finite and at least 0.001 seconds")


def compute_correlation(x: list[float], y: list[float]) -> float | None:
    """Pearson r for paired finite observations; undefined for constant data."""
    if len(x) != len(y):
        return None
    pairs = [(a, b) for a, b in zip(x, y) if _finite(a) and _finite(b)]
    if len(pairs) < 2:
        return None
    xs, ys = zip(*pairs)
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    cov = sum((a - mx) * (b - my) for a, b in pairs)
    vx = sum((a - mx) ** 2 for a in xs)
    vy = sum((b - my) ** 2 for b in ys)
    return round(cov / math.sqrt(vx * vy), 4) if vx > 0 and vy > 0 else None

def compute_lagged_correlation(x, y, max_lag=3):
    """Explore temporal association; lag and correlation do not prove causality.

    Missing windows retain their positions and are omitted only after pairing at
    each lag. At least three valid pairs are required for a lag.
    """
    if type(max_lag) is not int or max_lag < 0:
        raise ValueError("max_lag must be a nonnegative integer")
    result = {"lags": [], "correlations": [], "pair_counts": [], "peak_lag": None,
              "peak_correlation": None, "temporal_direction": "insufficient_data",
              "causality_established": False,
              "interpretation": "Exploratory association only; insufficient paired observations."}
    if len(x) != len(y) or len(x) < max_lag + 3:
        return result
    for lag in range(-max_lag, max_lag + 1):
        if lag > 0:
            xs, ys = x[:-lag], y[lag:]
        elif lag < 0:
            xs, ys = x[-lag:], y[:lag]
        else:
            xs, ys = x, y
        count = sum(_finite(a) and _finite(b) for a, b in zip(xs, ys))
        result["lags"].append(lag)
        result["pair_counts"].append(count)
        result["correlations"].append(compute_correlation(xs, ys) if count >= 3 else None)
    candidates = [(lag, r) for lag, r in zip(result["lags"], result["correlations"]) if r is not None]
    if not candidates:
        result["temporal_direction"] = "undefined"
        result["interpretation"] = "Insufficient variation or valid pairs; causality is not established."
        return result
    lag, r = max(candidates, key=lambda pair: (abs(pair[1]), -abs(pair[0])))
    direction = "no_correlation" if abs(r) < 0.3 else (
        "x_leads_y" if lag > 0 else "y_leads_x" if lag < 0 else "synchronous")
    result.update(peak_lag=lag, peak_correlation=r, temporal_direction=direction,
                  interpretation=f"Temporal association: {direction}, lag={lag}, r={r}. "
                  "Exploratory threshold, no causal conclusion or significance test.")
    return result

def analyze_kv_pcie_transfers(kv_transfers_path, gpu_samples_path,
                              sched_summary_path=None,
                              pcie_theoretical_bandwidth_mb_per_s=None, run_id=None,
                              *, transfers=None):
    """Summarize co-observed transfers and sparse, device-wide PCIe samples.

    An explicit measured/configured link capacity is required for a capacity
    ratio. NVML samples describe a short hardware interval, not all bytes moved
    between polls. They cannot identify an individual transfer's bottleneck.
    sched_summary_path is retained for call compatibility; no temporal matching
    is claimed here.
    """
    capacity = pcie_theoretical_bandwidth_mb_per_s
    if capacity is not None and (not _finite(capacity) or capacity <= 0):
        raise ValueError("PCIe reference capacity must be a positive finite MB/s value")
    if transfers is None:
        path = Path(kv_transfers_path)
        if not path.exists():
            return {"available": False, "bottleneck": "NO_TRANSFERS",
                    "assessment_kind": "observational", "reason": f"{path} not found"}
        filtered_transfers = []
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    if (isinstance(rec, dict) and rec.get("status") == "completed" and not rec.get("synthetic")
                            and (run_id is None or rec.get("run_id", run_id) == run_id)):
                        filtered_transfers.append(rec)
                except (ValueError, AttributeError):
                    continue
    else:
        filtered_transfers = [
            rec for rec in transfers
            if (isinstance(rec, dict) and rec.get("status") == "completed" and not rec.get("synthetic")
                and (run_id is None or rec.get("run_id", run_id) == run_id))
        ]
    tx_values, rx_values = [], []
    gpu_path = Path(gpu_samples_path)
    if gpu_path.exists():
        with open(gpu_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    sample = parse_legacy_gpu_sample(line)
                    if sample.get("synthetic") or (run_id and sample.get("run_id") not in (None, "", run_id)):
                        continue
                    for key, values in (("pcie_tx_kb_per_s", tx_values), ("pcie_rx_kb_per_s", rx_values)):
                        value = sample.get(key)
                        if _finite(value) and value >= 0:
                            values.append(value / 1000.0)
                except (ValueError, AttributeError):
                    continue
    peak_tx = max(tx_values, default=None)
    peak_rx = max(rx_values, default=None)
    peaks = [value for value in (peak_tx, peak_rx) if value is not None]
    peak = max(peaks, default=None)
    ratio = round(peak / capacity * 100, 2) if capacity is not None and peak is not None else None
    elapsed = sorted(t["elapsed_ms"] for t in filtered_transfers if _finite(t.get("elapsed_ms")) and t["elapsed_ms"] >= 0)
    p95 = _percentile(elapsed, 95)
    if not filtered_transfers:
        category, message = "NO_TRANSFERS", "No completed transfer records."
    elif not peaks:
        category, message = "NO_PCIE_TELEMETRY", "PCIe telemetry unavailable; no throughput or capacity ratio can be inferred."
    elif ratio is not None and ratio >= 75:
        category, message = "HIGH_PCIE_UTILIZATION", "Sampled device traffic is high relative to the supplied reference; transfer saturation is not proven."
    elif p95 is not None and p95 >= 10:
        category, message = "TRANSFER_DELAY_REQUIRES_INVESTIGATION", "Submission-to-observation P95 is elevated; inspect queueing, polling and device timing separately."
    else:
        category, message = "NO_RULE_TRIGGERED", "No configured observation threshold was crossed; this does not establish balanced operation."
    return {
        "available": True, "total_transfers": len(filtered_transfers),
        "gpu_to_cpu_transfers": sum(t.get("direction") == "gpu_to_cpu" for t in filtered_transfers),
        "cpu_to_gpu_transfers": sum(t.get("direction") == "cpu_to_gpu" for t in filtered_transfers),
        "total_gpu_blocks": sum(t["gpu_blocks"] for t in filtered_transfers if _finite(t.get("gpu_blocks"))),
        "elapsed_ms": {"p50": _percentile(elapsed, 50), "p95": p95,
                       "p99": _percentile(elapsed, 99),
                       "mean": round(sum(elapsed) / len(elapsed), 2) if elapsed else None},
        "pcie_physical": {
            "theoretical_max_mb_per_s": capacity,
            "peak_tx_mb_per_s": round(peak_tx, 2) if peak_tx is not None else None,
            "peak_rx_mb_per_s": round(peak_rx, 2) if peak_rx is not None else None,
            "avg_tx_mb_per_s": round(sum(tx_values) / len(tx_values), 2) if tx_values else None,
            "avg_rx_mb_per_s": round(sum(rx_values) / len(rx_values), 2) if rx_values else None,
            "tx_sample_count": len(tx_values), "rx_sample_count": len(rx_values),
            "bus_saturation_pct": ratio},
        "bottleneck": category, "diagnostic": message,
        "assessment_kind": "observational", "causality_established": False,
        "temporal_alignment": "not_established",
        "limitations": [
            "Whole-device NVML PCIe samples cover short intervals; sparse polling can miss bursts.",
            "Capacity ratio uses an explicitly supplied reference, not a detected link capacity.",
            "Transfer elapsed time includes queueing and completion observation, not pure DMA time.",
            "No per-transfer traffic attribution or precise byte accounting is established."]}

def diagnose_system_bottlenecks(snapshots, lagged_corr=None, kv_pcie=None):
    """Return threshold-based investigation hints, never root-cause proof."""
    def values(section, key):
        out = []
        for s in snapshots:
            if not isinstance(s, dict):
                continue
            sec = s.get(section)
            if isinstance(sec, dict):
                v = sec.get(key)
                if _finite(v):
                    out.append(v)
        return out
    def psi_values(key):
        out = []
        for s in snapshots:
            if not isinstance(s, dict):
                continue
            sys_sec = s.get("system")
            psi = sys_sec.get("psi") if isinstance(sys_sec, dict) else None
            if isinstance(psi, dict):
                v = psi.get(key)
                if _finite(v):
                    out.append(v)
        return out
    def high(value, threshold):
        return _finite(value) and value >= threshold
    sched = values("sched", "p99_us")
    runwait = values("sched", "runwait_p99_us")
    reclaim = values("system", "direct_reclaim_stall_ms")
    compact = values("system", "compaction_stall_ms")
    futex = values("synchronization", "blocked_stall_ms")
    futex_p95 = []
    for s in snapshots:
        if not isinstance(s, dict):
            continue
        sync = s.get("synchronization")
        if isinstance(sync, dict):
            val = sync.get("blocked_p95_ms") if "blocked_p95_ms" in sync else sync.get("blocked_stall_ms")
            if _finite(val):
                futex_p95.append(val)
    cpu, mem, io = (psi_values("psi_" + name + "_some_avg10") for name in ("cpu", "mem", "io"))
    gpu = values("gpu", "utilization_pct")
    max_sched, max_rw, max_rec, max_comp, max_futex, max_futex_p95, max_cpu, max_mem, max_io = (
        max(v, default=None) for v in (sched, runwait, reclaim, compact, futex, futex_p95, cpu, mem, io)
    )
    gpu_mean = round(sum(gpu) / len(gpu), 1) if gpu else None
    raw_pcie = ((kv_pcie if isinstance(kv_pcie, dict) else {}).get("pcie_physical") or {}).get("bus_saturation_pct")
    pcie = raw_pcie if _finite(raw_pcie) else None
    coverage = {"sched": len(sched), "runwait": len(runwait), "direct_reclaim": len(reclaim),
                "compaction": len(compact), "futex": len(futex),
                "psi_cpu": len(cpu), "psi_memory": len(mem), "psi_io": len(io), "gpu": len(gpu)}

    if high(max_rec, 10.0):
        category = "DIRECT_RECLAIM_MEMORY_STALL"
        severity = "CRITICAL"
        message = (f"Linux kernel direct memory reclaim stall detected (peak {max_rec} ms). "
                   "Allocating threads were synchronously blocked on page scanning/compaction.")
        recommendations = ["Inspect memory PSI and swap activity; increase free memory headroom or adjust KV cache allocation thresholds."]
    elif high(max_comp, 15.0):
        category = "THP_COMPACTION_STALL"
        severity = "WARNING"
        message = (f"Memory compaction stall detected (peak {max_comp} ms) during page allocation. "
                   "Kernel page migration delayed KV cache allocation.")
        recommendations = ["Consider configuring vm.compact_unevictable_allowed=0 or adjusting transparent_hugepage=madvise."]
    elif high(max_futex_p95, 25.0):
        category = "FUTEX_LOCK_CONTENTION"
        severity = "WARNING"
        message = (f"Thread synchronization futex stall detected (P95 {max_futex_p95} ms, window sum {max_futex} ms). "
                   "Check overlap with slow requests before attributing the wait to lock contention.")
        recommendations = ["Inspect worker thread concurrency, PyTorch/NCCL synchronization, and avoid excessive lock contention."]
    elif high(max_rw, 8000) and (max_sched is None or max_rw > max_sched * 1.5):
        category = "CPU_PREEMPTION_CONTENTION"
        severity = "CRITICAL" if high(max_rw, 15000) else "WARNING"
        message = (f"Excessive CPU time-slice preemption detected (runwait P99 {max_rw} us). "
                   "Runnable threads are frequently preempted and stalled in the runqueue.")
        recommendations = ["Check task priorities (nice values), CPU affinity (taskset), and reduce competing background threads."]
    elif high(max_sched, 5000) or high(max_cpu, 25):
        category = "HOST_SCHEDULING_CONTENTION"
        severity = "CRITICAL" if high(max_sched, 10000) else "WARNING"
        message = "Scheduling latency or CPU PSI crossed an exploratory threshold. Inspect the recorded scope before attributing this to inference workers."
        recommendations = ["Compare the same workload with and without controlled CPU contention; record worker identity and collector loss."]
    elif high(pcie, 75):
        category, severity = "HIGH_PCIE_UTILIZATION", "WARNING"
        message = "Sampled device traffic is high relative to the supplied link reference; a KV transfer bottleneck is not established."
        recommendations = ["Verify the actual link capacity and record device-timed transfers before changing cache budgets."]
    elif high(max_mem, 20) or high(max_io, 20):
        category, severity = "SYSTEM_MEMORY_IO_PRESSURE", "CRITICAL"
        message = "Host PSI indicates memory or I/O pressure. These host-wide observations do not establish paging or a KV-specific cause."
        recommendations = ["Inspect memory and I/O counters, then repeat the same workload with background activity controlled."]
    elif high(gpu_mean, 85):
        category, severity = "GPU_HIGH_UTILIZATION", "INFO"
        message = "Average sampled GPU activity is high. Utilization alone cannot distinguish compute, memory-bandwidth or other device bottlenecks."
        recommendations = ["Inspect GPU kernel and memory timing before choosing a compute optimization."]
    elif not any(coverage.values()):
        category, severity = "INSUFFICIENT_DATA", "INFO"
        message = "No usable scheduling, PSI or GPU observations; missing metrics do not establish healthy operation."
        recommendations = ["Collect usable observations and inspect source availability."]
    else:
        category, severity = "NO_RULE_TRIGGERED", "INFO"
        message = "No configured threshold was crossed in available observations. Missing domains remain unknown."
        recommendations = ["Check source coverage and repeat a controlled comparison before drawing conclusions."]
    return {
        "run_id": snapshots[0].get("run_id") if snapshots and isinstance(snapshots[0], dict) else None,
        "primary_bottleneck": category, "severity": severity, "summary": message,
        "assessment_kind": "heuristic", "causality_established": False,
        "source_coverage": coverage,
        "metrics_summary": {
            "sched_scope": sorted({(s.get("sched") or {}).get("scope", "unknown") for s in snapshots if isinstance(s, dict)}),
            "max_sched_p99_us": max_sched, "max_psi_cpu_avg10": max_cpu,
            "max_runwait_p99_us": max_rw, "peak_direct_reclaim_ms": max_rec,
            "peak_compaction_ms": max_comp, "peak_futex_stall_ms": max_futex,
            "peak_futex_p95_ms": max_futex_p95,
            "max_psi_mem_avg10": max_mem, "max_psi_io_avg10": max_io,
            "avg_gpu_utilization_pct": gpu_mean, "peak_pcie_bus_saturation_pct": pcie},
        "lagged_correlation": lagged_corr, "kv_pcie_transfer_analysis": kv_pcie,
        "recommendations": recommendations,
        "limitations": ["Thresholds are exploratory, not calibrated bottleneck classifiers.",
                         "Lagged correlation does not prove causality.",
                         "Host/device metrics do not establish per-request or per-process causes."]}

def main() -> None:
    parser = argparse.ArgumentParser(description="TraceKV Cross-Layer Alignment & Diagnosis Engine (v0.2)")
    parser.add_argument("--run-id", required=True, help="Experiment run ID")
    parser.add_argument("--dir", type=Path, default=None, help="Directory containing experiment artifacts")
    parser.add_argument("--out", type=Path, default=None, help="Output aligned_snapshots.jsonl path")
    parser.add_argument("--bucket-sec", type=float, default=1.0, help="Window duration in seconds")
    parser.add_argument("--kv-transfers", type=Path, default=None, help="Path to kv_transfers.jsonl")
    parser.add_argument("--diagnose", action="store_true", help="Generate exploratory bottleneck investigation hints")
    parser.add_argument("--diagnosis-out", type=Path, default=None, help="Path for bottleneck_diagnosis.json output")
    args = parser.parse_args()

    base_dir = args.dir or Path(f"results/{args.run_id}")
    out_file = args.out or base_dir / "aligned_snapshots.jsonl"

    sched_events = base_dir / "sched_events.jsonl"
    sched_summary = base_dir / "sched_summary.json"
    gpu_samples = base_dir / "gpu_samples.jsonl"
    system_samples = base_dir / "system_samples.jsonl"
    kv_samples = base_dir / "kv_samples.jsonl"
    kv_transfers = args.kv_transfers or base_dir / "kv_transfers.jsonl"

    print(f"Aligning experiment artifacts from {base_dir} -> {out_file}...")
    snapshots = generate_aligned_snapshots(
        run_id=args.run_id,
        sched_events_path=sched_events if sched_events.exists() else None,
        sched_summary_path=sched_summary if sched_summary.exists() else None,
        gpu_samples_path=gpu_samples if gpu_samples.exists() else None,
        system_samples_path=system_samples if system_samples.exists() else None,
        kv_samples_path=kv_samples if kv_samples.exists() else None,
        bucket_sec=args.bucket_sec,
    )
    count = write_aligned_snapshots(snapshots, out_file)
    print(f"Successfully generated {count} aligned snapshots in {out_file}.")

    if args.diagnose:
        # 1. Cross-correlation between sched latency and GPU utilization
        sched_series = [s.get("sched", {}).get("p50_us") for s in snapshots]
        gpu_series = [s.get("gpu", {}).get("utilization_pct") for s in snapshots]
        lagged = compute_lagged_correlation(sched_series, gpu_series, max_lag=3)

        # 2. KV PCIe transfer analysis
        kv_pcie = None
        if kv_transfers.exists() and gpu_samples.exists():
            kv_pcie = analyze_kv_pcie_transfers(
                kv_transfers_path=kv_transfers,
                gpu_samples_path=gpu_samples,
                sched_summary_path=sched_summary if sched_summary.exists() else None,
            )

        # 3. Diagnosis
        diag = diagnose_system_bottlenecks(snapshots, lagged_corr=lagged, kv_pcie=kv_pcie)
        diag_out = args.diagnosis_out or base_dir / "bottleneck_diagnosis.json"
        diag_out.parent.mkdir(parents=True, exist_ok=True)
        with open(diag_out, "w", encoding="utf-8") as f:
            json.dump(diag, f, indent=2, ensure_ascii=False)
        print(f"Bottleneck diagnosis saved -> {diag_out}")
        print(f"  Primary Bottleneck: [{diag['severity']}] {diag['primary_bottleneck']}")
        print(f"  Summary: {diag['summary']}")


if __name__ == "__main__":
    main()
