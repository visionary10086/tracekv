"""Unified metrics snapshot builder and multi-source aggregator.

Aggregates system memory, eBPF CPU scheduler latency, GPU memory/utilization,
and vLLM Prometheus metrics into a unified snapshot conforming to
`contracts/schema.py:validate_snapshot`.

Preserves 100% backward compatibility with existing MVP v0.1 contracts while
enriching the snapshot with microsecond-level CPU scheduler metrics and real GPU telemetry.

Author: 邓智文 (DAGER)
Project: TraceKV
"""

from __future__ import annotations

import logging

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from uuid import uuid4
from typing import Any

from collector.demo import collect_system_metrics
from collector.gpu import collect_gpu_metrics
from contracts.schema import validate_snapshot, utc_now
from engine.vllm_adapter import VllmAdapter


def _compute_window_start(end_iso: str, window_ms: int) -> str:
    """Compute ISO 8601 UTC window start from end timestamp and window duration."""
    try:
        clean = end_iso.replace("Z", "+00:00")
        end_dt = datetime.fromisoformat(clean)
        start_dt = end_dt - timedelta(milliseconds=window_ms)
        return start_dt.isoformat().replace("+00:00", "Z")
    except Exception:
        return end_iso


def build_unified_snapshot(
    run_id: str | None = None,
    vllm_adapter: VllmAdapter | None = None,
    sched_summary: dict | None = None,
    gpu_metrics: dict | None = None,
    system_metrics: dict | None = None,
    window_ms: int | None = None,
) -> dict[str, Any]:
    """Build a unified, cross-layer MetricsSnapshot.

    Parameters
    ----------
    run_id:
        Experiment or session identifier. Defaults to generated UUID.
    vllm_adapter:
        Optional VllmAdapter instance for sampling live KV cache metrics.
    sched_summary:
        Optional summary dict from `collector.cpu_scheduler.CollectorResult`.
        If present, CPU scheduler latency metrics (P50, P95, P99, unmatched switch-ins)
        are injected into `system` (preserving contract) and `sched`.
    gpu_metrics:
        Optional pre-collected GPU metrics dict. If None, queries live via `collector.gpu`.
    system_metrics:
        Optional pre-collected system metrics dict. If None, queries via `collector.demo`.
    window_ms:
        Sampling window duration in milliseconds. Defaults to adapter window or 1000.

    Returns
    -------
    dict
        Validated snapshot dictionary strictly passing `contracts.schema.validate_snapshot`.
    """
    effective_run_id = run_id or f"snapshot-{uuid4().hex[:12]}"

    # 1. System metrics (/proc/meminfo)
    sys_raw = collect_system_metrics() if system_metrics is None else system_metrics
    mem_available = sys_raw.get("mem_available_mb")
    disk_read_p95 = sys_raw.get("disk_read_p95_ms")
    disk_read_bytes = sys_raw.get("disk_read_bytes_per_s")
    sys_source = sys_raw.get("source", "proc")

    # 2. GPU telemetry (nvidia-smi)
    gpu_raw = collect_gpu_metrics() if gpu_metrics is None else gpu_metrics
    gpu_mem = gpu_raw.get("memory_used_mb")
    gpu_source = gpu_raw.get("source", "unavailable")

    # 3. vLLM KV Cache semantics
    kv_data = {"usage_ratio": None, "prefix_hit_ratio": None, "running_requests": None}
    kv_source = "unavailable"
    eff_window_ms = window_ms or 1000

    if vllm_adapter is not None:
        try:
            kv_data = vllm_adapter.sample()
            kv_source = "vllm"
            if vllm_adapter.last_window_ms:
                eff_window_ms = vllm_adapter.last_window_ms
        except Exception:
            logging.getLogger(__name__).debug("vLLM sampling failed", exc_info=True)
            kv_source = "unavailable"

    # Base contract snapshot
    system_section: dict[str, Any] = {
        "mem_available_mb": mem_available,
        "disk_read_p95_ms": disk_read_p95,
        "disk_read_bytes_per_s": disk_read_bytes,
    }

    # 4. Integrate eBPF CPU Scheduler Latency (Extension fields)
    sched_section: dict[str, Any] | None = None
    if sched_summary is not None:
        p50_ns = sched_summary.get("p50_ns")
        p95_ns = sched_summary.get("p95_ns")
        p99_ns = sched_summary.get("p99_ns")
        mean_ns = sched_summary.get("mean_ns")
        unmatched = sched_summary.get("unmatched_switch_count", 0)
        ev_count = sched_summary.get("event_count", 0)

        # Convert ns to us for human and policy friendliness
        p50_us = round(p50_ns / 1000.0, 2) if p50_ns is not None else None
        p95_us = round(p95_ns / 1000.0, 2) if p95_ns is not None else None
        p99_us = round(p99_ns / 1000.0, 2) if p99_ns is not None else None
        mean_us = round(mean_ns / 1000.0, 2) if mean_ns is not None else None

        # Extension fields inside system object (preserved by validate_snapshot)
        system_section["sched_p50_us"] = p50_us
        system_section["sched_p95_us"] = p95_us
        system_section["sched_p99_us"] = p99_us
        system_section["sched_unmatched_switch_count"] = unmatched

        sched_section = {
            "scope": sched_summary.get("scope", "system"),
            "p50_us": p50_us,
            "p95_us": p95_us,
            "p99_us": p99_us,
            "mean_us": mean_us,
            "unmatched_switch_count": unmatched,
            "event_count": ev_count,
            "dropped_count": sched_summary.get("dropped_events_count"),
        }
        sys_source = f"{sys_source}+ebpf_sched"

    end_ts = sys_raw.get("timestamp") or utc_now()
    start_ts = _compute_window_start(end_ts, eff_window_ms)

    # Enrich system and gpu sections with detailed telemetry if present
    for k in ("cpu", "memory", "psi", "io", "target_process"):
        if k in sys_raw and sys_raw[k] is not None:
            system_section[k] = sys_raw[k]

    gpu_section: dict[str, Any] = {"memory_used_mb": gpu_mem}
    for k in (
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
        "pcie_tx_kb_per_s", "pcie_rx_kb_per_s", "gpu_index", "gpu_uuid",
    ):
        if k in gpu_raw and gpu_raw[k] is not None:
            gpu_section[k] = gpu_raw[k]

    snapshot: dict[str, Any] = {
        "schema_version": "0.1",
        "run_id": effective_run_id,
        "timestamp": end_ts,
        "window_start_utc": start_ts,
        "window_end_utc": end_ts,
        "window_ms": eff_window_ms,
        "system": system_section,
        "gpu": gpu_section,
        "kv": kv_data,
        "sources": {
            "system": sys_source,
            "gpu": gpu_source,
            "kv": kv_source,
        },
    }

    if sched_section is not None:
        snapshot["sched"] = sched_section

    # Validation against shared contract (raises ValueError if contract violated)
    return validate_snapshot(snapshot)
