"""Managed Linux inference experiment. Raw records survive failure and cancellation."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from uuid import uuid4

from app.monitor import Monitor
from engine.llamacpp import LlamaCppAdapter, is_gguf, launch_command
from app.runtime import identity, PortLease
from app.collectors import capability, require_profile, SchedulerSession
from collector.ebpf.probe_registry import PROFILES
from tools.slo import evaluate as evaluate_slo
from collector.correlator import diagnose_system_bottlenecks, generate_aligned_snapshots
from contracts.schema import utc_now
from tools.results import results_root
from contracts.monitoring import MonitoringProfile
from contracts.cache import CPU_POLICIES, GPU_POLICIES
from policy.gpu import read_counters, read_peak, reset_peak
from policy.block_reuse import summarize as summarize_block_reuse
from tools.benchmark import get_resource, load_cases, request_one, summarize

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path = Path(path)
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temp = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as handle:
            temp = Path(handle.name)
            handle.write(payload)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def append_json(path, value):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def load_jsonl(path, *, invalid_lines=None):
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for lineno, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                if invalid_lines is not None:
                    invalid_lines.append((path.name, lineno, str(exc)))
                continue
            if isinstance(row, dict):
                rows.append(row)
            elif invalid_lines is not None:
                invalid_lines.append((path.name, lineno, "expected JSON object"))
    return rows


def _safe_epoch(value):
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except (ValueError, TypeError):
        return None


def _is_finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _merge_ebpf_section(items, sum_keys, max_keys):
    dicts = [item for item in items if isinstance(item, dict)]
    if not dicts:
        return None
    merged = dict(dicts[-1])
    for key in sum_keys:
        vals = [item[key] for item in dicts if key in item and _is_finite_number(item[key])]
        if vals:
            merged[key] = sum(vals)
    for key in max_keys:
        vals = [item[key] for item in dicts if key in item and _is_finite_number(item[key])]
        if vals:
            merged[key] = max(vals)
    return merged


def run_id(policy):
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + policy.replace("_", "-") + "-" + uuid4().hex[:10]


def validate_config(config, *, check_paths=True):
    if not isinstance(config,dict):
        raise ValueError("Experiment configuration must be an object")
    cfg = {
        "model_path": str(Path(os.environ.get("TRACEKV_MODEL_ROOT", "/opt/tracekv/models")) / "qwen2.5-0.5b-instruct"),
        "backend": "vllm", "served_name": "tracekv-model", "vllm_version": "0.11.2",
        "workload_path": "workloads/smoke.jsonl", "policy": "gpu_only",
        "requests": 6, "warmup": 1, "concurrency": 1, "max_tokens": 32,
        "gpu_policy": "gpu_lru", "gpu_kv_blocks": 64, "cpu_kv_blocks": 0,
        "max_model_len": 1024, "max_num_seqs": 4, "port": 8000, "sample_interval_ms": 1000,
        "timeout": 120, "startup_timeout": 600,
        "trace_profile": "sampling", "seed": 0, "batch_invariant": False,
        "ebpf": {"probe_set": "full"},
        "slo_ttft_ms": None, "slo_e2e_ms": None, "slo_tpot_ms": None,
        "monitoring_profile": {},
    }
    unknown = set(config) - set(cfg) - {"disable_thinking"}
    if unknown:
        raise ValueError("Unknown configuration fields: " + ", ".join(sorted(unknown)))
    cfg.update(config)
    if type(cfg.get("disable_thinking", False)) is not bool:
        raise ValueError("disable_thinking must be a boolean")
    # Default mode preserves the exact config of existing optimization checkpoints.
    if not cfg.get("disable_thinking"):
        cfg.pop("disable_thinking", None)
    cfg["monitoring_profile"] = MonitoringProfile.model_validate(cfg["monitoring_profile"]).model_dump()
    ranges = {"requests": (1, 10000), "warmup": (0, 100), "concurrency": (1, 4),
              "max_tokens": (1, 512), "gpu_kv_blocks": (1, 100000),
              "cpu_kv_blocks": (0, 100000), "max_model_len": (128, 32768),
              "max_num_seqs": (1, 16), "port": (1024, 65535), "sample_interval_ms": (250, 10000),
              "timeout": (1, 120), "startup_timeout": (10, 900)}
    for key, (lo, hi) in ranges.items():
        val = cfg[key]
        if type(val) is not int or not lo <= val <= hi:
            raise ValueError(f"{key} must be an integer in [{lo}, {hi}]")
    if type(cfg["batch_invariant"]) is not bool:
        raise ValueError("batch_invariant must be a boolean")
    if cfg["trace_profile"] not in ("off", "sampling", "ebpf"):
        raise ValueError("trace_profile must be off, sampling or ebpf")
    options = cfg["ebpf"]
    if (not isinstance(options, dict) or set(options) - {"probe_set"}
            or not isinstance(options.get("probe_set", "full"), str)
            or options.get("probe_set", "full") not in PROFILES):
        raise ValueError("Expected ebpf.probe_set in " + ", ".join(PROFILES))
    cfg["ebpf"] = {"probe_set": options.get("probe_set", "full")}
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] <= 2147483647:
        raise ValueError("seed must be an integer in [0, 2147483647]")
    for key in ("slo_ttft_ms", "slo_e2e_ms", "slo_tpot_ms"):
        value = cfg[key]
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value) or value <= 0):
            raise ValueError(key + " must be a positive finite number or null")
    if not isinstance(cfg["policy"], str) or cfg["policy"] not in ("gpu_only", *CPU_POLICIES):
        raise ValueError("Unknown cache policy")
    if not isinstance(cfg["gpu_policy"], str) or cfg["gpu_policy"] not in GPU_POLICIES:
        raise ValueError("Unknown GPU cache policy")
    if (cfg["policy"] == "gpu_only") != (cfg["cpu_kv_blocks"] == 0):
        raise ValueError("gpu_only requires zero CPU blocks; CPU cache policies require positive CPU blocks")
    for key in ("served_name", "vllm_version", "model_path", "workload_path"):
        if not isinstance(cfg[key], str) or not cfg[key].strip():
            raise ValueError(key + " must be a nonempty string")
    model = Path(cfg["model_path"])
    backend = "llama_cpp" if model.suffix.lower() == ".gguf" else "vllm"
    if config.get("backend", backend) != backend:
        raise ValueError("Backend does not match model format")
    cfg["backend"] = backend
    if backend == "llama_cpp":
        if cfg.get("disable_thinking"):
            raise ValueError("关闭思考仅适用于 Qwen3 的 vLLM 模型。")
        if check_paths and not is_gguf(model):
            raise ValueError("Expected a local GGUF model file with a valid header")
        if cfg["policy"] != "gpu_only" or cfg["gpu_policy"] != "gpu_lru" or cfg["batch_invariant"]:
            raise ValueError("GGUF uses native llama.cpp caching without vLLM cache policies or batch invariance")
    else:
        if cfg["vllm_version"] != "0.11.2":
            raise ValueError("This runner is verified for vLLM 0.11.2")
        if check_paths and not model.is_dir():
            raise ValueError("Local model directory does not exist")
    if not check_paths:
        return cfg
    workload = Path(cfg["workload_path"])
    if not workload.is_absolute():
        workload = ROOT / workload
    cfg["workload_path"] = str(workload.resolve())
    load_cases(workload)
    return cfg



def create_run(config, result_root, origin="cli", comparison_id=None, recommendation=None, optimization_id=None):
    """Create one validated, isolated experiment, shared by CLI and web API."""
    cfg = validate_config(config)
    from tools.kv_capacity import check_capacity
    prefixes = []
    capacity = check_capacity(cfg, prefixes=prefixes)
    root = Path(result_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    name = run_id(cfg["policy"])
    out = root / name
    out.mkdir(exist_ok=False)
    (out / "logs").mkdir()
    manifest = {
        "schema_version": 1, "run_id": name, "comparison_id": comparison_id,
        "optimization_id": optimization_id or comparison_id,
        "origin": origin, "recommendation": recommendation,
        "status": "running", "phase": "queued", "created_at_utc": utc_now(),
        "config": cfg, "recorded_requests": 0,
        "sources": {"sched": {"status": "unavailable",
                              "error": "Not requested or collector not started"}},
    }
    if capacity:
        manifest["kv_capacity"] = capacity
    if prefixes:
        write_json(out / "input_prefixes.json", {
            "workload_sha256": hashlib.sha256(Path(cfg["workload_path"]).read_bytes()).hexdigest(),
            "keys": prefixes,
        })
    write_json(out / "manifest.json", manifest)
    return out, manifest

_ROOT_CAUSE_RE = re.compile(
    r"(?:RuntimeError|OutOfMemoryError|CUDA out of memory|ValueError|OSError|ImportError|"
    r"ModuleNotFoundError|MemoryError|FileNotFoundError|PermissionError|EngineDeadError|"
    r"AssertionError|Failed to find C compiler|No such file or directory|Address already in use)",
    re.IGNORECASE,
)
_GENERIC_ERROR_RE = re.compile(r"(?:\bERROR\b|\bFATAL\b|\bCRITICAL\b|Exception:|Failed to\b)", re.IGNORECASE)


def _extract_server_error_summary(out, trace_dir=None, *, max_lines=3, max_chars=400):
    """Extract concise root-cause lines from the tail of server/launcher logs."""
    out_path = Path(out)
    candidates = []
    if trace_dir is not None:
        candidates.append(Path(trace_dir) / "server.log")
    default_server_log = out_path / "server" / "server.log"
    if default_server_log not in candidates:
        candidates.append(default_server_log)
    candidates.append(out_path / "logs" / "server-launcher.log")

    strong_matches = []
    generic_matches = []
    tail_fallback = []
    for log_path in candidates:
        if not log_path.is_file():
            continue
        try:
            text = log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lines = [line.strip() for line in text.splitlines()[-120:] if line.strip()]
        if not lines:
            continue
        for line in lines:
            if _ROOT_CAUSE_RE.search(line):
                if line not in strong_matches:
                    strong_matches.append(line)
            elif _GENERIC_ERROR_RE.search(line):
                if line not in generic_matches:
                    generic_matches.append(line)
        if lines[-1] not in tail_fallback:
            tail_fallback.append(lines[-1])

    selected = strong_matches[-max_lines:] if strong_matches else (
        generic_matches[-max_lines:] if generic_matches else tail_fallback[-1:]
    )
    if not selected:
        return None
    summary = " | ".join(selected)
    if len(summary) > max_chars:
        summary = summary[: max_chars - 3].rstrip() + "..."
    return summary


def stop_server(server):
    if server is None:
        return
    try:
        os.killpg(server.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        server.poll()  # reap the group leader
        try:
            os.killpg(server.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        try:
            os.killpg(server.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        server.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def analyze(out, monitoring_profile=None, *, manifest=None):
    from app.integrations import summarize as summarize_telemetry
    if manifest is None:
        manifest = json.loads((out / "manifest.json").read_text())
    telemetry = summarize_telemetry(out)
    write_json(out / "telemetry_summary.json", telemetry)
    corrupt_lines = []
    records = load_jsonl(out / "requests.jsonl", invalid_lines=corrupt_lines)
    samples = load_jsonl(out / "snapshots.jsonl", invalid_lines=corrupt_lines)
    started = manifest.get("measurement_started_at_utc")
    ended = manifest.get("measurement_finished_at_utc")
    duration = manifest.get("measurement_seconds", 0)
    summary = summarize(records, duration)
    from app.provenance import output_stats
    summary["output_completeness"] = output_stats(records)
    slo = evaluate_slo(records, duration, manifest["config"])
    summary["slo"] = slo
    write_json(out / "request_summary.json", summary)
    aligned = out / "aligned_snapshots.jsonl"
    limits = [
        "GPU metrics describe device index 0; system metrics describe the whole host.",
        "External eBPF/cache batches are summarized separately by collector and scope; they are not injected into sampled gauges.",
        "No automatic causal attribution or strategy performance claim is made.",
        "KV ratios retain actual sampling intervals; they are not averaged into fixed buckets.",
    ]
    aligned_rows = []
    aligned_bounds = []
    cfg = manifest.get("config") if isinstance(manifest.get("config"), dict) else {}
    raw_interval_ms = cfg.get("sample_interval_ms")
    interval_ms = float(raw_interval_ms) if (_is_finite_number(raw_interval_ms) and raw_interval_ms > 0) else 1000.0
    width = max(0.1, interval_ms / 1000.0)
    if started and ended:
        start_s, end_s = _safe_epoch(started), _safe_epoch(ended)
        if start_s is not None and end_s is not None and end_s > start_s:
            num_buckets = max(1, math.ceil((end_s - start_s) / width))
            if num_buckets > 100_000:
                num_buckets = 100_000
                width = (end_s - start_s) / num_buckets

            def _idx(ts):
                i = math.floor((ts - start_s) / width)
                if i < 0 or i >= num_buckets:
                    return None
                while i > 0 and ts < start_s + i * width:
                    i -= 1
                while i + 1 < num_buckets and ts >= min(end_s, start_s + (i + 1) * width):
                    i += 1
                left_i = start_s + i * width
                right_i = min(end_s, start_s + (i + 1) * width)
                return i if left_i <= ts < right_i else None

            sample_buckets = [[] for _ in range(num_buckets)]
            for s in samples:
                ts = _safe_epoch(s.get("timestamp"))
                if ts is not None and start_s <= ts < end_s:
                    bi = _idx(ts)
                    if bi is not None:
                        sample_buckets[bi].append(s)

            req_started_counts = [0] * num_buckets
            req_finished_counts = [0] * num_buckets
            for r in records:
                ts_a = _safe_epoch(r.get("started_at_utc"))
                if ts_a is not None and start_s <= ts_a < end_s:
                    bi = _idx(ts_a)
                    if bi is not None:
                        req_started_counts[bi] += 1
                ts_b = _safe_epoch(r.get("finished_at_utc"))
                if ts_b is not None and start_s <= ts_b < end_s:
                    bi = _idx(ts_b)
                    if bi is not None:
                        req_finished_counts[bi] += 1

            for i in range(num_buckets):
                left, right = start_s + i * width, min(end_s, start_s + (i + 1) * width)
                items = sample_buckets[i]
                left_utc = datetime.fromtimestamp(left, timezone.utc).isoformat().replace("+00:00", "Z")
                right_utc = datetime.fromtimestamp(right, timezone.utc).isoformat().replace("+00:00", "Z")
                row = {
                    "schema_version": "0.1", "run_id": manifest["run_id"],
                    "timestamp": right_utc,
                    "window_start_utc": left_utc,
                    "window_end_utc": right_utc,
                    "window_ms": max(1, round((right - left) * 1000)),
                    "system": {"mem_available_mb": None, "disk_read_p95_ms": None, "disk_read_bytes_per_s": None},
                    "gpu": {"memory_used_mb": None},
                    "kv": {"usage_ratio": None, "prefix_hit_ratio": None, "running_requests": None},
                    "sources": {"system": "unavailable", "gpu": "unavailable", "kv": "unavailable"},
                    "sample_count": len(items), "aggregation": "last gauge in window; KV interval retained separately",
                    "requests_started": req_started_counts[i],
                    "requests_finished": req_finished_counts[i],
                }
                if items:
                    last = items[-1]
                    if isinstance(last.get("system"), dict):
                        row["system"] = dict(last["system"])
                    if isinstance(last.get("gpu"), dict):
                        row["gpu"] = dict(last["gpu"])
                    if isinstance(last.get("sources"), dict):
                        row["sources"] = dict(last["sources"])
                    last_kv = last.get("kv") if isinstance(last.get("kv"), dict) else {}
                    row["kv"] = dict(last_kv, prefix_hit_ratio=None)
                    row["kv_interval"] = {
                        "ended_at_utc": last.get("timestamp"),
                        "window_ms": last.get("window_ms"),
                        "prefix_hit_ratio": last_kv.get("prefix_hit_ratio"),
                    }
                aligned_rows.append(row)
                aligned_bounds.append((left, right))

    sched_events_path = out / "sched_events.jsonl"
    sched_summary_path = out / "sched_summary.json"
    ebpf_aligned = []
    sched = (manifest.get("sources") or {}).get("sched") or {}
    sched_failed = isinstance(sched, dict) and (sched.get("status") == "failed" or (sched.get("quality") or {}).get("status") == "degraded")
    if sched_failed:
        limits.append("内核采集异常或计数不完整，已保留原始记录，本次诊断不采用这些指标。")
    if not sched_failed and sched_events_path.is_file() and sched_summary_path.is_file():
        bucket_sec = width
        ebpf_aligned = generate_aligned_snapshots(
            manifest["run_id"],
            sched_events_path=sched_events_path,
            sched_summary_path=sched_summary_path,
            gpu_samples_path=out / "gpu_samples.jsonl" if (out / "gpu_samples.jsonl").is_file() else None,
            system_samples_path=out / "system_samples.jsonl" if (out / "system_samples.jsonl").is_file() else None,
            kv_samples_path=out / "kv_samples.jsonl" if (out / "kv_samples.jsonl").is_file() else None,
            bucket_sec=bucket_sec,
        )
        if aligned_rows and ebpf_aligned:
            ebpf_windows = []
            for er in ebpf_aligned:
                ew_s = _safe_epoch(er.get("window_start_utc"))
                ew_e = _safe_epoch(er.get("window_end_utc"))
                if ew_s is not None and ew_e is not None:
                    ebpf_windows.append((ew_s, ew_e, er))
            ebpf_windows.sort(key=lambda item: item[0])
            ew_idx = 0
            ew_len = len(ebpf_windows)
            for row, (rw_start, rw_end) in zip(aligned_rows, aligned_bounds):
                while ew_idx < ew_len and ebpf_windows[ew_idx][1] <= rw_start:
                    ew_idx += 1
                matched = []
                k = ew_idx
                while k < ew_len and ebpf_windows[k][0] < rw_end:
                    if ebpf_windows[k][1] > rw_start:
                        matched.append(ebpf_windows[k][2])
                    k += 1
                if matched:
                    last_er = matched[-1]
                    sched_merged = _merge_ebpf_section(
                        [m.get("sched") for m in matched],
                        ("event_count",),
                        ("p50_us", "p95_us", "p99_us", "runwait_p99_us", "on_cpu_p99_us"),
                    )
                    if sched_merged is not None:
                        baseline_merged = _merge_ebpf_section(
                            [m.get("sched", {}).get("system_baseline") for m in matched if isinstance(m.get("sched"), dict)],
                            ("event_count",),
                            ("p50_us", "p95_us", "p99_us", "runwait_p99_us", "on_cpu_p99_us"),
                        )
                        if baseline_merged is not None:
                            sched_merged["system_baseline"] = baseline_merged
                        row["sched"] = sched_merged
                    mem_merged = _merge_ebpf_section(
                        [m.get("memory_stalls") for m in matched],
                        ("minor_page_faults", "major_page_faults", "user_page_faults", "kernel_page_faults"),
                        ("direct_reclaim_stall_ms", "compaction_stall_ms"),
                    )
                    if mem_merged is not None:
                        row["memory_stalls"] = mem_merged
                    sync_merged = _merge_ebpf_section(
                        [m.get("synchronization") for m in matched],
                        ("blocked_count", "idle_wait_count"),
                        ("blocked_stall_ms", "blocked_p95_ms", "blocked_p99_us", "idle_wait_ms"),
                    )
                    if sync_merged is not None:
                        row["synchronization"] = sync_merged
                    for sys_ext in ("direct_reclaim_stall_ms", "compaction_stall_ms", "page_faults"):
                        vals = [
                            m.get("system", {}).get(sys_ext)
                            for m in matched
                            if isinstance(m.get("system"), dict) and sys_ext in m["system"] and m["system"][sys_ext] is not None
                        ]
                        if not vals:
                            continue
                        if sys_ext == "page_faults":
                            dict_vals = [v for v in vals if isinstance(v, dict)]
                            if dict_vals:
                                pf_merged = {}
                                for d in dict_vals:
                                    for k, v in d.items():
                                        if _is_finite_number(v):
                                            pf_merged[k] = pf_merged.get(k, 0) + v
                                        elif k not in pf_merged:
                                            pf_merged[k] = v
                                row["system"][sys_ext] = pf_merged
                                continue
                            num_vals = [v for v in vals if _is_finite_number(v)]
                            row["system"][sys_ext] = sum(num_vals) if num_vals else vals[-1]
                        else:
                            num_vals = [v for v in vals if _is_finite_number(v)]
                            row["system"][sys_ext] = max(num_vals) if num_vals else vals[-1]
                    if (last_er.get("sources") or {}).get("sched"):
                        row["sources"]["sched"] = last_er["sources"]["sched"]
        elif not aligned_rows and ebpf_aligned:
            aligned_rows = ebpf_aligned

    tmp_aligned = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=aligned.parent, encoding="utf-8", delete=False) as handle:
            tmp_aligned = Path(handle.name)
            for row in aligned_rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        tmp_aligned.replace(aligned)
    finally:
        if tmp_aligned is not None:
            tmp_aligned.unlink(missing_ok=True)
    from engine.histograms import summarize_samples
    stage_summary = summarize_samples(samples)
    write_json(out / "stage_summary.json", stage_summary)
    from policy.monitoring import evaluate as evaluate_monitoring
    profile_path = out / "monitoring_profile.json"
    if monitoring_profile is not None:
        profile = MonitoringProfile.model_validate(monitoring_profile).model_dump()
        write_json(profile_path, profile)
    elif profile_path.exists():
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
    else:
        profile = manifest["config"].get("monitoring_profile", {})
    transfers_path = out / "kv_transfers.jsonl"
    transfers = load_jsonl(transfers_path, invalid_lines=corrupt_lines)
    occupancy = load_jsonl(out / "kv_cpu_occupancy.jsonl", invalid_lines=corrupt_lines)
    monitoring = evaluate_monitoring(
        manifest, samples, transfers, occupancy, records, profile,
    )
    if corrupt_lines:
        by_file = {}
        for filename, lineno, _ in corrupt_lines:
            by_file.setdefault(filename, []).append(lineno)
        detail = "；".join(
            f"{name} 跳过 {len(nums)} 行（行号 {', '.join(map(str, nums[:5]))}{'...' if len(nums) > 5 else ''}）"
            for name, nums in by_file.items()
        )
        limits.append(f"检测到损坏或截断的 JSONL 记录并已忽略：{detail}。")
    write_json(out / "kv_monitoring.json", monitoring)
    write_json(out / "next_detection.json", monitoring["next_detection"]["config"])
    from app.recommendations import assess
    from app.decisions import build_run_decision_record, write_decision_record
    assessment = assess(out, manifest, summary)
    analysis = {"run_id": manifest["run_id"], "status": manifest["status"],
                "gpu_cache": manifest.get("gpu_cache"),
                "block_reuse": summarize_block_reuse(out / "kv_block_events.jsonl",
                    manifest.get("measurement_start_ns"), manifest.get("measurement_end_ns"),
                    manifest["config"].get("cpu_kv_blocks"), run_id=manifest["run_id"]),
                "summary": summary, "source_status": manifest.get("sources", {}),
                "limitations": limits, "error": manifest.get("error"),
                "telemetry": telemetry, "telemetry_revision": telemetry["revision"], "slo": slo,
                "trace_profile": manifest["config"].get("trace_profile", "sampling"),
                "stage_histograms": stage_summary, "recommendation_assessment": assessment,
                "kv_monitoring": monitoring}
    from app.cross_layer import correlate
    from collector.correlator import analyze_kv_pcie_transfers
    pcie = (
        analyze_kv_pcie_transfers(transfers_path, out / "gpu_samples.jsonl", run_id=out.name, transfers=transfers)
        if transfers_path.is_file() else None
    )
    diagnosis_snapshots = ebpf_aligned if ebpf_aligned else samples
    diagnosis = diagnose_system_bottlenecks(diagnosis_snapshots, kv_pcie=pcie)
    preloaded_invalid = sum(
        1 for fname, _, _ in corrupt_lines
        if fname in ("requests.jsonl", "snapshots.jsonl", "kv_transfers.jsonl")
    )
    diagnosis["cross_layer"] = correlate(
        out, manifest, monitoring,
        requests=records, samples=samples, transfers=transfers, preloaded_invalid=preloaded_invalid,
    )
    diagnosis["run_id"] = manifest["run_id"]
    analysis["diagnosis"] = diagnosis
    from app.provenance import diagnosis_record
    write_json(out / "diagnosis_record.json", diagnosis_record(manifest, monitoring, diagnosis, samples))
    decision_record = build_run_decision_record(
        out, manifest, summary, diagnosis=diagnosis, monitoring=monitoring, assessment=assessment,
    )
    analysis["decision_record"] = decision_record
    write_decision_record(out, decision_record)
    write_json(out / "bottleneck_diagnosis.json", diagnosis)
    write_json(out / "analysis.json", analysis)
    write_json(out / "summary.json", {
        "run_id": manifest["run_id"], "status": manifest["status"],
        "config": manifest["config"], "requests": summary,
        "gpu_cache": manifest.get("gpu_cache"),
        "source_status": manifest.get("sources", {}),
        "diagnosis": diagnosis, "limitations": limits, "telemetry": telemetry,
        "stage_histograms": stage_summary, "recommendation_assessment": assessment,
        "kv_monitoring": monitoring, "decision_record": decision_record,
    })
    from tools.report import run_report
    run_report(out, manifest, analysis)
    return analysis


def execute(out, cfg, live=None):
    from tools.launch_vllm import loopback_host
    host = loopback_host()
    proxy_exceptions = os.environ.get("no_proxy", os.environ.get("NO_PROXY", ""))
    if proxy_exceptions != "*":
        os.environ["no_proxy"] = ",".join(filter(None, (proxy_exceptions, host)))
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["loopback_host"] = host
    stop = threading.Event()
    server = live["server"] if live else None
    reused_server = bool(live and server is not None)
    trace_dir = live["dir"] if live else out / "server"
    manifest["reused_server"] = reused_server
    manifest["server_startup_seconds"] = 0.0
    manifest["policy_switch_seconds"] = 0.0
    manifest["warmup_seconds"] = 0.0
    manifest["measurement_seconds"] = 0.0
    manifest["analysis_seconds"] = 0.0
    offsets = {}
    collector = None
    lease = PortLease(cfg["port"])
    gpu_lease = PortLease("managed-gpu")
    sampling_enabled = cfg["trace_profile"] != "off"

    def cancel(*_):
        stop.set()
        if collector is not None:
            collector.stop_event.set()
        if server is not None:
            try:
                os.killpg(server.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, cancel)
    manifest["runner_identity"] = identity()
    manifest["runner_ready"] = True
    write_json(out / "manifest.json", manifest)
    if (out / "cancel.flag").exists():
        stop.set()
    sampling_thread = None
    sampler_stop = threading.Event()
    monitor = Monitor(f"http://{host}:{cfg['port']}/metrics", cfg["sample_interval_ms"] / 1000)
    gguf = cfg.get("backend") == "llama_cpp"
    if gguf:
        monitor.adapter = LlamaCppAdapter(f"http://{host}:{cfg['port']}/metrics")
    monitor.run_id = out.name
    records = []
    manifest.setdefault("sources", {})
    for source in ("gpu", "system", "kv"):
        manifest["sources"].setdefault(source, {"status": "unavailable", "error": "No sample collected"})
    if not sampling_enabled:
        for source in ("gpu", "system", "kv", "sched"):
            manifest["sources"][source] = {"status": "disabled", "error": "Disabled by trace_profile=off"}
    elif cfg["trace_profile"] == "sampling":
        manifest["sources"]["sched"] = {"status": "disabled", "error": "eBPF not requested in sampling profile"}
    manifest["instrumentation_note"] = "Profile controls platform GPU/system/vLLM sampling and optional eBPF; request logging, GPU block counters and CPU offload hooks are common to all profiles."
    if gguf:
        manifest["instrumentation_note"] = "llama.cpp native metrics. vLLM block budgets, eviction policies and stage histograms do not apply."
    coverage = {}
    measurement_start = None
    log = None
    manifest_lock = threading.Lock()
    from collector.async_writer import AsyncJsonlWriter
    sample_writer = AsyncJsonlWriter()
    try:
        if gguf and live:
            raise ValueError("GGUF requires an isolated experiment")
        if not live:
            lease.acquire(out.name)
            gpu_lease.acquire(out.name)
        if cfg["trace_profile"] == "ebpf":
            profile = cfg.get("ebpf", {}).get("probe_set", "full")
            manifest["sources"]["sched"] = {"status": "starting", "phase": "checking", "probe_set": profile}
            try:
                require_profile(capability(), profile)
            except RuntimeError as exc:
                manifest["sources"]["sched"].update(status="failed", phase="failed", error=str(exc))
                raise RuntimeError("eBPF required: " + str(exc)) from exc
            manifest["sources"]["sched"]["phase"] = "waiting_for_model"
        if stop.is_set():
            raise InterruptedError("Experiment cancelled before startup")
        if platform.system() != "Linux":
            raise RuntimeError("Managed inference experiments require Linux")
        with socket.socket() as probe:
            if server is None and probe.connect_ex((host, cfg["port"])) == 0:
                raise RuntimeError("Inference port occupied; this runner will not stop an existing server")
        cases = load_cases(Path(cfg["workload_path"]))
        manifest["workload_sha256"] = hashlib.sha256(Path(cfg["workload_path"]).read_bytes()).hexdigest()
        prefixes = []
        prefix_file = out / "input_prefixes.json"
        if prefix_file.is_symlink():
            raise ValueError("Invalid input prefix artifact")
        if prefix_file.is_file():
            preflight = json.loads(prefix_file.read_text(encoding="utf-8"))
            if preflight["workload_sha256"] != manifest["workload_sha256"]:
                raise ValueError("Workload changed after tokenizer preflight")
            prefixes = preflight["keys"]
        isolate_warmup = bool(cfg["warmup"] and not gguf and not live)
        manifest["cache_preparation"] = ("fresh server, unique cache salt per warmup, unsalted measurement"
                                         if isolate_warmup else "fresh server, cyclic warmup")
        manifest["python"] = sys.version
        manifest["kernel"] = platform.release()
        manifest["clock_anchor"] = {"wall_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns()}
        version = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        manifest["git_commit"] = version.stdout.strip() or None
        diff = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
        manifest["git_worktree_dirty"] = bool(diff.stdout.strip()) if diff.returncode == 0 else None
        model = Path(cfg["model_path"])
        for filename in ("config.json", "tokenizer_config.json"):
            file = model / filename
            if file.exists():
                manifest[filename + "_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
        weight_hashes = []
        weights = [model] if gguf else sorted([*model.glob("*.safetensors"), *model.glob("*.bin")])
        for file in weights:
            digest = hashlib.sha256()
            with file.open("rb") as weight_file:
                for chunk in iter(lambda: weight_file.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            weight_hashes.append({"name":file.name,"bytes":file.stat().st_size,"sha256":digest.hexdigest()})
        manifest["model_weight_files"] = weight_hashes
        manifest["model_weights_digest"] = hashlib.sha256(json.dumps(weight_hashes,sort_keys=True).encode()).hexdigest() if weight_hashes else None
        manifest["model_revision"] = None
        manifest["model_identity_note"] = "Local weight files and configs are hashed; upstream weight revision is not independently verified."
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", OMP_NUM_THREADS="4", TRACEKV_RUN_ID=out.name,
                   TOKENIZERS_PARALLELISM="false",
                   VLLM_BATCH_INVARIANT="1" if cfg["batch_invariant"] else "0")
        if gguf:
            command = launch_command(cfg, host, env)
        else:
            command = [sys.executable, str(ROOT / "tools/launch_vllm.py"),
                       "--model", cfg["model_path"], "--expected-version", cfg["vllm_version"],
                       "--served-name", cfg["served_name"], "--port", str(cfg["port"]),
                       "--max-model-len", str(cfg["max_model_len"]), "--max-num-seqs", str(cfg["max_num_seqs"]),
                       "--num-gpu-blocks-override", str(cfg["gpu_kv_blocks"]), "--enforce-eager",
                       "--gpu-policy", cfg["gpu_policy"],
                       "--out", str(out / "server")]
            if cfg["policy"] in CPU_POLICIES:
                command += ["--cpu-kv-blocks", str(cfg["cpu_kv_blocks"]),
                            "--cpu-eviction-policy", CPU_POLICIES[cfg["policy"]],
                            "--cache-policy-seed", str(cfg["seed"])]
        manifest["server_command"] = command
        log = (out / "logs/server-launcher.log").open("w")
        cache_root = Path(os.environ.get("TRACEKV_RUNTIME_CACHE_ROOT", "/opt/tracekv/cache"))
        if cache_root.is_dir():
            env.update(XDG_CACHE_HOME=str(cache_root), HF_HOME=str(cache_root / "huggingface"),
                       TRITON_CACHE_DIR=str(cache_root / "triton"), VLLM_CACHE_ROOT=str(cache_root / "vllm"),
                       CUDA_CACHE_PATH=str(cache_root / "cuda"))
        manifest["runtime_environment"] = {key: env[key] for key in (
            "OMP_NUM_THREADS", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "VLLM_BATCH_INVARIANT",
            "XDG_CACHE_HOME", "HF_HOME", "TRITON_CACHE_DIR", "VLLM_CACHE_ROOT", "CUDA_CACHE_PATH") if key in env}
        env.pop("TRACEKV_POLICY_SOCKET", None)
        env.pop("TRACEKV_GPU_POLICY_SOCKET", None)
        if live:
            if cfg["policy"] in CPU_POLICIES and live.get("socket"):
                env["TRACEKV_POLICY_SOCKET"] = live["socket"]
            if not gguf and live.get("gpu_socket"):
                env["TRACEKV_GPU_POLICY_SOCKET"] = live["gpu_socket"]
            if reused_server:
                manifest["cache_preparation"] = "resident model, isolated reset cache, runtime policy switch"
            else:
                manifest["cache_preparation"] = (
                    "resident model, fresh server, cyclic warmup"
                    if cfg["warmup"] else "resident model, fresh server"
                )
            manifest["server_command"] = live.setdefault("command", command)
        startup_t0 = None
        if server is None:
            startup_t0 = time.monotonic()
            server = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                      start_new_session=True, env=env)
            if live:
                live["server"] = server
        manifest["server_pid"] = server.pid
        manifest["server_identity"] = identity(server.pid)
        manifest["phase"] = "switching_policy" if reused_server else "starting_server"
        write_json(out / "manifest.json", manifest)
        base = f"http://{host}:{cfg['port']}"
        deadline = time.monotonic() + cfg["startup_timeout"]
        while True:
            if stop.is_set():
                raise InterruptedError("Experiment cancelled")
            if server.poll() is not None:
                if log:
                    log.flush()
                detail = _extract_server_error_summary(out, trace_dir)
                msg = "Inference server exited; inspect logs/server-launcher.log and server/server.log"
                if detail:
                    msg = f"{msg} | {detail}"
                raise RuntimeError(msg)
            try:
                get_resource(base + "/health", 1)
                break
            except (OSError, http.client.HTTPException):
                if time.monotonic() >= deadline:
                    raise TimeoutError("Inference server startup timed out")
                stop.wait(1)
        if startup_t0 is not None:
            manifest["server_startup_seconds"] = round(time.monotonic() - startup_t0, 6)
        gpu_ack = None
        if live:
            from tools.live_cache import switch, switch_gpu
            switch_t0 = time.monotonic()
            manifest["phase"] = "switching_policy"
            write_json(out / "manifest.json", manifest)
            if reused_server and not gguf and live.get("gpu_socket"):
                gpu_ack = switch_gpu(live["gpu_socket"], cfg["gpu_policy"], reset_cache=True)
            if cfg["policy"] in CPU_POLICIES and live.get("socket"):
                manifest["live_policy"] = switch(live["socket"], cfg["policy"], reset_cache=reused_server)
            manifest["policy_switch_seconds"] = round(time.monotonic() - switch_t0, 6)
        if not gguf:
            receipt = json.loads((trace_dir / "gpu_policy.json").read_text(encoding="utf-8"))
            if receipt["gpu_policy"] != cfg["gpu_policy"] or receipt["blocks"] != cfg["gpu_kv_blocks"]:
                raise RuntimeError("vLLM GPU cache policy or block budget differs from the scheduled configuration")
            if gpu_ack is not None:
                for key in ("previous", "version", "cache_reset"):
                    if key in gpu_ack:
                        receipt[key] = gpu_ack[key]
            manifest["gpu_cache"] = receipt
            if live and cfg["policy"] == "gpu_only":
                manifest["live_policy"] = dict(
                    receipt,
                    policy="gpu_only",
                    cache_reset=bool((gpu_ack or {}).get("cache_reset", False)),
                )
        if live:
            if cfg["policy"] in CPU_POLICIES:
                for filename in ("kv_transfers.jsonl", "kv_cpu_occupancy.jsonl", "kv_block_events.jsonl"):
                    source = trace_dir / filename
                    offsets[filename] = source.stat().st_size if source.exists() else 0
                append_json(out / "kv_cpu_occupancy.jsonl", dict(run_id=out.name, operation="window_start",
                            monotonic_ns=time.monotonic_ns(), capacity_blocks=cfg["cpu_kv_blocks"],
                            occupied_blocks=manifest["live_policy"]["occupied_blocks"], evicted_blocks=0,
                            eviction_policy=manifest["live_policy"]["algorithm"]))
            if not gguf:
                gpu_events_source = trace_dir / "gpu_block_events.jsonl"
                offsets["gpu_block_events.jsonl"] = gpu_events_source.stat().st_size if gpu_events_source.exists() else 0
        manifest["phase"] = "warmup"
        write_json(out / "manifest.json", manifest)
        def send_request(i, *, warming=False):
            index = i % len(cases)
            case = cases[index]
            row = request_one(base, cfg["served_name"], case, i, cfg["max_tokens"],
                              cfg["timeout"], seed=cfg["seed"], disable_thinking=cfg.get("disable_thinking", False),
                              cache_salt=f"tracekv-warmup-{i}" if warming and isolate_warmup else None)
            if prefixes:
                row["input_prefix_sha256"] = prefixes[index]
            if "expected_output" in case:
                row["expected_match"] = row.get("output_text") == case["expected_output"]
            return row

        warmup_t0 = time.monotonic()
        for i in range(cfg["warmup"]):
            if stop.is_set():
                raise InterruptedError("Experiment cancelled")
            result = send_request(i, warming=True)
            append_json(out / "warmup.jsonl", dict(result, run_id=out.name))
            if not result["success"]:
                raise RuntimeError("Warmup request failed; inspect warmup.jsonl")
        manifest["warmup_seconds"] = round(time.monotonic() - warmup_t0, 6)

        if cfg["trace_profile"] == "ebpf":
            if not manifest.get("server_identity") or server.poll() is not None:
                raise RuntimeError("Cannot confirm inference launcher identity")
            collector = SchedulerSession(out, server.pid, profile=profile, expected_identity=manifest["server_identity"])
            manifest["phase"] = "attaching"
            manifest["sources"]["sched"] = collector.state()
            write_json(out / "manifest.json", manifest)
            collector.start()
            collector.wait_ready(stop)
            manifest["sources"]["sched"] = collector.state()

        def sample():
            value = monitor.sample()
            if collector is not None:
                current = collector.state()
                value["source_status"]["sched"] = {k: current[k] for k in
                    ("status", "phase", "probe_set", "target_observed", "event_count", "error")}
            else:
                value["source_status"]["sched"] = manifest["sources"]["sched"]
            sample_writer.write(out / "snapshots.jsonl", value)
            for domain, filename in (("kv", "kv_samples.jsonl"), ("gpu", "gpu_samples.jsonl"), ("system", "system_samples.jsonl")):
                sample_writer.write(out / filename, dict(value[domain], run_id=out.name, timestamp=value["timestamp"],
                                                         window_ms=value["window_ms"], source=value["sources"][domain]))
            for source, state in value["source_status"].items():
                if source == "sched":
                    continue
                count = coverage.setdefault(source, {"sample_count": 0, "failed_sample_count": 0,
                    "first_sample_utc": None, "last_sample_utc": None})
                if state["status"] == "ok":
                    count["sample_count"] += 1
                    count["first_sample_utc"] = count["first_sample_utc"] or value["timestamp"]
                    count["last_sample_utc"] = value["timestamp"]
                elif state["status"] == "failed":
                    count["failed_sample_count"] += 1
                with manifest_lock:
                    manifest["sources"][source] = dict(state, **count)

        if sampling_enabled:
            sample()  # counter baseline before the formal measurement
        gpu_start = None if gguf else read_counters(trace_dir)
        if not gguf:
            reorder_path = trace_dir / "gpu_reorders.jsonl"
            reorder_offset = reorder_path.stat().st_size if reorder_path.exists() else 0
        if not gguf:
            reset_peak(trace_dir)
        with manifest_lock:
            manifest["measurement_started_at_utc"] = utc_now()
            measurement_start = time.monotonic()
            manifest["measurement_start_ns"] = time.monotonic_ns()
            manifest["phase"] = "measuring"
            write_json(out / "manifest.json", dict(manifest))

        def sampling():
            while not sampler_stop.wait(cfg["sample_interval_ms"] / 1000):
                try:
                    sample()
                except Exception as exc:
                    with manifest_lock:
                        manifest["sampling_error"] = str(exc)

        if sampling_enabled:
            sample()
            sampling_thread = threading.Thread(target=sampling, daemon=True)
            sampling_thread.start()

        def request(i):
            item = send_request(i)
            item.update(run_id=out.name)
            item["started_at_utc"] = item["started_at_utc"].replace("+00:00", "Z")
            return item

        pool = ThreadPoolExecutor(max_workers=cfg["concurrency"])
        pending = {}
        next_index = 0
        next_progress = 0
        try:
            while next_index < cfg["requests"] or pending:
                if stop.is_set():
                    stop_server(server)
                    server = None
                    raise InterruptedError("Experiment cancelled")
                if server.poll() is not None:
                    if log:
                        log.flush()
                    detail = _extract_server_error_summary(out, trace_dir)
                    msg = "Inference server exited during measurement"
                    if detail:
                        msg = f"{msg} | {detail}"
                    raise RuntimeError(msg)
                if collector is not None and collector.error:
                    raise RuntimeError("Required collector failed: " + collector.error)
                while next_index < cfg["requests"] and len(pending) < cfg["concurrency"]:
                    future = pool.submit(request, next_index)
                    pending[future] = next_index
                    next_index += 1
                done, _ = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
                for future in done:
                    pending.pop(future)
                    record = future.result()
                    records.append(record)
                    append_json(out / "requests.jsonl", record)
                with manifest_lock:
                    manifest["recorded_requests"] = len(records)
                    if done or time.monotonic() >= next_progress:
                        if collector is not None:
                            manifest["sources"]["sched"] = collector.state()
                        write_json(out / "manifest.json", dict(manifest))
                        next_progress = time.monotonic() + 1
        finally:
            if stop.is_set() or pending:
                stop_server(server)
                server = None
            pool.shutdown(wait=True, cancel_futures=True)
            for future in pending:
                if not future.cancelled():
                    try:
                        record = future.result()
                        records.append(record)
                        append_json(out / "requests.jsonl", record)
                    except Exception:
                        pass
        manifest["measurement_finished_at_utc"] = utc_now()
        manifest["measurement_end_ns"] = time.monotonic_ns()
        manifest["measurement_seconds"] = time.monotonic() - measurement_start
        if not gguf:
            gpu_end = read_counters(trace_dir)
            manifest["gpu_cache"]["peak_active_blocks"] = read_peak(trace_dir)
            if reorder_path.exists():
                with reorder_path.open("rb") as f:
                    f.seek(reorder_offset)
                    manifest["gpu_cache"]["priority_rebuilds"] = [json.loads(line) for line in f]
            manifest["gpu_cache"].update({key: value - gpu_start[key] for key, value in gpu_end.items()})
        manifest["status"] = "completed" if all(r["success"] for r in records) else "failed"
        if manifest["status"] == "failed":
            manifest["error"] = "One or more requests failed"
    except Exception as exc:
        manifest["status"] = "interrupted" if stop.is_set() else "failed"
        manifest["error"] = str(exc)
        if collector is not None and not collector.ready_event.is_set():
            collector.error = collector.error or str(exc)
    finally:
        try:
            sampler_stop.set()
            if sampling_thread:
                sampling_thread.join(timeout=8)
            sampler_still_alive = bool(sampling_thread and sampling_thread.is_alive())
            if measurement_start and "measurement_finished_at_utc" not in manifest:
                with manifest_lock:
                    manifest["measurement_finished_at_utc"] = utc_now()
                    manifest["measurement_end_ns"] = time.monotonic_ns()
                    manifest["measurement_seconds"] = time.monotonic() - measurement_start
            if collector is not None:
                try:
                    collector.stop_event.set()
                    with manifest_lock:
                        manifest["sources"]["sched"] = collector.state()
                        write_json(out / "manifest.json", dict(manifest, status="running", phase="stopping"))
                except OSError as exc:
                    collector.error = collector.error or str(exc)
                try:
                    sched_final = collector.stop(cancelled=stop.is_set(),
                        start_ns=manifest.get("measurement_start_ns"), end_ns=manifest.get("measurement_end_ns"))
                    with manifest_lock:
                        manifest["sources"]["sched"] = sched_final
                except Exception as exc:
                    collector.error = str(exc)
                    with manifest_lock:
                        manifest["sources"]["sched"] = collector.state()
                with manifest_lock:
                    if collector.error and manifest.get("status") == "completed":
                        manifest["status"] = "failed"
                        manifest["error"] = "Required collector failed: " + collector.error
            else:
                with manifest_lock:
                    if manifest["sources"]["sched"].get("status") == "starting":
                        manifest["sources"]["sched"].update(status="unavailable", phase="not_started",
                                                            error=manifest.get("error") or "Measurement not started")
            if sampling_enabled and not sampler_still_alive and server and server.poll() is None and measurement_start:
                try:
                    sample()
                except Exception as exc:
                    with manifest_lock:
                        manifest["final_sample_error"] = str(exc)
            sample_writer.close()
            # A live session keeps the server and reads only this window.
            try:
                if not live:
                    stop_server(server)
                elif server and manifest["status"] == "completed":
                    if cfg["policy"] in CPU_POLICIES and live.get("socket"):
                        from tools.live_cache import switch
                        ack = switch(live["socket"], cfg["policy"], reset_cache=False)
                        if ack["version"] != manifest["live_policy"]["version"]:
                            raise RuntimeError("Policy changed during measurement")
                    if not gguf and live.get("gpu_socket"):
                        from tools.live_cache import gpu_status
                        gack = gpu_status(live["gpu_socket"])
                        expected_ver = (manifest.get("gpu_cache") or {}).get("version")
                        if expected_ver is not None and gack.get("version") != expected_ver:
                            raise RuntimeError("GPU policy changed during measurement")
            except Exception as exc:
                with manifest_lock:
                    manifest.update(status="failed", error="Server cleanup failed: " + str(exc))
            if log:
                log.close()
                log = None
            for filename in ("kv_transfers.jsonl", "kv_cpu_occupancy.jsonl", "kv_block_events.jsonl", "gpu_block_events.jsonl"):
                source = trace_dir / filename
                if source.exists() and (not live or filename in offsets):
                    try:
                        with source.open("rb") as stream, (out / filename).open("a", encoding="utf-8") as dest:
                            stream.seek(offsets.get(filename, 0))
                            for raw_line in stream:
                                if not raw_line.strip():
                                    continue
                                if not raw_line.endswith(b"\n"):
                                    # Tolerate a truncated trailing line written as the server exited.
                                    try:
                                        parsed = json.loads(raw_line)
                                    except ValueError:
                                        continue
                                else:
                                    parsed = json.loads(raw_line)
                                if not isinstance(parsed, dict):
                                    continue
                                parsed["run_id"] = out.name
                                dest.write(json.dumps(parsed, ensure_ascii=False, allow_nan=False) + "\n")
                    except (OSError, ValueError, TypeError) as exc:
                        with manifest_lock:
                            manifest["normalization_error"] = str(exc)
                            manifest["status"] = "failed"
            with manifest_lock:
                manifest["recorded_requests"] = len(records)
                if manifest.get("status") == "running":
                    manifest["status"] = "interrupted" if stop.is_set() else "failed"
                    manifest.setdefault("error", "Experiment interrupted" if stop.is_set() else "Experiment exited unexpectedly")
                manifest["finished_at_utc"] = utc_now()
                manifest["phase"] = "analyzing"
                analyzing_snapshot = dict(manifest, status="running", phase="analyzing", finished_at_utc=None)
                final_for_analyze = dict(manifest, phase="finished")
            analysis_t0 = time.monotonic()
            try:
                # Reports need the final outcome. Publish it only after all artifacts exist.
                write_json(out / "manifest.json", analyzing_snapshot)
                analyze(out, manifest=final_for_analyze)
            except Exception as exc:
                with manifest_lock:
                    manifest.update(
                        status="failed",
                        phase="finished",
                        finished_at_utc=manifest.get("finished_at_utc") or utc_now(),
                        error=f"Analysis failed: {exc}",
                    )
            except BaseException as exc:
                with manifest_lock:
                    manifest.update(
                        status="interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) or stop.is_set() else "failed",
                        phase="finished",
                        finished_at_utc=manifest.get("finished_at_utc") or utc_now(),
                        error=f"Analysis interrupted: {exc}" if str(exc) else "Analysis interrupted",
                    )
                raise
            finally:
                with manifest_lock:
                    manifest["analysis_seconds"] = round(time.monotonic() - analysis_t0, 6)
        finally:
            try:
                sample_writer.close()
            except Exception:
                pass
            if log:
                try:
                    log.close()
                except Exception:
                    pass
            try:
                with manifest_lock:
                    manifest["phase"] = "finished"
                    if manifest.get("status") == "running":
                        manifest["status"] = "failed"
                        manifest.setdefault("error", "Analysis did not finish")
                    manifest["finished_at_utc"] = manifest.get("finished_at_utc") or utc_now()
                    manifest_out = dict(manifest)
                write_json(out / "manifest.json", manifest_out)
            finally:
                gpu_lease.release()
                lease.release()
    return 0 if manifest["status"] == "completed" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    entry = parser.add_mutually_exclusive_group(required=True)
    entry.add_argument("--run-dir", type=Path, help="Existing run directory")
    entry.add_argument("--config", type=Path, help="JSON experiment configuration; creates a new run_id")
    parser.add_argument("--results-dir", type=Path, default=results_root())
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--monitoring-profile", type=Path, help="JSON monitoring profile for offline reanalysis")
    parser.add_argument("--recommendation-id", type=str, default=None, help="Recommendation ID from strategy evaluation")
    args = parser.parse_args()
    if args.analyze_only:
        if args.config or args.recommendation_id:
            parser.error("--analyze-only requires --run-dir")
        profile = json.loads(args.monitoring_profile.read_text(encoding="utf-8")) if args.monitoring_profile else None
        analyze(args.run_dir, profile)
        return 0
    if args.monitoring_profile:
        parser.error("--monitoring-profile requires --analyze-only")
    if args.config:
        try:
            config = json.loads(args.config.read_text(encoding="utf-8"))
            if not isinstance(config, dict):
                raise ValueError("Configuration must be a JSON object")
            recommendation = None
            if args.recommendation_id:
                from app.jobs import Jobs
                from app.recommendations import resolve
                recommendation = resolve(Jobs(args.results_dir), args.recommendation_id, config)
            args.run_dir, manifest = create_run(config, args.results_dir, recommendation=recommendation)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps({"run_id": manifest["run_id"], "result_dir": str(args.run_dir)},
                         ensure_ascii=False), flush=True)
    elif args.recommendation_id:
        parser.error("--recommendation-id requires --config")
    data = json.loads((args.run_dir / "manifest.json").read_text())
    return execute(args.run_dir, validate_config(data["config"]))


if __name__ == "__main__":
    raise SystemExit(main())
