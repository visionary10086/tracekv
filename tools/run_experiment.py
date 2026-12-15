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
import signal
import socket
import subprocess
import sys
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
from policy.gpu import read_counters
from policy.block_reuse import summarize as summarize_block_reuse
from tools.benchmark import get_resource, load_cases, request_one, summarize

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def append_json(path, value):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def load_jsonl(path, *, invalid_lines=None):
    if not path.exists():
        return []
    rows = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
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
    capacity = check_capacity(cfg)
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
    write_json(out / "manifest.json", manifest)
    return out, manifest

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
    server.wait(timeout=5)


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
    slo = evaluate_slo(records, duration, manifest["config"])
    summary["slo"] = slo
    write_json(out / "request_summary.json", summary)
    aligned = out / "aligned_snapshots.jsonl"
    aligned.write_text("", encoding="utf-8")
    limits = [
        "GPU metrics describe device index 0; system metrics describe the whole host.",
        "External eBPF/cache batches are summarized separately by collector and scope; they are not injected into sampled gauges.",
        "No automatic causal attribution or strategy performance claim is made.",
        "KV ratios retain actual sampling intervals; they are not averaged into fixed buckets.",
    ]
    aligned_rows = []
    if started and ended:
        epoch = lambda value: datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        start_s, end_s = epoch(started), epoch(ended)
        width = manifest["config"]["sample_interval_ms"] / 1000
        for i in range(max(1, math.ceil((end_s - start_s) / width))):
            left, right = start_s + i * width, min(end_s, start_s + (i + 1) * width)
            items = [s for s in samples if s.get("timestamp") and left <= epoch(s["timestamp"]) < right]
            row = {
                "schema_version": "0.1", "run_id": manifest["run_id"],
                "timestamp": datetime.fromtimestamp(right, timezone.utc).isoformat().replace("+00:00", "Z"),
                "window_start_utc": datetime.fromtimestamp(left, timezone.utc).isoformat().replace("+00:00", "Z"),
                "window_end_utc": datetime.fromtimestamp(right, timezone.utc).isoformat().replace("+00:00", "Z"),
                "window_ms": max(1, round((right - left) * 1000)),
                "system": {"mem_available_mb": None, "disk_read_p95_ms": None, "disk_read_bytes_per_s": None},
                "gpu": {"memory_used_mb": None},
                "kv": {"usage_ratio": None, "prefix_hit_ratio": None, "running_requests": None},
                "sources": {"system": "unavailable", "gpu": "unavailable", "kv": "unavailable"},
                "sample_count": len(items), "aggregation": "last gauge in window; KV interval retained separately",
                "requests_started": sum(bool(r.get("started_at_utc")) and left <= epoch(r["started_at_utc"]) < right for r in records),
                "requests_finished": sum(bool(r.get("finished_at_utc")) and left <= epoch(r["finished_at_utc"]) < right for r in records),
            }
            if items:
                last = items[-1]
                row["system"] = dict(last["system"])
                row["gpu"] = dict(last["gpu"])
                row["sources"] = dict(last["sources"])
                row["kv"] = dict(last["kv"], prefix_hit_ratio=None)
                row["kv_interval"] = {"ended_at_utc": last["timestamp"], "window_ms": last["window_ms"],
                                      "prefix_hit_ratio": last["kv"]["prefix_hit_ratio"]}
            aligned_rows.append(row)

    sched_events_path = out / "sched_events.jsonl"
    sched_summary_path = out / "sched_summary.json"
    ebpf_aligned = []
    sched = manifest.get("sources", {}).get("sched", {})
    sched_failed = sched.get("status") == "failed" or (sched.get("quality") or {}).get("status") == "degraded"
    if sched_failed:
        limits.append("内核采集异常或计数不完整，已保留原始记录，本次诊断不采用这些指标。")
    if not sched_failed and sched_events_path.is_file() and sched_summary_path.is_file():
        bucket_sec = max(0.1, manifest["config"]["sample_interval_ms"] / 1000)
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
            epoch_fn = lambda value: datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
            ebpf_windows = [
                (epoch_fn(er["window_start_utc"]), epoch_fn(er["window_end_utc"]), er)
                for er in ebpf_aligned if er.get("window_start_utc") and er.get("window_end_utc")
            ]
            for row in aligned_rows:
                rw_start, rw_end = epoch_fn(row["window_start_utc"]), epoch_fn(row["window_end_utc"])
                matched = [er for ew_s, ew_e, er in ebpf_windows if ew_s < rw_end and ew_e > rw_start]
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

    for row in aligned_rows:
        append_json(aligned, row)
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
    monitoring = evaluate_monitoring(
        manifest, samples, load_jsonl(out / "kv_transfers.jsonl", invalid_lines=corrupt_lines),
        load_jsonl(out / "kv_cpu_occupancy.jsonl", invalid_lines=corrupt_lines), records, profile,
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
    transfers_path = out / "kv_transfers.jsonl"
    pcie = analyze_kv_pcie_transfers(transfers_path, out / "gpu_samples.jsonl", run_id=out.name) if transfers_path.is_file() else None
    diagnosis_snapshots = ebpf_aligned if ebpf_aligned else samples
    diagnosis = diagnose_system_bottlenecks(diagnosis_snapshots, kv_pcie=pcie)
    diagnosis["cross_layer"] = correlate(out, manifest, monitoring)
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
    trace_dir = live["dir"] if live else out / "server"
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
        manifest["cache_preparation"] = "fresh server, deterministic cyclic warmup; no per-request reset"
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
        if live:
            env["TRACEKV_POLICY_SOCKET"] = live["socket"]
            manifest["cache_preparation"] = "resident model, shared warm cache, cyclic warmup"
            manifest["server_command"] = live.setdefault("command", command)
        if server is None:
            server = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                      start_new_session=True, env=env)
            if live:
                live["server"] = server
        manifest["server_pid"] = server.pid
        manifest["server_identity"] = identity(server.pid)
        manifest["phase"] = "starting_server"
        write_json(out / "manifest.json", manifest)
        base = f"http://{host}:{cfg['port']}"
        deadline = time.monotonic() + cfg["startup_timeout"]
        while True:
            if stop.is_set():
                raise InterruptedError("Experiment cancelled")
            if server.poll() is not None:
                raise RuntimeError("Inference server exited; inspect logs/server-launcher.log and server/server.log")
            try:
                get_resource(base + "/health", 1)
                break
            except (OSError, http.client.HTTPException):
                if time.monotonic() >= deadline:
                    raise TimeoutError("Inference server startup timed out")
                stop.wait(1)
        if not gguf:
            receipt = json.loads((trace_dir / "gpu_policy.json").read_text(encoding="utf-8"))
            if receipt["gpu_policy"] != cfg["gpu_policy"] or receipt["blocks"] != cfg["gpu_kv_blocks"]:
                raise RuntimeError("vLLM GPU cache policy or block budget differs from the scheduled configuration")
            manifest["gpu_cache"] = receipt
        if live:
            from tools.live_cache import switch
            manifest["live_policy"] = switch(live["socket"], cfg["policy"])
            for filename in ("kv_transfers.jsonl", "kv_cpu_occupancy.jsonl", "kv_block_events.jsonl"):
                source = trace_dir / filename
                offsets[filename] = source.stat().st_size if source.exists() else 0
            append_json(out / "kv_cpu_occupancy.jsonl", dict(run_id=out.name, operation="window_start",
                        monotonic_ns=time.monotonic_ns(), capacity_blocks=cfg["cpu_kv_blocks"],
                        occupied_blocks=manifest["live_policy"]["occupied_blocks"], evicted_blocks=0,
                        eviction_policy=manifest["live_policy"]["algorithm"]))
        manifest["phase"] = "warmup"
        write_json(out / "manifest.json", manifest)
        def send_request(i):
            return request_one(base, cfg["served_name"], cases[i % len(cases)], i, cfg["max_tokens"],
                               cfg["timeout"], seed=cfg["seed"], disable_thinking=cfg.get("disable_thinking", False))

        for i in range(cfg["warmup"]):
            if stop.is_set():
                raise InterruptedError("Experiment cancelled")
            result = send_request(i)
            append_json(out / "warmup.jsonl", dict(result, run_id=out.name))
            if not result["success"]:
                raise RuntimeError("Warmup request failed; inspect warmup.jsonl")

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
            append_json(out / "snapshots.jsonl", value)
            for domain, filename in (("kv", "kv_samples.jsonl"), ("gpu", "gpu_samples.jsonl"), ("system", "system_samples.jsonl")):
                append_json(out / filename, dict(value[domain], run_id=out.name, timestamp=value["timestamp"],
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

        manifest_lock = threading.Lock()
        if sampling_enabled:
            sample()  # counter baseline before the formal measurement
        gpu_start = None if gguf else read_counters(trace_dir)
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
                    raise RuntimeError("Inference server exited during measurement")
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
        sampler_stop.set()
        if sampling_thread:
            sampling_thread.join(timeout=8)
        if measurement_start and "measurement_finished_at_utc" not in manifest:
            manifest["measurement_finished_at_utc"] = utc_now()
            manifest["measurement_end_ns"] = time.monotonic_ns()
            manifest["measurement_seconds"] = time.monotonic() - measurement_start
        if collector is not None:
            try:
                collector.stop_event.set()
                manifest["sources"]["sched"] = collector.state()
                write_json(out / "manifest.json", dict(manifest, status="running", phase="stopping"))
            except OSError as exc:
                collector.error = collector.error or str(exc)
            try:
                manifest["sources"]["sched"] = collector.stop(cancelled=stop.is_set(),
                    start_ns=manifest.get("measurement_start_ns"), end_ns=manifest.get("measurement_end_ns"))
            except Exception as exc:
                collector.error = str(exc)
                manifest["sources"]["sched"] = collector.state()
            if collector.error and manifest.get("status") == "completed":
                manifest["status"] = "failed"
                manifest["error"] = "Required collector failed: " + collector.error
        elif manifest["sources"]["sched"].get("status") == "starting":
            manifest["sources"]["sched"].update(status="unavailable", phase="not_started",
                                                error=manifest.get("error") or "Measurement not started")
        if sampling_enabled and server and server.poll() is None and measurement_start:
            try:
                sample()
            except Exception as exc:
                manifest["final_sample_error"] = str(exc)
        # A live session keeps the server and reads only this window.
        try:
            if not live:
                stop_server(server)
            elif server and manifest["status"] == "completed":
                ack = switch(live["socket"], cfg["policy"])
                if ack["version"] != manifest["live_policy"]["version"]:
                    raise RuntimeError("Policy changed during measurement")
        except Exception as exc:
            manifest.update(status="failed",error="Server cleanup failed: "+str(exc))
        if log:
            log.close()
        for filename in ("kv_transfers.jsonl", "kv_cpu_occupancy.jsonl", "kv_block_events.jsonl"):
            source = trace_dir / filename
            if source.exists() and (not live or filename in offsets):
                try:
                    with source.open("rb") as stream:
                        stream.seek(offsets.get(filename, 0))
                        for line in stream:
                            if line.strip():
                                append_json(out / filename, dict(json.loads(line), run_id=out.name))
                except (OSError,ValueError) as exc:
                    manifest["normalization_error"]=str(exc)
                    manifest["status"]="failed"
        manifest["recorded_requests"] = len(records)
        if manifest.get("status") == "running":
            manifest["status"] = "interrupted" if stop.is_set() else "failed"
            manifest.setdefault("error", "Experiment interrupted" if stop.is_set() else "Experiment exited unexpectedly")
        manifest["finished_at_utc"] = utc_now()
        manifest["phase"] = "analyzing"
        try:
            # Reports need the final outcome. Publish it only after all artifacts exist.
            write_json(out / "manifest.json", dict(manifest, status="running", phase="analyzing", finished_at_utc=None))
            analyze(out, manifest=dict(manifest, phase="finished"))
        except Exception as exc:
            manifest.update(
                status="failed",
                phase="finished",
                finished_at_utc=manifest.get("finished_at_utc") or utc_now(),
                error=f"Analysis failed: {exc}",
            )
        except BaseException as exc:
            manifest.update(
                status="interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) or stop.is_set() else "failed",
                phase="finished",
                finished_at_utc=manifest.get("finished_at_utc") or utc_now(),
                error=f"Analysis interrupted: {exc}" if str(exc) else "Analysis interrupted",
            )
            raise
        finally:
            manifest["phase"] = "finished"
            if manifest.get("status") == "running":
                manifest["status"] = "failed"
                manifest.setdefault("error", "Analysis did not finish")
            manifest["finished_at_utc"] = manifest.get("finished_at_utc") or utc_now()
            try:
                write_json(out / "manifest.json", manifest)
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
