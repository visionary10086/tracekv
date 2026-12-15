"""Build an isolated, contiguous measurement window from server-owned telemetry."""
import json
import time

from app.recommendations import register
from app.timeline import records, stamp
from contracts.monitoring import MonitoringProfile
from contracts.platform import StrategyConfig
from policy.block_reuse import summarize
from policy.monitoring import collect_metrics, epoch
from policy.window_advice import choose, request_reuse


class WindowUnavailable(ValueError):
    """No contiguous evidence at the end of the measurement."""


def analyze_window(jobs, monitor, request):
    """Pure replay for the preview endpoint and the multi-policy controller."""
    run_id = request.run_id or monitor.run_id
    folder = jobs.resolve(run_id) if request.run_id else None

    def rows(name):
        if folder:
            for row in records(folder / name):
                if isinstance(row, dict) and row.get("run_id") == run_id and not row.get("synthetic"):
                    yield row

    if folder:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("实验 manifest 格式异常。")
        config = manifest.get("config")
        if not isinstance(config, dict):
            raise ValueError("实验配置缺失或格式异常。")
        if manifest.get("run_id") != run_id or manifest.get("status") != "completed":
            raise ValueError("请选择已完成的实验。")
        model_path = config.get("model_path") or ""
        if not isinstance(model_path, str):
            raise ValueError("实验模型路径格式异常。")
        if config.get("backend", "vllm") != "vllm" or model_path.lower().endswith(".gguf"):
            raise ValueError("此试算仅支持 vLLM 缓存策略。")
        current = StrategyConfig(**{k: config[k] for k in StrategyConfig.model_fields if k in config})
        start = epoch(manifest.get("measurement_started_at_utc"))
        end = epoch(manifest.get("measurement_finished_at_utc"))
        if start is None or end is None or end <= start:
            raise WindowUnavailable("缺少正式测量区间，请选择带采样的已完成实验。")
        samples = rows("snapshots.jsonl")
    else:
        current = request.current_config
        config = dict(current.model_dump(), sample_interval_ms=monitor.interval * 1000)
        manifest = {"run_id": run_id, "config": config}
        start, end = 0, time.time()
        samples = monitor.get_history()

    start = max(start, end - request.window_seconds)
    raw_interval_ms = config.get("sample_interval_ms", 1000)
    if isinstance(raw_interval_ms, bool) or not isinstance(raw_interval_ms, (int, float)) or raw_interval_ms <= 0:
        raise ValueError("实验采样间隔无效。")
    gap = 3 * max(.25, raw_interval_ms / 1000)
    window = []
    last = None
    for sample in samples:
        ts = epoch(sample.get("timestamp"))
        if (ts is None or not start <= ts <= end or sample.get("synthetic")
                or sample.get("run_id") != run_id or (last is not None and ts <= last)):
            continue
        if last is not None and ts - last > gap:
            window.clear()
            start = ts
        window.append(sample)
        last = ts
    if not window or end - last > gap:
        raise WindowUnavailable("窗口末尾没有有效采样，请检查采集状态或选择有采样的实验。")
    start = max(start, epoch(window[0]["timestamp"]))
    scoped = dict(manifest, measurement_started_at_utc=stamp(start), measurement_finished_at_utc=stamp(end))
    profile = MonitoringProfile.model_validate(config.get("monitoring_profile") or {})
    requests = [row for row in rows("requests.jsonl")
                if start <= (epoch(row.get("started_at_utc")) or 0) <= end]
    metrics, quality = collect_metrics(scoped, window, rows("kv_transfers.jsonl"),
                                       rows("kv_cpu_occupancy.jsonl"), requests, profile)
    reuse = {"status": "insufficient_data", "preferred": {}}
    end_ns = manifest.get("measurement_end_ns")
    start_ns = manifest.get("measurement_start_ns")
    if (folder and current.cpu_kv_blocks
            and isinstance(start_ns, int) and not isinstance(start_ns, bool)
            and isinstance(end_ns, int) and not isinstance(end_ns, bool)
            and end_ns > start_ns):
        left = max(start_ns, end_ns - round((end - start) * 1e9))
        reuse = summarize(folder / "kv_block_events.jsonl", left, end_ns, current.cpu_kv_blocks,
                          run_id=run_id)
    evidence = {
        "source": "run" if folder else "live", "run_id": run_id,
        "window_seconds": request.window_seconds, "start": stamp(start), "end": stamp(end),
        "samples": len(window), "current_config": current.model_dump(),
        "metrics": metrics, "quality": quality, "thresholds": profile.thresholds.model_dump(),
        "block_reuse": reuse, "case_reuse": request_reuse(requests, start, end),
    }
    advice = choose(current.model_dump(), evidence, profile.thresholds, request.candidate_cpu_kv_blocks)
    return advice, window[-1]


def recommend(jobs, monitor, request):
    advice, snapshot = analyze_window(jobs, monitor, request)
    return register(jobs, advice, snapshot, advice["evidence"]["current_config"])
