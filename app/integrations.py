"""Validated append-only batch ingestion; immutable batches make retries idempotent."""
from bisect import bisect_left
import copy
from functools import lru_cache
import fcntl
import hashlib
import json
import math
import re
from pathlib import Path
import threading
from contracts.platform import EbpfBatch, CacheBatch, StrategyRequest, StrategyAdvice, DecisionRecord
from contracts.monitoring import MonitoringProfile
from contracts.schema import utc_now

_lock = threading.RLock()
MODELS = {"ebpf": EbpfBatch, "cache": CacheBatch}


def contracts():
    from app.optimization import Options
    from collector.ebpf.probe_registry import PROFILES
    from contracts.platform import WindowStrategyRequest
    return {
        "interface_version": "1.0",
        "endpoints": {
            "strategies": "GET /api/v1/strategies",
            "recommendation": "POST /api/v1/strategies/evaluate",
            "ebpf": "POST /api/v1/runs/{run_id}/telemetry/ebpf",
            "cache": "POST /api/v1/runs/{run_id}/telemetry/cache",
            "summary": "GET /api/v1/runs/{run_id}/telemetry",
            "batch": "GET /api/v1/runs/{run_id}/telemetry/{source}/batches/{batch_id}",
            "reanalyze": "POST /api/v1/runs/{run_id}/analyze",
            "run_decision": "GET /api/v1/runs/{run_id}/decision",
            "comparison_decision": "GET /api/v1/comparisons/{comparison_id}/decision",
            "window_recommendation": "POST /api/v1/strategies/evaluate-window",
            "optimizations": "GET /api/v1/optimizations",
            "start_optimization": "POST /api/v1/optimizations",
            "optimization": "GET /api/v1/optimizations/{task}",
            "optimization_control": "POST /api/v1/optimizations/{task}/{action}",
            "optimization_report": "GET /api/v1/optimizations/{task}/report-view",
            "optimization_file": "GET /api/v1/optimizations/{task}/files/{filename}",
            "recommendation_detail": "GET /api/v1/recommendations/{recommendation_id}",
            "monitoring_strategies": "GET /api/v1/monitoring/strategies",
        },
        "ebpf": {"probe_set": {"enum": list(PROFILES), "default": "full"}},
        "guide_url": "/api/v1/interfaces/guide",
        "example_urls": {name: "/api/v1/interfaces/examples/" + name for name in ("ebpf", "cache", "strategy-request", "strategy-response")},
        "schemas": {name: model.model_json_schema() for name, model in
                    (("strategy_request", StrategyRequest), ("ebpf_batch", EbpfBatch), ("cache_batch", CacheBatch),
                     ("strategy_advice", StrategyAdvice), ("monitoring_profile", MonitoringProfile),
                     ("decision_record", DecisionRecord), ("window_strategy_request", WindowStrategyRequest),
                     ("optimization_options", Options))},
        "rules": [
            "一个 batch_id 在同一 run/source 下不可变；同内容重试不重复计数，不同内容返回 409。",
            "事件时钟为 monotonic ns，UTC = clock.wall_ns + timestamp_ns - clock.monotonic_ns。",
            "统计按 collector_id、scope、target_tids/comm 分组，范围不同不混合。",
            "null 表示未知，实测零值保留；synthetic=true 不进入真实观测统计。",
            "接收数据不代表自动启动内核采集器，历史数据也不代表当前正在采集。",
        ],
    }


def capabilities():
    from app.collectors import capability
    cap = capability()
    mode = "本机受管采集入口" if cap.get("access_mode") == "systemd" else "直接采集"
    message = f"{mode}已就绪，选择 ebpf 后将在预热结束时挂载探针。" if cap["can_attempt"] else "采集未就绪，" + str(cap["reason"])
    if cap.get("protocol_version") == 1:
        message += " 旧版服务仅支持全量采集。按需选择探针前请更新服务。"
    if cap.get("busy"):
        message = "本机受管采集服务正在使用中。"
    return {"interface_version":"1.0","cache":{"ingest_ready":True,"source":"vLLM/cache module"},
            "ebpf":dict(cap,ingest_ready=True,automatic_start="when_requested_and_capable",
                        status="busy" if cap.get("busy") else "ready_to_attempt" if cap["can_attempt"] else "unavailable",
                        message=message),
            "trace_profiles":["off","sampling","ebpf"],"contracts_url":"/api/v1/interfaces","docs_url":"/docs"}


def _folder(run_dir, source):
    root = Path(run_dir).resolve()
    folder = root / "telemetry" / source
    if source not in MODELS or not folder.resolve().is_relative_to(root):
        raise ValueError("Invalid telemetry path")
    return folder


def _interval(payload):
    key = (payload.get("collector_id"), payload.get("scope"), tuple(payload.get("target_tids") or ()),
           payload.get("target_comm"), payload.get("synthetic"))
    offset = payload["clock"]["wall_ns"] - payload["clock"]["monotonic_ns"]
    return key, (offset + payload["window_start_ns"], offset + payload["window_end_ns"])


def _lock_token(folder):
    try:
        return (folder / ".ingest.lock").read_text(encoding="ascii").strip()
    except OSError:
        return ""


def _bump_lock_token(lease):
    lease.seek(0)
    raw = lease.read().strip()
    try:
        gen = int(raw) + 1
    except ValueError:
        gen = 1
    lease.seek(0)
    lease.truncate()
    lease.write(str(gen))
    lease.flush()
    return str(gen)


def _version(folder, lock_token=None):
    stat = folder.stat()
    token = _lock_token(folder) if lock_token is None else lock_token
    return stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, token


def _files_signature(folder):
    if not folder.is_dir():
        return None
    entries = []
    for path in sorted(folder.glob("*.json")):
        try:
            st = path.stat()
        except OSError:
            continue
        entries.append((path.name, st.st_ino, st.st_mtime_ns, st.st_size))
    return _lock_token(folder), tuple(entries)


@lru_cache(maxsize=16)
def _index(folder):
    # Only immutable batch metadata is retained, never raw events.
    return {"version": None, "windows": {}}


@lru_cache(maxsize=32)
def _summary_cache(run_root):
    return {"lock": threading.Lock(), "version": None, "summary": None}


def _windows(folder):
    index = _index(folder)
    version = _version(folder)
    if version != index["version"]:
        windows = {}
        for receipt in _iter_receipts(folder):
            payload = receipt["payload"]
            if payload.get("status") == "ok":
                key, interval = _interval(payload)
                windows.setdefault(key, []).append(interval)
        for spans in windows.values():
            spans.sort()
        index.update(version=version, windows=windows)
    return index


def accept(run_dir, source, packet):
    if Path(run_dir).name != packet.run_id:
        raise ValueError("Body run_id does not match URL run_id")
    payload = packet.model_dump()
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False)
    digest = hashlib.sha256(serialized.encode()).hexdigest()
    folder = _folder(run_dir, source)
    folder.mkdir(parents=True, exist_ok=True)
    # The managed runner and the web uploader can be separate processes.
    with _lock, (folder / ".ingest.lock").open("a+", encoding="ascii") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        target = folder / (packet.batch_id + ".json")
        if target.exists():
            receipt = json.loads(target.read_text(encoding="utf-8"))
            if receipt["sha256"] != digest:
                raise FileExistsError("batch_id already exists with different content")
            return {key: receipt[key] for key in ("batch_id", "received_at_utc", "event_count")} | {"duplicate": True}
        if packet.status == "ok":
            index = _windows(folder)
            key, interval = _interval(payload)
            spans = index["windows"].setdefault(key, [])
            pos = bisect_left(spans, interval)
            if ((pos and spans[pos - 1][1] > interval[0]) or
                    (pos < len(spans) and spans[pos][0] < interval[1])):
                raise FileExistsError("Observation windows overlap for the same collector and scope")
        received_at = utc_now()
        event_count = len(packet.events)
        header = json.dumps({
            "batch_id": packet.batch_id,
            "received_at_utc": received_at,
            "event_count": event_count,
            "sha256": digest,
        }, ensure_ascii=False, allow_nan=False)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(header[:-1] + ', "payload": ' + serialized + "}", encoding="utf-8")
        temporary.replace(target)
        token = _bump_lock_token(lease)
        if packet.status == "ok":
            spans.insert(pos, interval)
            index["version"] = _version(folder, lock_token=token)
        return {"batch_id": packet.batch_id, "received_at_utc": received_at,
                "event_count": event_count, "duplicate": False}


def _iter_receipts(folder):
    if not folder.is_dir():
        return
    for path in sorted(folder.glob("*.json")):
        try:
            receipt = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(receipt, dict) and isinstance(receipt.get("payload"), dict):
            yield receipt


def read_batches(run_dir, source):
    folder = _folder(run_dir, source)
    with _lock:
        paths = sorted(folder.glob("*.json")) if folder.is_dir() else []
    batches = []
    for path in paths:
        try:
            receipt = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(receipt, dict) and isinstance(receipt.get("payload"), dict):
            batches.append(receipt)
    return batches


def summarize(run_dir):
    root = Path(run_dir).resolve()
    folders = {source: _folder(root, source) for source in MODELS}
    cache = _summary_cache(root)
    with cache["lock"]:
        version = tuple(_files_signature(folders[source]) for source in MODELS)
        if cache["version"] == version and cache["summary"] is not None:
            return copy.deepcopy(cache["summary"])
    result = {"interface_version": "1.0", "run_id": Path(run_dir).name, "sources": {}}
    revisions = []
    for source in MODELS:
        real = []
        synthetic = event_count = 0
        groups = {}
        for receipt in _iter_receipts(folders[source]):
            packet = receipt["payload"]
            if packet.get("synthetic"):
                synthetic += 1
                continue
            revisions.append((source, receipt.get("batch_id"), receipt.get("sha256")))
            real.append((receipt.get("received_at_utc"), packet.get("status"), packet.get("error")))
            events = packet.get("events") or []
            event_count += len(events)
            identity = (packet.get("collector_id"), packet.get("scope"), tuple(sorted(packet.get("target_tids") or [])), packet.get("target_comm"))
            group = groups.setdefault(identity, {"collector_id": identity[0], "scope": identity[1],
                "target_tids": list(identity[2]), "target_comm": identity[3], "event_count": 0,
                "metrics": {}, "dropped_events": 0, "loss_known": True})
            loss = packet.get("dropped_events")
            group["loss_known"] &= loss is not None
            if loss is not None:
                group["dropped_events"] += loss
            for event in events:
                if not isinstance(event, dict):
                    continue
                group["event_count"] += 1
                name = event.get("metric") if source == "ebpf" else ":".join(str(event.get(key) or "-") for key in ("metric", "tier", "direction", "status"))
                metric = group["metrics"].setdefault(name, {"count": 0, "durations_ns": [], "bytes": 0, "bytes_known": True})
                metric["count"] += 1
                duration = event.get("value") if source == "ebpf" else event.get("elapsed_ns")
                if duration is not None:
                    metric["durations_ns"].append(duration)
                byte_count = event.get("bytes")
                if byte_count is None:
                    metric["bytes_known"] = False
                else:
                    metric["bytes"] += byte_count
        for group in groups.values():
            if not group.pop("loss_known"):
                group["dropped_events"] = None
            for metric in group["metrics"].values():
                values = sorted(metric.pop("durations_ns"))
                metric["p95_us"] = values[max(0, math.ceil(len(values) * .95)-1)] / 1000 if values else None
                metric["total_duration_ns"] = sum(values) if values else None
                if not metric.pop("bytes_known"):
                    metric["bytes"] = None
        collector_statuses = sorted({status for _, status, _ in real if status is not None})
        errors = [error for _, _, error in real if error]
        group_list = list(groups.values())
        no_dropped = bool(group_list) and all(g.get("dropped_events") == 0 for g in group_list)
        live_verified = bool(
            real
            and synthetic == 0
            and event_count > 0
            and no_dropped
            and not errors
            and collector_statuses == ["ok"]
            and all(status == "ok" for _, status, _ in real)
        )
        result["sources"][source] = {
            "status": "received" if real else "unavailable", "batch_count": len(real),
            "synthetic_batch_count": synthetic, "event_count": event_count,
            "last_received_at_utc": max((stamp for stamp, _, _ in real if stamp is not None), default=None),
            "collector_statuses": collector_statuses,
            "errors": errors,
            "groups": group_list, "live_collection_verified": live_verified,
        }
    result["revision"] = hashlib.sha256(json.dumps(revisions, sort_keys=True).encode()).hexdigest()
    with cache["lock"]:
        # Only store if folder did not mutate while summarizing.
        if tuple(_files_signature(folders[source]) for source in MODELS) == version:
            cache["version"] = version
            cache["summary"] = copy.deepcopy(result)
    return result


def read_batch(run_dir, source, batch_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", batch_id):
        raise ValueError("Invalid batch_id")
    path = _folder(run_dir, source) / (batch_id + ".json")
    if path.is_symlink():
        raise ValueError("Invalid batch path")
    return json.loads(path.read_text())
