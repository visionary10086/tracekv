"""Bounded read caches for dashboard data. Never used for evidence verification."""
from collections import deque
from functools import lru_cache
import json
import os
from threading import Lock


@lru_cache(maxsize=4096)
def _metadata(path):
    return {"lock": Lock(), "revision": None}


def metadata(path):
    """Read a display-only manifest or summary. Callers never mutate nested values."""
    # Stat before touching the LRU so missing files never pollute cached slots,
    # and cache hits cost a single stat() syscall instead of open+fstat+close.
    s = path.stat()
    stat_rev = (s.st_dev, s.st_ino, s.st_mtime_ns, s.st_ctime_ns, s.st_size)
    state = _metadata(path)
    with state["lock"]:
        if state["revision"] != stat_rev:
            with path.open("rb") as handle:
                fs = os.fstat(handle.fileno())
                revision = (fs.st_dev, fs.st_ino, fs.st_mtime_ns, fs.st_ctime_ns, fs.st_size)
                if state["revision"] != revision:
                    state.update(obj=json.loads(handle.read().decode("utf-8")), revision=revision)
        obj = state["obj"]
    return obj.copy() if isinstance(obj, dict) else obj


def _pick(obj, keys):
    return {key: obj[key] for key in keys if key in obj}


def compact_samples(samples):
    """Keep only chart fields for older points, plus one full sample for KPIs."""
    if not samples:
        return []
    points = []
    for row in samples[-80:-1]:
        sys = row.get("system") or {}
        kv = row.get("kv") or row.get("vllm") or {}
        point = _pick(row, ("timestamp", "cpu_percent", "gpu_cache_usage_perc", "num_preemptions"))
        point.update(system={
            "cpu": _pick(sys.get("cpu") or {}, ("utilization_pct",)),
            "memory": _pick(sys.get("memory") or {}, ("mem_used_pct", "used_pct", "mem_used_mb", "used_mb")),
            "target_process": _pick(sys.get("target_process") or row.get("process") or {}, ("rss_mb",)),
        }, gpu=_pick(row.get("gpu") or {}, ("memory_used_pct", "utilization_pct")),
           kv=_pick(kv, ("usage_ratio", "gpu_cache_usage_perc", "num_preemptions")),
           host=_pick(row.get("host") or {}, ("cpu_percent", "mem_used_mb")))
        point["kv"]["counter_deltas"] = _pick(kv.get("counter_deltas") or {}, ("num_preemptions_delta",))
        points.append(point)
    return points + [samples[-1]]


@lru_cache(maxsize=8)
def _tail(path):
    return {"lock": Lock(), "points": deque(maxlen=180), "offset": 0, "revision": None}


def recent_snapshots(path):
    """Read only appended complete lines, including after a partial write or rotation."""
    state = _tail(path)
    with state["lock"]:
        try:
            handle = path.open("rb")
        except FileNotFoundError:
            state.update(offset=0, revision=None)
            state["points"].clear()
            return []
        with handle:
            s = os.fstat(handle.fileno())
            revision = (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
            prev = state["revision"]
            if prev == revision:
                return list(state["points"])
            if not prev or prev[:2] != revision[:2] or s.st_size <= prev[2]:
                state["points"].clear()
                state["offset"] = 0
            handle.seek(state["offset"])
            if not state["offset"] and s.st_size > 65536:
                # Cold start on an existing run. Start at a complete line near EOF.
                pos, count = s.st_size, 0
                while pos and count < 182:
                    end = pos
                    pos = max(0, pos - 65536)
                    handle.seek(pos)
                    count += handle.read(end - pos).count(b"\n")
                handle.seek(pos)
                if pos:
                    handle.readline()
            while handle.tell() < s.st_size:
                start = handle.tell()
                line = handle.readline(s.st_size - start)
                if not line.endswith(b"\n"):
                    break
                state["offset"] = handle.tell()
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and not row.get("_invalid_line"):
                    state["points"].append(row)
            state["revision"] = revision
            return list(state["points"])


def overview(runs, comps, opts):
    results = []
    for run in runs:
        item = _pick(run, ("run_id", "status", "phase", "optimization_id", "comparison_id", "recorded_requests"))
        item["config"] = _pick(run.get("config") or {}, ("backend", "model_path", "gpu_policy", "policy", "requests"))
        if run.get("status") == "running":
            item["sources"] = run.get("sources", {})
        results.append(item)
    comp_items = []
    for c in comps:
        if c.get("status") == "running":
            comp_items.append(c)
        elif len(comp_items) < 20:
            comp_items.append(_pick(c, ("comparison_id", "status", "phase", "created_at_utc", "finished_at_utc")))
    return {"runs": results, "optimizations": opts, "comparisons": comp_items}
