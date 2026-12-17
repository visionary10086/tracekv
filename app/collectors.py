"""Managed eBPF telemetry for one inference experiment."""
import json
import os
from pathlib import Path
import shutil
import threading
import time

from app.runtime import identity
from collector.ebpf.probe_registry import PROFILES
from collector.quality import reconcile


def capability():
    binary = shutil.which("bpftrace")
    permitted = os.geteuid() == 0
    if not permitted:
        try:
            cap = next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines() if line.startswith("CapEff:"))
            bits = int(cap, 16)
            permitted |= bool(bits & (1 << 21)) or bool(bits & (1 << 38) and bits & (1 << 39))
        except (OSError, StopIteration, ValueError):
            pass
    mode = "direct" if permitted and binary else None
    reason = None
    missing = []
    suggested = None
    details = {"probe_sets": list(PROFILES) if mode == "direct" else [], "busy": None}
    if not binary:
        missing.append("bpftrace_binary")
        reason = "bpftrace is not installed"
        suggested = "sudo apt-get update && sudo apt-get install -y bpftrace"
    elif not permitted:
        from collector.managed import check_service
        try:
            details = check_service()
            mode = "systemd"
            if not details["probe_sets"]:
                reason = "没有可用的内核探针组合"
                missing.append("tracepoints")
        except OSError as exc:
            missing.append("tracekv-ebpf.socket")
            reason = f"TraceKV 受管采集入口不可用，{exc}"
            suggested = "sudo sh collector/ebpf/install.sh"
    return {**details, "bpftrace_found": bool(binary), "privilege_available": permitted or mode == "systemd",
            "access_mode": mode, "can_attempt": mode is not None and not missing, "reason": reason,
            "attachment_verified": False,
            "missing_capabilities": missing,
            "suggested_command": suggested,
            "fallback_profile": "sampling"}


def require_profile(caps, profile):
    if not caps["can_attempt"]:
        raise RuntimeError(str(caps["reason"]))
    if profile not in caps.get("probe_sets", PROFILES):
        if caps.get("protocol_version") == 1:
            raise RuntimeError("当前采集服务仅支持 full，更新请执行 sudo sh collector/ebpf/install.sh")
        missing = caps.get("missing_tracepoints", {}).get(profile, [])
        raise RuntimeError(f"探针组合 {profile} 不可用，缺少 " + ", ".join(missing))
    if caps.get("busy"):
        raise RuntimeError("BUSY 另一采集会话正在运行")


def tree_tids(root_pid):
    children = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_bytes().rsplit(b")", 1)[1].split()
            children.setdefault(int(fields[1]), []).append(int(entry.name))
        except (OSError, ValueError, IndexError):
            pass
    pending, seen = [root_pid], set()
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        pending.extend(children.get(pid, []))
    tids = set()
    for pid in seen:
        try:
            tids.update(int(p.name) for p in Path(f"/proc/{pid}/task").iterdir())
        except OSError:
            pass
    return sorted(tids)


class SchedulerSession:
    FULL_PROBES = PROFILES["full"]

    def __init__(self, out, server_pid, script_path=None, *, profile="full", expected_identity=None):
        self.out = Path(out)
        self.server_pid = server_pid
        self.expected_identity = expected_identity
        self.progress = {}
        self.quality = None
        self.finished = False
        self.cancelled = False
        self.protocol_version = None
        self.digest = None
        self.access_mode = None
        self.tids = tree_tids(server_pid)
        self.script_path = Path(script_path) if script_path else None
        self.probe_set = "custom" if script_path else profile
        self.stop_event = threading.Event()
        self.ready_event = threading.Event()
        self.thread = None
        self.result = None
        self.published_events = None
        self.error = None

    def start(self):
        if self.thread is not None or self.finished:
            raise RuntimeError("Collector session cannot be reused")
        caps = capability()
        require_profile(caps, "full" if self.script_path else self.probe_set)
        self.access_mode = caps.get("access_mode", "direct")
        self.protocol_version = caps.get("protocol_version")
        if self.access_mode == "systemd" and self.script_path:
            raise ValueError("The managed collector only accepts the installed TraceKV probe")
        leader = identity(self.server_pid)
        if self.expected_identity and self.expected_identity != leader:
            raise RuntimeError("Inference launcher changed before probe attachment")
        if self.access_mode == "systemd" and not leader:
            raise RuntimeError("Cannot confirm inference launcher identity")
        if not self.script_path:
            from collector.managed import probe_digest
            self.digest = probe_digest()
        if not self.tids:
            raise RuntimeError("No verified inference process-tree threads found")
        def run():
            from collector import cpu_scheduler
            chosen_script = self.script_path or cpu_scheduler._TELEMETRY_FULL_PATH
            if not chosen_script.is_file():
                self.error = f"Required eBPF probe script is missing: {chosen_script}"
                return
            kwargs = {
                "duration_seconds": None,
                "stop_event": self.stop_event,
                "ready_event": self.ready_event,
                "target_pids": self.tids,
                "target_only_output": True,
                "script_path": chosen_script,
                "profile": "full" if self.script_path else self.probe_set,
                "session_leader": self.server_pid if self.expected_identity and not self.script_path else None,
                "progress": self.progress,
            }
            try:
                path = self.out / "sched_events.jsonl"
                if self.access_mode == "systemd":
                    from collector.managed import collect
                    self.result = collect(self.out.name, path, self.server_pid, self.tids,
                                          self.ready_event, self.stop_event, version=self.protocol_version,
                                          profile=self.probe_set, start_ticks=leader["start_ticks"], progress=self.progress)
                else:
                    self.result = cpu_scheduler.run_collector(self.out.name, path, **kwargs)
                self.error = self.error or self.result.error
                if not self.stop_event.is_set() and not self.error:
                    self.error = "Collector exited before the experiment requested shutdown"
            except Exception as exc:
                self.error = self.error or str(exc) or type(exc).__name__
        self.thread = threading.Thread(target=run, daemon=True, name="tracekv-scheduler")
        self.thread.start()
        return self

    def wait_ready(self, cancel, timeout=30):
        deadline = time.monotonic() + timeout
        while not self.ready_event.wait(timeout=.1):
            if self.error or not self.thread.is_alive():
                raise RuntimeError(self.error or "eBPF collector exited before attaching")
            if cancel.is_set():
                raise RuntimeError("Experiment cancelled")
            if time.monotonic() >= deadline:
                self.error = "eBPF probe attachment timed out"
                self.stop_event.set()
                raise TimeoutError(self.error)
        if self.error:
            raise RuntimeError(self.error)

    def stop(self, *, cancelled=False, start_ns=None, end_ns=None):
        if self.finished:
            return self.state()
        self.cancelled = cancelled
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=16)
            if self.thread.is_alive():
                self.error = "Collector did not terminate within its shutdown deadline"
        summary = {}
        if self.result and not self.thread.is_alive():
            self.tids = sorted(set(self.tids) | set(self.result.target_tids or []))
            from collector.cpu_scheduler import stats_to_dict
            summary = stats_to_dict(self.result)
            if not self.script_path:
                self.quality = reconcile(self.result.stats, self.probe_set)
                if self.access_mode == "systemd":
                    summary.pop("system_baseline", None)
                summary.update(probe_set=self.probe_set, probes=list(PROFILES[self.probe_set]),
                               measurement_start_ns=start_ns, measurement_end_ns=end_ns,
                               selection_semantics="Inference session threads tracked at event time",
                               dropped_events_count=self.quality["dropped_events"],
                               loss_reconciliation_available=self.quality["dropped_events"] is not None)
            try:
                self.publish(summary)
            except Exception as exc:
                self.error = self.error or f"Cannot publish telemetry: {exc}"
        self.finished = True
        summary.update(collector=self.state(), quality=self.quality, error=self.error)
        (self.out / "sched_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        return self.state()

    def state(self):
        progress = self.progress.copy()
        count = self.published_events if self.published_events is not None else progress.get("target_events", 0)
        if self.cancelled:
            phase = "cancelled"
        elif self.error:
            phase = "failed"
        elif self.finished:
            phase = "completed"
        elif self.stop_event.is_set():
            phase = "stopping"
        elif not self.ready_event.is_set():
            phase = "attaching"
        else:
            phase = "running" if count else "verifying"
        status = {"completed": "ok", "failed": "failed", "cancelled": "failed",
                  "running": "running"}.get(phase, "starting")
        return {"status": status, "phase": phase, "protocol_version": self.protocol_version,
                "probe_digest": self.digest, "header_received": self.ready_event.is_set(),
                "target_observed": bool(count), "progress": progress, "quality": self.quality,
                "error": self.error, "event_count": count, "scope": "target_threads",
                "probe_set": self.probe_set, "access_mode": self.access_mode,
                "probes": list(PROFILES.get(self.probe_set, ())),
                "target_tids": self.tids, "target_tracking": "dynamic_session" if self.expected_identity else "process_tree",
                "dropped_events": self.quality["dropped_events"] if self.quality else None}

    def publish(self, summary):
        from app.integrations import accept
        from contracts.platform import EbpfBatch
        anchor = {"wall_ns": summary["start_wall_ns"], "monotonic_ns": summary["start_monotonic_ns"]}
        start = summary.get("measurement_start_ns") or anchor["monotonic_ns"]
        end = summary.get("measurement_end_ns") or summary.get("end_monotonic_ns") or time.monotonic_ns()
        events = []
        path = self.out / "sched_events.jsonl"
        if path.exists():
            with path.open(encoding="utf-8") as source:
                for line in source:
                    try:
                        raw = json.loads(line)
                        if raw.get("is_target") and start <= raw["timestamp_ns"] < end:
                            events.append({key: raw[key] for key in ("metric", "timestamp_ns", "tid", "pid", "comm", "cpu", "request_id", "value", "unit", "ret") if raw.get(key) is not None})
                    except (ValueError, KeyError):
                        continue
        self.published_events = len(events)
        if self.cancelled:
            self.error = self.error or "Experiment cancelled"
        if not events and self.probe_set == "memory" and not self.error:
            # A quiet memory probe alone cannot distinguish inactivity from missing evidence.
            self.error = "No target memory activity observed; use full to verify scheduling activity"
        if not events and not self.error:
            self.error = "No eBPF events observed for target threads"
        if self.error:
            # Keep partial events in the raw file. Failed batches may not contain observations.
            events = []
        # Disjoint event-time windows avoid overlapping batches for one collector.
        events.sort(key=lambda row: row["timestamp_ns"])
        chunks, chunk = [], []
        for event in events:
            if len(chunk) >= 1500 and event["timestamp_ns"] != chunk[-1]["timestamp_ns"]:
                chunks.append(chunk)
                chunk = []
            chunk.append(event)
        if chunk or not chunks:
            chunks.append(chunk)
        if any(len(rows)>2000 for rows in chunks):
            raise RuntimeError("More than 2000 events share a timestamp; raw events retained, batch publication refused")
        left = start
        dropped_total = summary.get("dropped_events_count")
        for index, rows in enumerate(chunks):
            right = chunks[index+1][0]["timestamp_ns"] if index+1 < len(chunks) else max(end, left+1)
            packet = EbpfBatch(run_id=self.out.name, batch_id=f"managed-{index:06d}",
                collector_id="managed-custom-v1" if self.script_path else "managed-full-telemetry-v1",
                clock=anchor, scope="target_threads",
                target_tids=self.tids if len(self.tids) <= 4096 else sorted({e["tid"] for e in rows}) or [self.server_pid],
                window_start_ns=left, window_end_ns=right,
                dropped_events=dropped_total if index == 0 else (0 if dropped_total is not None else None),
                status="failed" if self.error else "ok", error=self.error[:2000] if self.error else None, events=rows)
            accept(self.out, "ebpf", packet)
            left = right
