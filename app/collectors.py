"""Managed eBPF telemetry for one inference experiment."""
import json
import os
from pathlib import Path
import shutil
import threading
import time


def capability():
    binary = shutil.which("bpftrace")
    permitted = os.geteuid() == 0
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
    if not binary:
        missing.append("bpftrace_binary")
        reason = "bpftrace is not installed"
        suggested = "sudo apt-get update && sudo apt-get install -y bpftrace"
    elif not permitted:
        from collector.managed import check_service
        try:
            check_service()
            mode = "systemd"
        except OSError as exc:
            missing.append("tracekv-ebpf.socket")
            reason = f"TraceKV 受管采集入口不可用，{exc}"
            suggested = "sudo sh collector/ebpf/install.sh"
    return {"bpftrace_found": bool(binary), "privilege_available": permitted or mode == "systemd",
            "access_mode": mode, "can_attempt": mode is not None, "reason": reason,
            "attachment_verified": False,
            "missing_capabilities": missing,
            "suggested_command": suggested,
            "fallback_profile": "sampling"}


def tree_tids(root_pid):
    children = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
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
    FULL_PROBES = ("scheduler", "cpu_runtime", "page_fault", "reclaim", "compaction", "futex")

    def __init__(self, out, server_pid, script_path=None):
        self.out = Path(out)
        self.server_pid = server_pid
        self.access_mode = None
        self.tids = tree_tids(server_pid)
        self.script_path = Path(script_path) if script_path else None
        self.probe_set = "custom" if script_path else "full"
        self.stop_event = threading.Event()
        self.ready_event = threading.Event()
        self.thread = None
        self.result = None
        self.published_events = None
        self.error = None
        self.anchor = {"wall_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns()}

    def start(self):
        caps = capability()
        if not caps["can_attempt"]:
            raise RuntimeError(caps["reason"])
        self.access_mode = caps.get("access_mode", "direct")
        if self.access_mode == "systemd" and self.script_path:
            raise ValueError("The managed collector only accepts the installed TraceKV probe")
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
            }
            try:
                path = self.out / "sched_events.jsonl"
                if self.access_mode == "systemd":
                    from collector.managed import collect
                    self.result = collect(self.out.name, path, self.server_pid, self.tids,
                                          self.ready_event, self.stop_event)
                else:
                    self.result = cpu_scheduler.run_collector(self.out.name, path, **kwargs)
                self.error = self.result.error
                if not self.stop_event.is_set() and not self.error:
                    self.error = "Collector exited before the experiment requested shutdown"
            except Exception as exc:
                self.error = str(exc)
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
                raise TimeoutError("eBPF probe attachment timed out")

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=16)
            if self.thread.is_alive():
                self.error = "Collector did not terminate within its shutdown deadline"
        if self.result:
            self.tids = sorted(set(self.tids) | set(self.result.target_tids or []))
            from collector.cpu_scheduler import stats_to_dict
            summary = stats_to_dict(self.result)
            (self.out / "sched_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
            self.publish(summary)
        return self.state()

    def state(self):
        count = self.published_events
        return {"status": "failed" if self.error else ("ok" if self.result else "starting"),
                "error": self.error, "event_count": count, "scope": "target_threads",
                "probe_set": self.probe_set, "access_mode": self.access_mode,
                "probes": list(self.FULL_PROBES) if self.probe_set == "full" else [],
                "target_tids": self.tids, "target_tracking": "process-tree TID snapshot at collector start",
                "dropped_events": self.result.stats.dropped_events_count if self.result and self.result.stats.kernel_matched_count is not None else None}

    def publish(self, summary):
        from app.integrations import accept
        from contracts.platform import EbpfBatch
        anchor = {"wall_ns": summary["start_wall_ns"], "monotonic_ns": summary["start_monotonic_ns"]}
        end = summary.get("end_monotonic_ns") or time.monotonic_ns()
        events = []
        path = self.out / "sched_events.jsonl"
        if path.exists():
            with path.open(encoding="utf-8") as source:
                for line in source:
                    try:
                        raw = json.loads(line)
                        if raw.get("is_target") and anchor["monotonic_ns"] <= raw["timestamp_ns"] < end:
                            events.append({key: raw[key] for key in ("metric", "timestamp_ns", "tid", "pid", "comm", "cpu", "request_id", "value", "unit") if raw.get(key) is not None})
                    except (ValueError, KeyError):
                        continue
        self.published_events = len(events)
        if not events and not self.error:
            self.error = "No eBPF events observed for target threads"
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
        left = anchor["monotonic_ns"]
        for index, rows in enumerate(chunks):
            right = chunks[index+1][0]["timestamp_ns"] if index+1 < len(chunks) else max(end, left+1)
            packet = EbpfBatch(run_id=self.out.name, batch_id=f"managed-{index:06d}",
                collector_id="managed-full-telemetry-v1" if self.probe_set == "full" else "managed-custom-v1",
                clock=anchor, scope="target_threads",
                target_tids=self.tids, window_start_ns=left, window_end_ns=right,
                dropped_events=summary.get("dropped_events_count") if index == 0 else 0,
                status="failed" if self.error else "ok", error=self.error[:2000] if self.error else None, events=rows)
            accept(self.out, "ebpf", packet)
            left = right
