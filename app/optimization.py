"""Single-host optimization scheduler. The history is the atomic recovery checkpoint."""
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import json
import logging
import math
import os
import random
import signal
import subprocess
import sys
import threading
import time
from uuid import uuid4

from pydantic import Field, StrictInt, model_validator

from app.jobs import Jobs
from app.monitor_data import metadata
from app.provenance import output_digest, read_json, snapshot_run
from app.runtime import alive, identity, signal_verified
from collector.quality import comparable
from contracts.cache import CPU_POLICIES, GPU_POLICIES, GpuPolicy
from contracts.platform import Contract, WindowStrategyRequest
from contracts.schema import utc_now
from policy.optimization import monitors, strategies
from tools.report import optimization_report
from tools.results import histories, history_path
from tools.run_experiment import ROOT, create_run, validate_config, write_json


class Options(Contract):
    max_rounds: StrictInt = Field(3, ge=1, le=10)
    repetitions: StrictInt = Field(3, ge=3, le=10)
    max_runs: StrictInt = Field(201, ge=1, le=1000)
    max_seconds: StrictInt | None = Field(None, ge=1)
    budgets: list[StrictInt] = Field(default_factory=lambda: [72, 96], min_length=1)
    threshold: float = Field(5, ge=0, le=100)
    strategy: str = "adaptive_lru"
    live: bool = False
    policies: list[str] = Field(default_factory=lambda: list(CPU_POLICIES))
    gpu_policies: list[GpuPolicy] = Field(default_factory=list)
    monitors: list[str] = Field(default_factory=list)
    explore_candidates: bool = True
    window_seconds: StrictInt = Field(60, ge=1, le=3600)

    @model_validator(mode="before")
    @classmethod
    def search_defaults(cls, data):
        if not isinstance(data, dict) or data.get("strategy") != "adaptive_multi" or data.get("live"):
            return data
        values = dict(data)
        if "gpu_policies" in values:
            values.setdefault("policies", [])
        elif "policies" not in values:
            values["gpu_policies"] = list(GPU_POLICIES)
        if values.get("gpu_policies") and values.get("policies", CPU_POLICIES):
            values.setdefault("max_rounds", 6)
        return values

    @model_validator(mode="after")
    def validate_choices(self):
        if self.strategy not in strategies or set(self.monitors) - monitors.keys():
            raise ValueError("Unknown strategy or monitoring algorithm")
        if len(set(self.policies)) != len(self.policies) or set(self.policies) - CPU_POLICIES.keys():
            raise ValueError("Expected unique CPU cache policies")
        if len(set(self.gpu_policies)) != len(self.gpu_policies):
            raise ValueError("Expected unique GPU cache policies")
        if self.gpu_policies and (self.live or self.strategy == "adaptive_lru"):
            raise ValueError("GPU search requires a restartable multi-policy strategy")
        if not self.policies and not self.gpu_policies:
            raise ValueError("Select at least one GPU or CPU cache policy")
        if any(not 1 <= b <= 100000 for b in self.budgets):
            raise ValueError("CPU block budgets must be in 1..100000")
        return self


@contextmanager
def locked(folder):
    with (folder / ".state.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def status(path, *, listing=False):
    data = metadata(path) if listing else read_json(path)
    if (not isinstance(data, dict) or data.get("optimization_id") != path.parent.name
            or not isinstance(data.get("runs"), list) or not isinstance(data.get("rounds"), list)
            or not isinstance(data.get("status"), str)):
        raise ValueError(f"Invalid optimization history: {path}")
    if data["status"] == "running" and not alive(data.get("controller_identity")):
        data["status"] = "interrupted"
    return data


def list_tasks(root):
    items = []
    for path in histories(root):
        try:
            state = status(path, listing=True)
            items.append({"optimization_id": path.parent.name, "status": state["status"],
                          "rounds": len(state["rounds"]), "stop_reason": state.get("stop_reason")})
        except (ValueError, OSError, KeyError):
            items.append({"optimization_id": path.parent.name, "status": "unreadable"})
    return items


def control(root, task, action):
    if action not in ("pause", "cancel"):
        raise ValueError("Expected pause or cancel")
    path = history_path(root, task)
    with locked(path.parent):
        state = status(path)
        if state["status"] == "running":
            (path.parent / (action + ".flag")).touch()
            return {"optimization_id": state["optimization_id"], "status": action + "_requested"}
        if action == "cancel" and state["status"] in ("paused", "interrupted", "failed"):
            state.update(status="cancelled", stop_reason="user_cancelled", finished_at_utc=utc_now())
            write_json(path, state)
            optimization_report(path.parent, state)
        elif state["status"] != {"pause": "paused", "cancel": "cancelled"}[action]:
            raise RuntimeError("Task cannot be controlled in its current state")
        return state


class StopTask(Exception):
    def __init__(self, status, reason):
        self.status, self.reason = status, reason


def _kill_process_group(proc, sig):
    pid = getattr(proc, "pid", None)
    if isinstance(pid, int):
        try:
            pgid = os.getpgid(pid)
            if pgid != os.getpgid(0):
                os.killpg(pgid, sig)
                return
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        if sig == signal.SIGKILL:
            proc.kill()
        else:
            proc.send_signal(sig)
    except (ProcessLookupError, OSError):
        pass


def _terminate_run_proc(proc, out, *, timeout=45.0):
    if proc is None:
        return
    if out is not None and out.is_dir():
        try:
            (out / "cancel.flag").touch()
        except OSError:
            pass
    if proc.poll() is None and timeout > 0:
        signaled = False
        deadline = time.monotonic() + float(timeout)
        while proc.poll() is None:
            if not signaled:
                ready = False
                if out is not None:
                    try:
                        ready = bool(read_json(out / "manifest.json").get("runner_ready"))
                    except (OSError, ValueError):
                        ready = False
                else:
                    ready = True
                if ready:
                    token = identity(proc.pid) if isinstance(getattr(proc, "pid", None), int) else None
                    try:
                        if token:
                            signal_verified(token)
                        else:
                            proc.send_signal(signal.SIGTERM)
                    except (ProcessLookupError, OSError):
                        pass
                    signaled = True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if signaled:
                try:
                    proc.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    break
            else:
                time.sleep(min(0.05, remaining))
    if proc.poll() is None:
        if out is not None:
            try:
                manifest = read_json(out / "manifest.json")
                server_pid = manifest.get("server_pid")
                if server_pid and alive(manifest.get("server_identity")):
                    pgid = os.getpgid(server_pid)
                    if pgid != os.getpgid(0):
                        os.killpg(pgid, signal.SIGKILL)
                    else:
                        os.kill(server_pid, signal.SIGKILL)
            except (OSError, ValueError, ProcessLookupError):
                pass
        _kill_process_group(proc, signal.SIGKILL)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


class Controller:
    _CANCEL_WAIT_TIMEOUT = 45.0
    _SHUTDOWN_WAIT_TIMEOUT = 5.0

    def __init__(self, root, runner=None, on_finish=None):
        self.jobs = Jobs(root)
        self.runner = runner
        self._on_finish = on_finish
        self.home = self.jobs.root / ".optimizations"
        self.thread = None
        self.live = None
        self.active_proc = None
        self.active_run_dir = None
        self._shutdown = threading.Event()
        self._state_lock = threading.Lock()

    def start(self, config, options, *, background=False):
        config = validate_config(config)
        if config["backend"] == "llama_cpp":
            raise ValueError("GGUF does not support vLLM cache optimization")
        from tools.kv_capacity import check_capacity
        check_capacity(config)
        if options.strategy == "adaptive_multi" and config["trace_profile"] == "off":
            raise ValueError("监测选型需要连续采样，请选择 sampling 或 eBPF。")
        if options.live:
            if config["policy"] not in CPU_POLICIES or options.strategy != "adaptive_multi":
                raise ValueError("Live optimization requires a CPU cache and adaptive_multi")
            options = options.model_copy(update={"budgets": [config["cpu_kv_blocks"]]})
        task = "opt-" + uuid4().hex
        self.path = self.home / task / "history.json"
        self.state = {"schema_version": 2, "optimization_id": task, "status": "created",
                      "created_at_utc": utc_now(), "options": options.model_dump(),
                      "best_config": config, "rounds": [], "runs": [], "elapsed_seconds": 0,
                      "max_rounds": options.max_rounds, "repetitions": options.repetitions,
                      "cpu_budgets": options.budgets, "minimum_ttft_gain_pct": options.threshold}
        return self._begin(background)

    def resume(self, task, *, background=False):
        self.path = history_path(self.jobs.root, task)
        self.state = None
        return self._begin(background)

    def _begin(self, background):
        self._shutdown.clear()
        if self.home.is_symlink():
            raise ValueError("Invalid optimization directory")
        self.home.mkdir(parents=True, exist_ok=True)
        lease = (self.home / ".scheduler.lock").open("a")
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            lease.close()
            raise RuntimeError("Another optimizer owns this queue") from exc
        try:
            if self.state is not None:
                self.path.parent.mkdir()
            with locked(self.path.parent):
                if self.state is None:
                    self.state = status(self.path)
                    self._verify_resume()
                self.options = Options.model_validate(self.state["options"])
                self.policy = strategies[self.options.strategy]
                self.started = time.monotonic()
                self.previous = self.state["elapsed_seconds"]
                self.state.update(status="running", controller_identity=identity())
                for key in ("stop_reason", "error", "finished_at_utc"):
                    self.state.pop(key, None)
                (self.path.parent / "pause.flag").unlink(missing_ok=True)
                self.save()
            if background:
                self.thread = threading.Thread(target=self._run, args=(lease, True), daemon=True)
                self.thread.start()
                return self.path
        except BaseException:
            lease.close()
            raise
        self._run(lease, False)
        return self.path

    def _verify_resume(self):
        state = self.state
        if state.get("schema_version") != 2 or state.get("optimization_id") != self.path.parent.name:
            raise ValueError("This history is viewable but has no compatible recovery checkpoint")
        if state["status"] not in ("paused", "interrupted", "failed"):
            raise RuntimeError("Only paused, failed or interrupted tasks can resume")
        elapsed = state.get("elapsed_seconds")
        if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Invalid checkpoint elapsed_seconds")
        if not isinstance(state.get("options"), dict):
            raise ValueError("Missing or invalid checkpoint options")
        state["best_config"] = validate_config(state.get("best_config"))
        state["options"].setdefault("gpu_policies", [])
        for index, step in enumerate(state["rounds"], 1):
            if (not isinstance(step, dict) or step.get("round") != index
                    or not isinstance(step.get("pairs"), list) or not step["pairs"]):
                raise ValueError(f"Invalid checkpoint round {index}")
            for role in ("baseline_config", "candidate_config"):
                if not isinstance(step.get(role), dict):
                    raise ValueError(f"Missing {role} in round {index}")
                step[role].setdefault("gpu_policy", "gpu_lru")
            for repeat, pair in enumerate(step["pairs"], 1):
                if (not isinstance(pair, dict) or pair.get("repeat") != repeat
                        or pair.get("order") not in (["baseline", "candidate"], ["candidate", "baseline"])):
                    raise ValueError(f"Invalid pair {repeat} in round {index}")
        for run in state["runs"]:
            if (not isinstance(run, dict) or not isinstance(run.get("run_id"), str)
                    or not {"role", "round", "repeat"} <= run.keys()
                    or not isinstance(run.get("checksums", {}), dict)):
                raise ValueError("Invalid checkpoint run or checksums")
            folder = self.jobs.resolve(run["run_id"])
            meta = read_json(folder / "manifest.json")
            if not isinstance(meta, dict) or meta.get("optimization_id") != state["optimization_id"] or meta.get("run_id") != folder.name:
                raise ValueError("Member identity mismatch")
            if alive(meta.get("runner_identity")) or alive(meta.get("server_identity")):
                raise RuntimeError("A previous member process is still active")
            for name, digest in run.get("checksums", {}).items():
                file = folder / name
                if file.is_symlink() or file.resolve().parent != folder:
                    raise ValueError("Unsafe artifact path")
                with file.open("rb") as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                        raise ValueError(f"Saved evidence changed: {folder.name}/{name}")

    def save(self):
        self.state["elapsed_seconds"] = self.previous + time.monotonic() - self.started
        write_json(self.path, self.state)

    def check(self, *, between_runs=True):
        if self._shutdown.is_set():
            raise StopTask("interrupted", "server_shutdown")
        if (self.path.parent / "cancel.flag").exists():
            raise StopTask("cancelled", "user_cancelled")
        if self.options.max_seconds and self.previous + time.monotonic() - self.started >= self.options.max_seconds:
            raise StopTask("completed", "time_budget_reached")
        if between_runs and (self.path.parent / "pause.flag").exists():
            raise StopTask("paused", "user_paused")

    def close(self, timeout=10.0):
        self._shutdown.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=timeout)
        with self._state_lock:
            proc = self.active_proc
            run_dir = self.active_run_dir
            live = self.live
            self.live = None
        if proc is not None and proc.poll() is None:
            _terminate_run_proc(proc, run_dir, timeout=0.0)
        if live is not None:
            live.close(force=True, term_timeout=min(5.0, max(1.0, float(timeout))))
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=5.0)

    def _launch(self, out):
        if self.runner:
            self.runner(out)
            return
        if self.options.live:
            from tools.live_cache import LiveSession
            with self._state_lock:
                if self.live is None:
                    self.live = LiveSession()
                live = self.live
            try:
                ack = live.measure(out, self.check)
            except BaseException:
                with self._state_lock:
                    if self.live is live:
                        self.live = None
                live.close(force=True)
                raise
            self.state["runs"][-1]["live_policy"] = ack
            return
        with (out / "logs/runner.log").open("a") as log:
            proc = subprocess.Popen([sys.executable, "-m", "tools.run_experiment", "--run-dir", str(out)],
                                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            with self._state_lock:
                self.active_proc = proc
                self.active_run_dir = out
            try:
                while proc.poll() is None:
                    self.check(between_runs=False)
                    time.sleep(.25)
            except BaseException:
                wait_timeout = self._SHUTDOWN_WAIT_TIMEOUT if self._shutdown.is_set() else self._CANCEL_WAIT_TIMEOUT
                _terminate_run_proc(proc, out, timeout=wait_timeout)
                raise
            finally:
                with self._state_lock:
                    if self.active_proc is proc:
                        self.active_proc = None
                        self.active_run_dir = None
            if proc.returncode:
                raise RuntimeError(f"Experiment {out.name} failed, see {out / 'logs/runner.log'}")

    def measure(self, cfg, role, index, repeat):
        self.check()
        runs = self.state["runs"]
        task = self.state["optimization_id"]
        slot = {"role": role, "round": index, "repeat": repeat}
        # A worker may have finished just before the scheduler lost power.
        pending = runs[-1] if runs and all(runs[-1][k] == v for k, v in slot.items()) else None
        if pending:
            out = self.jobs.resolve(pending["run_id"])
            if (read_json(out / "manifest.json")["status"] != "completed"
                    or not all((out / name).is_file() for name in ("analysis.json", "requests.jsonl", "request_summary.json"))):
                pending = None
        if not pending:
            if len(runs) >= self.options.max_runs:
                raise StopTask("completed", "experiment_budget_reached")
            out, _ = create_run(cfg, self.jobs.root, origin="optimizer", optimization_id=task)
            runs.append(dict(slot, run_id=out.name, policy=cfg["policy"], gpu_policy=cfg["gpu_policy"],
                             trace_profile=cfg["trace_profile"],
                             started_at_utc=utc_now(), status="running"))
            self.save()
            try:
                self._launch(out)
            except (StopTask, KeyboardInterrupt):
                runs[-1]["status"] = "interrupted"
                raise
            except Exception:
                runs[-1]["status"] = "failed"
                raise
            finally:
                runs[-1]["finished_at_utc"] = utc_now()
        snapshot = snapshot_run(self.jobs, None, runs[-1], optimization_id=task)
        if validate_config(snapshot["config"]) != cfg:
            raise ValueError("Recorded configuration differs from the scheduled configuration")
        digest = output_digest(out / "requests.jsonl")
        snapshot["output_digest"], snapshot["output_count"] = digest or (None, 0)
        analysis = read_json(out / "analysis.json")
        snapshot["gpu_cache"] = analysis.get("gpu_cache")
        monitoring = analysis["kv_monitoring"]
        snapshot["host_available_mb_min"] = monitoring["metrics"]["host_available_mb_min"]["value"]
        snapshot["host_memory_floor_mb"] = monitoring["profile"]["thresholds"]["host_available_mb_low"]
        snapshot["monitor_results"] = {name: monitors[name](deepcopy(analysis)) for name in self.options.monitors}
        runs[-1]["checksums"] = {name: entry["sha256"] for name, entry in snapshot["artifacts"].items()
                                 if name in ("manifest.json", "requests.jsonl", "request_summary.json",
                                             "sched_summary.json", "sched_events.jsonl", "snapshots.jsonl",
                                             "kv_transfers.jsonl", "kv_cpu_occupancy.jsonl", "kv_block_events.jsonl")}
        runs[-1]["checksums"]["analysis.json"] = hashlib.sha256((out / "analysis.json").read_bytes()).hexdigest()
        runs[-1]["source_status"] = analysis.get("source_status", {})
        runs[-1]["status"] = "completed"
        return snapshot

    def propose(self, source):
        ebpf_degraded = (source["config"].get("trace_profile") == "ebpf"
                         and not comparable([source.get("collector", {})]))
        analysis = read_json(self.jobs.resolve(source["run_id"]) / "analysis.json")
        analysis["monitor_results"] = deepcopy(source["monitor_results"])
        best = self.state["best_config"]
        rounds = self.state["rounds"]
        tried = [self.state["initial"]["config"], *(step["candidate_config"] for step in rounds)]
        gpu_policy = best["gpu_policy"]
        analysis["search"] = {
            "live": self.options.live,
            "policies": list(self.options.policies),
            "gpu_policies": list(self.options.gpu_policies),
            "explore_candidates": self.options.explore_candidates,
            "telemetry_confidence": "degraded" if ebpf_degraded else "ok",
            "tested_gpu": {cfg.get("gpu_policy", "gpu_lru") for cfg in tried
                           if (cfg["policy"], cfg["cpu_kv_blocks"]) == (best["policy"], best["cpu_kv_blocks"])},
            "tested": {(cfg["policy"], cfg["cpu_kv_blocks"]) for cfg in tried
                       if cfg.get("gpu_policy", "gpu_lru") == gpu_policy},
            "mismatched": {step["candidate_config"]["policy"] for step in rounds
                           if step.get("reason") == "output_mismatch"
                           and step["candidate_config"]["gpu_policy"] == gpu_policy},
        }
        if self.options.strategy == "adaptive_multi":
            from app.window_advice import WindowUnavailable, analyze_window
            self.state.pop("last_window", None)
            query = WindowStrategyRequest(run_id=source["run_id"], window_seconds=self.options.window_seconds,
                                          candidate_cpu_kv_blocks=self.options.budgets[0])
            try:
                analysis["window_advice"], _ = analyze_window(self.jobs, None, query)
            except WindowUnavailable as exc:
                # Older runners supply only aggregate monitoring. Native runs
                # must never turn an invalid or stale window into a blind search.
                metrics = (analysis.get("kv_monitoring") or {}).get("metrics") or {}
                if "kv_usage_peak" in metrics or best["trace_profile"] == "off":
                    self.state["last_window"] = {"source_run_id": source["run_id"], "reason": str(exc)}
                    raise StopTask("completed", "insufficient_window_evidence") from exc
        candidate, reason = self.policy.propose(deepcopy(best), analysis, list(self.options.budgets))
        if candidate is None:
            if "selection" in analysis:
                self.state["last_window"] = analysis["selection"]
            raise StopTask("completed", reason)
        candidate = validate_config(dict(best, **candidate))
        if self.options.live and (candidate["policy"] not in CPU_POLICIES or
                                  any(candidate[k] != best[k] for k in best if k != "policy")):
            raise ValueError("Only CPU eviction policy can change in a live session")
        changes = {k: {"baseline": best[k], "candidate": v} for k, v in candidate.items() if best[k] != v}
        if changes.keys() - {"policy", "gpu_policy", "gpu_kv_blocks", "cpu_kv_blocks"}:
            raise ValueError("Candidate changed non-cache settings")
        if "gpu_policy" in changes and (len(changes) != 1 or candidate["gpu_policy"] not in self.options.gpu_policies):
            raise ValueError("GPU trials must change only the selected GPU policy")
        if ("cpu_kv_blocks" in changes and candidate["cpu_kv_blocks"]
                and candidate["cpu_kv_blocks"] not in self.options.budgets):
            raise ValueError("Candidate exceeds allowed CPU budgets")
        if not changes or any(candidate in (r["candidate_config"], r["baseline_config"]) for r in self.state["rounds"]):
            raise StopTask("completed", "candidate_already_tested")
        index = len(self.state["rounds"]) + 1
        rng = random.Random(f"{best['seed']}:{index}")
        pairs = [{"repeat": n + 1, "order": rng.sample(["baseline", "candidate"], 2)}
                 for n in range(self.options.repetitions)]
        step = {"round": index, "source_run_id": source["run_id"], "candidate_reason": reason,
                "baseline_config": best, "candidate_config": candidate, "config_diff": changes,
                "telemetry_confidence": "degraded" if ebpf_degraded else "ok",
                "pairs": pairs, "outcome": "running"}
        self.state["rounds"].append(step)
        if "selection" in analysis:
            step["selection"] = analysis["selection"]
        elif "gpu_policy" not in changes and analysis.get("block_reuse"):
            step["block_reuse"] = analysis["block_reuse"]
        self.save()
        return step

    def loop(self):
        state = self.state
        if "initial" not in state:
            state["initial"] = self.measure(state["best_config"], "initial", 0, 0)
            self.save()
        if not state["initial"]["request_summary"].get("successful_requests"):
            raise ValueError("Baseline has no successful requests")
        rounds = state["rounds"]
        while True:
            self.check()
            if rounds and not rounds[-1].get("evaluated") and rounds[-1].get("outcome") != "accept":
                step = rounds[-1]
                step.update(outcome="running")
                step.pop("reason", None)
            else:
                if len(rounds) >= self.options.max_rounds:
                    raise StopTask("completed", "round_budget_reached")
                source = state["initial"]
                if rounds:
                    previous = rounds[-1]
                    role = "candidate" if previous["outcome"] == "accept" else "baseline"
                    source = previous["pairs"][-1][role]
                step = self.propose(source)
            for pair in step["pairs"]:
                for role in pair["order"]:
                    if role not in pair:
                        pair[role] = self.measure(validate_config(step[role + "_config"]), role, step["round"], pair["repeat"])
                        self.save()
                        if self.live and (not pair[role]["output_digest"] or
                                          pair[role]["output_digest"] != state["initial"]["output_digest"]):
                            from tools.live_cache import switch
                            step.update(outcome="inconclusive", reason="output_mismatch", evaluated=True,
                                        applied=switch(self.live.path, state["best_config"]["policy"]))
                            raise StopTask("completed", "output_mismatch")
            self.check()
            decision, reason, gains = self.policy.evaluate(deepcopy(step["pairs"]), self.options.threshold)
            ebpf_pair_degraded = (
                step["baseline_config"].get("trace_profile") == "ebpf"
                and not comparable(
                    pair[role].get("collector", {}) for pair in step["pairs"] for role in ("baseline", "candidate")
                )
            )
            if ebpf_pair_degraded:
                step["telemetry_confidence"] = "degraded"
                if decision == "accept":
                    decision, reason = "inconclusive", "ebpf_quality_degraded_exploration_only"
            if decision not in ("accept", "rollback", "inconclusive", "stop"):
                raise ValueError("Unknown strategy decision")
            if self.live:
                from tools.live_cache import switch
                selected = step["candidate_config"] if decision == "accept" else state["best_config"]
                step["applied"] = switch(self.live.path, selected["policy"])
            step.update(outcome=decision, reason=reason, paired_ttft_p95_gain_pct=gains, evaluated=True)
            if decision == "accept":
                state["best_config"] = step["candidate_config"]
            elif not (self.policy.continue_on_rejection and
                      (decision == "rollback" or reason in ("output_mismatch", "ebpf_quality_degraded_exploration_only"))):
                raise StopTask("completed", reason)
            self.save()

    def _run(self, lease, background):
        try:
            try:
                self.loop()
            except StopTask as stop:
                self.state.update(status=stop.status, stop_reason=stop.reason)
            except (Exception, KeyboardInterrupt) as exc:
                self.state.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                                  stop_reason=type(exc).__name__, error=str(exc))
                if not background:
                    raise
                logging.exception("Optimization failed")
            finally:
                with self._state_lock:
                    live = self.live
                    self.live = None
                if live is not None:
                    live.close(force=self._shutdown.is_set())
                with locked(self.path.parent):
                    state = self.state
                    if (self.path.parent / "cancel.flag").exists():
                        state.update(status="cancelled", stop_reason="user_cancelled")
                    if state["rounds"] and state["rounds"][-1]["outcome"] == "running":
                        state["rounds"][-1].update(
                            outcome="paused" if state["status"] == "paused" else "rollback",
                            reason=state["stop_reason"],
                            evaluated=False,
                        )
                    state["finished_at_utc"] = utc_now()
                    self.save()
                    optimization_report(self.path.parent, state)
        finally:
            try:
                if self._on_finish is not None:
                    self._on_finish()
            finally:
                lease.close()
