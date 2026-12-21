"""Single-host optimization scheduler. The history is the atomic recovery checkpoint."""
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import json
import logging
import math
import os
from pathlib import Path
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
from policy.optimization import diagnostic_action, evaluate_pairs, evaluate_quick_pair, monitors, score_pair, strategies
from statistics import median
from policy.acceptance import output_problem, performance_problem
from policy.screening import phase_check, screen_plan
from tools.report import optimization_report
from tools.results import histories, history_path
from tools.run_experiment import ROOT, create_run, load_jsonl, validate_config, write_json


class Options(Contract):
    max_rounds: StrictInt = Field(3, ge=1, le=10)
    repetitions: StrictInt = Field(3, ge=1, le=10)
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
    screen_candidates: StrictInt = Field(2, ge=0, le=4)
    auto_token_limit: StrictInt = Field(128, ge=0, le=512)
    quick_explore: bool = False
    window_seconds: StrictInt = Field(60, ge=1, le=3600)

    @model_validator(mode="before")
    @classmethod
    def search_defaults(cls, data):
        if not isinstance(data, dict):
            return data
        values = dict(data)
        if "exploration" in values and "quick_explore" not in values:
            values["quick_explore"] = bool(values.pop("exploration"))
        if values.get("quick_explore") and "repetitions" not in values:
            values["repetitions"] = 1
        if values.get("strategy") != "adaptive_multi" or values.get("live"):
            return values
        if "gpu_policies" in values:
            values.setdefault("policies", [])
        elif "policies" not in values:
            values["gpu_policies"] = list(GPU_POLICIES)
        if values.get("gpu_policies") and values.get("policies", CPU_POLICIES):
            values.setdefault("max_rounds", 6)
        return values

    @model_validator(mode="after")
    def validate_choices(self):
        if not self.quick_explore and self.repetitions < 3:
            raise ValueError("Formal optimization requires repetitions >= 3")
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
                        manifest_data = read_json(out / "manifest.json")
                        ready = isinstance(manifest_data, dict) and bool(manifest_data.get("runner_ready"))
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
                server_pid = manifest.get("server_pid") if isinstance(manifest, dict) else None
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


def _can_disable_thinking(cfg):
    model = Path(str(cfg.get("model_path") or ""))
    meta = model / "config.json"
    if not meta.is_file() or not (model / "tokenizer_config.json").is_file():
        return False
    try:
        info = json.loads(meta.read_text(encoding="utf-8"))
        if info.get("model_type") != "qwen3":
            return False
        from tools.kv_capacity import check_capacity
        check_capacity(validate_config(dict(cfg, disable_thinking=True)))
        return True
    except (OSError, ValueError):
        return False


def _mean_metric(runs, key):
    vals = []
    for run in runs:
        summary = run.get("request_summary") if isinstance(run, dict) else None
        val = summary.get(key) if isinstance(summary, dict) else None
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            vals.append(float(val))
    return sum(vals) / len(vals) if vals else None


def _finite_positive(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def _relative_delta(ref_summary, cand_runs):
    if not isinstance(ref_summary, dict) or not cand_runs:
        return None
    ref_ttft = ref_summary.get("client_ttft_ms_p95")
    cand_ttft = _mean_metric(cand_runs, "client_ttft_ms_p95")
    ref_tok = ref_summary.get("successful_output_tokens_per_second")
    cand_tok = _mean_metric(cand_runs, "successful_output_tokens_per_second")
    ref_req = ref_summary.get("successful_requests_per_second")
    cand_req = _mean_metric(cand_runs, "successful_requests_per_second")
    ref_ttft_ok = _finite_positive(ref_ttft)
    ref_tok_ok = _finite_positive(ref_tok)
    ref_req_ok = _finite_positive(ref_req)
    return {
        "ref_ttft_p95_ms": ref_ttft if ref_ttft_ok else None,
        "candidate_ttft_p95_ms": cand_ttft,
        "ttft_p95_gain_pct": ((ref_ttft - cand_ttft) / ref_ttft * 100.0) if (ref_ttft_ok and cand_ttft is not None) else None,
        "ref_tok_s": ref_tok if ref_tok_ok else None,
        "candidate_tok_s": cand_tok,
        "throughput_gain_pct": ((cand_tok - ref_tok) / ref_tok * 100.0) if (ref_tok_ok and cand_tok is not None) else None,
        "ref_req_s": ref_req if ref_req_ok else None,
        "candidate_req_s": cand_req,
        "req_s_gain_pct": ((cand_req - ref_req) / ref_req * 100.0) if (ref_req_ok and cand_req is not None) else None,
    }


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
        self._closing_live = None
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
                      "best_config": config, "quick_explore": bool(options.quick_explore),
                      "rounds": [], "runs": [], "diagnostics": [], "unexecuted_actions": [],
                      "elapsed_seconds": 0,
                      "max_rounds": options.max_rounds, "repetitions": 1 if options.quick_explore else options.repetitions,
                      "cpu_budgets": options.budgets, "minimum_ttft_gain_pct": options.threshold}
        if options.strategy == "adaptive_multi" and not options.quick_explore:
            self.state["scoring"] = "balanced_v1"
            self.state["minimum_score_pct"] = self.state.pop("minimum_ttft_gain_pct")
        if options.quick_explore:
            self.state["exploration_config"] = deepcopy(config)
            self.state["exploration_source_run_id"] = None
            self.state["provisional_config"] = deepcopy(config)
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
        if isinstance(state.get("exploration_config"), dict):
            state["exploration_config"] = validate_config(state["exploration_config"])
        if isinstance(state.get("provisional_config"), dict):
            state["provisional_config"] = validate_config(state["provisional_config"])
        state.setdefault("diagnostics", [])
        state.setdefault("unexecuted_actions", [])
        state["options"].setdefault("gpu_policies", [])
        if "exploration" in state["options"] and "quick_explore" not in state["options"]:
            state["options"]["quick_explore"] = bool(state["options"].pop("exploration"))
        state["options"].setdefault("quick_explore", False)
        state["options"].setdefault("screen_candidates", 0)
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
            live = self.live or self._closing_live
            self.live = None
            self._closing_live = None
        if proc is not None and proc.poll() is None:
            _terminate_run_proc(proc, run_dir, timeout=0.0)
        if live is not None:
            live.close(force=True, term_timeout=min(5.0, max(0.0, float(timeout))))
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
                    self._closing_live = live
                try:
                    term_timeout = self._SHUTDOWN_WAIT_TIMEOUT if self._shutdown.is_set() else 22
                    live.close(force=True, term_timeout=term_timeout)
                finally:
                    with self._state_lock:
                        if self._closing_live is live:
                            self._closing_live = None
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
            try:
                out = self.jobs.resolve(pending["run_id"])
                manifest_data = read_json(out / "manifest.json")
                if (not isinstance(manifest_data, dict) or manifest_data.get("status") != "completed"
                        or not all((out / name).is_file() for name in ("analysis.json", "requests.jsonl", "request_summary.json"))):
                    pending = None
            except (OSError, ValueError, KeyError, TypeError):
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
        analysis_bytes = (out / "analysis.json").read_bytes()
        analysis = json.loads(analysis_bytes.decode("utf-8"))
        snapshot["gpu_cache"] = analysis.get("gpu_cache")
        monitoring = analysis["kv_monitoring"]
        snapshot["host_available_mb_min"] = monitoring["metrics"]["host_available_mb_min"]["value"]
        snapshot["host_memory_floor_mb"] = monitoring["profile"]["thresholds"]["host_available_mb_low"]
        snapshot["monitor_results"] = {name: monitors[name](deepcopy(analysis)) for name in self.options.monitors}
        runs[-1]["checksums"] = {name: entry["sha256"] for name, entry in snapshot["artifacts"].items()
                                 if name in ("manifest.json", "requests.jsonl", "request_summary.json",
                                             "sched_summary.json", "sched_events.jsonl", "snapshots.jsonl",
                                             "kv_transfers.jsonl", "kv_cpu_occupancy.jsonl", "kv_block_events.jsonl")}
        runs[-1]["checksums"]["analysis.json"] = hashlib.sha256(analysis_bytes).hexdigest()
        runs[-1]["source_status"] = analysis.get("source_status", {})
        runs[-1]["status"] = "completed"
        return snapshot

    def _effective_repetitions(self):
        return 1 if self.options.quick_explore else self.options.repetitions

    def _active_config(self):
        if self.options.quick_explore:
            if isinstance(self.state.get("exploration_config"), dict):
                return self.state["exploration_config"]
            if isinstance(self.state.get("provisional_config"), dict):
                return self.state["provisional_config"]
        return self.state["best_config"]

    def _config_dedup_key(self, cfg):
        return (
            int(cfg.get("concurrency", 1)),
            cfg.get("gpu_policy", "gpu_lru"),
            cfg["policy"],
            int(cfg.get("cpu_kv_blocks", 0)),
            str(cfg.get("workload_path", "")),
        )

    def _find_snapshot_by_run_id(self, run_id):
        if not run_id:
            return None
        if (self.state.get("initial") or {}).get("run_id") == run_id:
            return self.state["initial"]
        for step in reversed(self.state.get("rounds") or []):
            for pair in reversed(step.get("pairs") or []):
                for role in ("candidate", "baseline"):
                    snap = pair.get(role)
                    if isinstance(snap, dict) and snap.get("run_id") == run_id:
                        return snap
        return None

    def _snapshot_is_valid(self, snap):
        if not isinstance(snap, dict):
            return False
        summary = snap.get("request_summary") or {}
        expected = (snap.get("config") or {}).get("requests")
        if not expected or summary.get("successful_requests") != expected or summary.get("failed_requests", 0) != 0:
            return False
        comp = snap.get("output_completeness")
        if output_problem(comp, expected):
            return False
        ttft = summary.get("client_ttft_ms_p95")
        tok = summary.get("successful_output_tokens_per_second")
        return bool(ttft and ttft > 0 and tok and tok > 0)

    def _ensure_round_budget(self, extra_runs=0):
        needed = extra_runs + 2 * self._effective_repetitions()
        remaining = self.options.max_runs - len(self.state["runs"])
        if remaining < needed:
            self._record_unexecuted([{
                "kind": "round_budget_shortfall",
                "needed_runs": needed,
                "remaining_runs": max(0, remaining),
                "missing_runs": needed - max(0, remaining),
            }])
            raise StopTask("completed", "experiment_budget_reached")

    def _record_unexecuted(self, pending_items):
        existing = self.state.setdefault("unexecuted_actions", [])
        seen = {json.dumps(item, sort_keys=True, ensure_ascii=False) for item in existing}
        for item in pending_items:
            key = json.dumps(item, sort_keys=True, ensure_ascii=False)
            if key not in seen:
                seen.add(key)
                existing.append(item)

    def _compute_remaining_candidates(self):
        active = self._active_config()
        rounds = self.state["rounds"]
        initial_cfg = (self.state.get("initial") or {}).get("config")
        tried = ([initial_cfg] if isinstance(initial_cfg, dict) else []) + [
            step["candidate_config"] for step in rounds if step.get("evaluated")]
        tried.extend(self._failed_screens(active))
        remaining = []
        tested_gpu = {cfg.get("gpu_policy", "gpu_lru") for cfg in tried
                      if (cfg["policy"], cfg["cpu_kv_blocks"], cfg.get("concurrency", 1))
                      == (active["policy"], active["cpu_kv_blocks"], active.get("concurrency", 1))}
        for gp in self.options.gpu_policies:
            if gp not in tested_gpu:
                remaining.append({"kind": "gpu_policy", "gpu_policy": gp})
        tested_cpu = {(cfg["policy"], cfg["cpu_kv_blocks"]) for cfg in tried
                      if (cfg.get("gpu_policy", "gpu_lru"), cfg.get("concurrency", 1))
                      == (active.get("gpu_policy", "gpu_lru"), active.get("concurrency", 1))}
        policies = self.options.policies if self.options.strategy != "adaptive_lru" else ["cpu_lru"]
        for pol in policies:
            for b in dict.fromkeys(self.options.budgets):
                if (pol, b) not in tested_cpu:
                    remaining.append({"kind": "cpu_policy", "policy": pol, "cpu_kv_blocks": b})
        return remaining

    def _check_baseline_output(self):
        """Only adjust generation before a comparison. Never mix different output limits."""
        from tools.kv_capacity import check_capacity
        state = self.state
        initial = state["initial"]
        retries = state.setdefault("baseline_retries", [])
        while True:
            current = retries[-1] if retries else initial
            cfg = current["config"]
            stats = current.get("output_completeness") or {}
            problem = output_problem(stats, cfg["requests"])
            if not problem:
                if retries:
                    state.setdefault("discarded_initial", initial)
                    state["initial"] = current
                    if self.options.quick_explore:
                        state.update(exploration_config=deepcopy(cfg), provisional_config=deepcopy(cfg),
                                     exploration_source_run_id=current["run_id"])
                    else:
                        state["best_config"] = deepcopy(cfg)
                    state.pop("baseline_retries")
                    self.save()
                return
            if (problem != "output_incomplete_or_truncated" or self.options.live
                    or not self.options.auto_token_limit or state["rounds"]
                    or not (stats.get("truncated") or stats.get("unclosed_think"))):
                raise StopTask("completed", problem)
            disable = (not cfg.get("disable_thinking") and stats.get("unclosed_think")
                       and _can_disable_thinking(cfg))
            next_cfg = dict(cfg, disable_thinking=True) if disable else dict(cfg)
            # A tokenizer preflight is required before expanding the generation budget.
            capacity = check_capacity(next_cfg)
            if capacity:
                ceiling = min(self.options.auto_token_limit,
                              min(cfg["max_model_len"], (cfg["gpu_kv_blocks"] - 1) * 16)
                              - capacity["longest_prompt_tokens"])
                for limit in (32, 64, 128, 256, 512):
                    if min(ceiling, limit) > cfg["max_tokens"]:
                        next_cfg["max_tokens"] = min(ceiling, limit)
                        break
            if next_cfg == cfg:
                state["diagnostics"].append(dict(kind="output_limit_exhausted",
                    source_run_id=current["run_id"], output_completeness=stats,
                    note="生成上限无法继续增加，检查分词器、上下文容量和自动扩展上限。"))
                raise StopTask("completed", problem)
            next_cfg = validate_config(next_cfg)
            check_capacity(next_cfg)
            self._ensure_round_budget(extra_runs=1)
            rebuilt = self.measure(next_cfg, "initial_rebuilt", 0, len(retries) + 1)
            retries.append(rebuilt)
            state["diagnostics"].append(dict(
                kind="rebuild_baseline_disable_thinking" if disable else "expand_output_limit",
                source_run_id=current["run_id"], probe_run_id=rebuilt["run_id"],
                output_completeness=stats, before=cfg["max_tokens"], after=next_cfg["max_tokens"],
                note=f"基线截断 {stats.get('truncated', 0)} 条，"
                     + ("关闭思考，" if disable else "")
                     + f"生成上限 {cfg['max_tokens']} → {next_cfg['max_tokens']}，重新测量基线。"))
            self.save()

    def _build_round_step(self, source, best, candidate, reason, ebpf_degraded, *,
                          selection=None, block_reuse=None, diagnostic_trigger=None,
                          action_kind="cache", probe_run_id=None):
        candidate = validate_config(dict(best, **candidate))
        if self.options.live and (candidate["policy"] not in CPU_POLICIES or
                                  any(candidate[k] != best[k] for k in best if k != "policy")):
            raise ValueError("Only CPU eviction policy can change in a live session")
        changes = {k: {"baseline": best[k], "candidate": v} for k, v in candidate.items() if best[k] != v}
        allowed_keys = {"policy", "gpu_policy", "cpu_kv_blocks"}
        if action_kind == "concurrency":
            allowed_keys = {"concurrency"}
        initial_gpu_blocks = (self.state.get("initial") or {}).get("config", {}).get("gpu_kv_blocks", best.get("gpu_kv_blocks"))
        if candidate.get("gpu_kv_blocks") != initial_gpu_blocks or "gpu_kv_blocks" in changes:
            raise ValueError("GPU KV block budget is fixed during optimization")
        if changes.keys() - allowed_keys:
            raise ValueError("Candidate changed non-cache settings")
        if "gpu_policy" in changes and (len(changes) != 1 or candidate["gpu_policy"] not in self.options.gpu_policies):
            raise ValueError("GPU trials must change only the selected GPU policy")
        if ("cpu_kv_blocks" in changes and candidate["cpu_kv_blocks"]
                and candidate["cpu_kv_blocks"] not in self.options.budgets):
            raise ValueError("Candidate exceeds allowed CPU budgets")
        cand_key = self._config_dedup_key(candidate)
        seen_keys = {
            self._config_dedup_key(cfg)
            for r in self.state["rounds"]
            for cfg in (r["candidate_config"], r["baseline_config"])
        }
        if not changes or cand_key in seen_keys:
            raise StopTask("completed", "candidate_already_tested")
        self._ensure_round_budget()
        index = len(self.state["rounds"]) + 1
        rng = random.Random(f"{best['seed']}:{index}")
        first = rng.sample(["baseline", "candidate"], 2)
        pairs = [{"repeat": n + 1, "order": first[::-1] if n % 2 else first[:]}
                 for n in range(self._effective_repetitions())]
        step = {"round": index, "source_run_id": source["run_id"], "candidate_reason": reason,
                "action_kind": action_kind,
                "baseline_config": best, "candidate_config": candidate, "config_diff": changes,
                "telemetry_confidence": "degraded" if ebpf_degraded else "ok",
                "pairs": pairs, "outcome": "running"}
        if diagnostic_trigger:
            step["diagnostic_trigger"] = diagnostic_trigger
        if probe_run_id:
            step["diagnostic_probe_run_id"] = probe_run_id
        self.state["rounds"].append(step)
        if selection is not None:
            step["selection"] = selection
        elif "gpu_policy" not in changes and block_reuse:
            step["block_reuse"] = block_reuse
        self.save()
        return step

    def _screen_enabled(self):
        o = self.options
        return (o.strategy == "adaptive_multi" and not o.quick_explore and not o.live
                and o.explore_candidates and o.screen_candidates > 0)

    def _balanced(self):
        return self.state.get("scoring") == "balanced_v1"

    def _previous_gains(self, source):
        """Prioritize fallback strategies only, never adopt from an old run."""
        gains = {}
        for path in histories(self.jobs.root)[:20]:
            if path == self.path:
                continue
            try:
                history = read_json(path)
                if history.get("scoring") != self.state.get("scoring"):
                    continue
                for step in reversed(history["rounds"]):
                    if (not step.get("evaluated") or step.get("evaluation_mode") != "formal"
                            or step["baseline_config"] != source["config"]
                            or step["pairs"][0]["baseline"]["identities"] != source["identities"]
                            or step["reason"] not in ("composite_passed", "composite_below_threshold",
                                                      "composite_unstable", "paired_ttft_gain_above_threshold",
                                                      "paired_ttft_gain_below_threshold")):
                        continue
                    cfg = step["candidate_config"]
                    name = cfg["gpu_policy"] if "gpu_policy" in step["config_diff"] else cfg["policy"]
                    score = step["median_score_pct"] if self._balanced() else min(step["paired_ttft_p95_gain_pct"])
                    if type(score) in (float, int) and math.isfinite(score):
                        gains.setdefault(name, score)
            except (KeyError, IndexError, OSError, TypeError, ValueError, AttributeError):
                continue
        return gains

    def _requests(self, snap):
        return load_jsonl(self.jobs.resolve(snap["run_id"]) / "requests.jsonl")

    def _failed_screens(self, best):
        for group in self.state.get("screens", []):
            for trial in group["trials"]:
                baseline = trial.get("baseline", {}).get("config")
                if (trial.get("eligible") is False and baseline
                        and dict(baseline, requests=best["requests"]) == best):
                    yield trial["config"]

    def _next_screened_gpu(self, source, best, analysis, plan):
        """Reuse a runner-up's ranking only. Require fresh eligibility and formal runs."""
        rounds = self.state["rounds"]
        if not rounds or rounds[-1].get("outcome") != "rollback":
            return None
        for group in reversed(self.state["screens"]):
            if group.get("plan") != plan:
                continue
            for t in sorted((t for t in group["trials"] if t.get("eligible")),
                            key=lambda t: -t.get("score_pct", t["gain_pct"])):
                cfg = t["config"]
                gpu = cfg["gpu_policy"]
                if (gpu not in analysis["search"]["gpu_policies"] or gpu in analysis["search"]["tested_gpu"]
                        or t["baseline"]["config"] != dict(best, requests=plan["requests"])
                        or cfg != dict(best, gpu_policy=gpu) or t["candidate"]["identities"] != source["identities"]):
                    continue
                fresh = deepcopy(analysis)
                fresh["search"].update(gpu_policies=[gpu], policies=[])
                candidate, reason = self.policy.propose(deepcopy(best), fresh, list(self.options.budgets))
                if candidate == cfg:
                    analysis["selection"] = fresh["selection"]
                    analysis["selection"].update(screen_plan=plan, fallback_run_id=t["candidate"]["run_id"])
                    analysis["selection"]["reason"] += " 上轮回退，使用已通过初筛的候选重新做正式对照。"
                    return candidate, reason
        return None

    def _screen(self, source, best, analysis):
        index = len(self.state["rounds"]) + 1
        screens = self.state.setdefault("screens", [])
        group = next((s for s in screens if s["round"] == index), None)
        if group is None:
            search = analysis["search"]
            search.update(screen=True, previous_gains=self._previous_gains(source))
            # A later round with only formal budget must not bypass a failed screen.
            for cfg in self._failed_screens(best):
                if cfg["gpu_policy"] != best["gpu_policy"]:
                    search["tested_gpu"].add(cfg["gpu_policy"])
                else:
                    search["tested"].add((cfg["policy"], cfg["cpu_kv_blocks"]))
            plan = screen_plan(self._requests(source), best["requests"])
            fallback = self._next_screened_gpu(source, best, analysis, plan)
            if fallback:
                return fallback
            reserve = 2 * self.options.repetitions
            spare = self.options.max_runs - len(self.state["runs"]) - reserve
            count = min(self.options.screen_candidates, max(0, spare // 2))
            group = dict(round=index, source_run_id=source["run_id"], trials=[], plan=plan,
                         reserved_runs=reserve, previous_gains=search["previous_gains"])
            for n in range(max(1, count)):
                candidate, reason = self.policy.propose(deepcopy(best), analysis, list(self.options.budgets))
                if candidate is None:
                    if not group["trials"]:
                        self.state["last_window"] = analysis.get("selection", {})
                        raise StopTask("completed", reason)
                    break
                if not count or candidate["policy"] == "gpu_only" and best["policy"] != "gpu_only":
                    analysis["selection"]["screen_plan"] = plan
                    return candidate, reason
                if candidate["gpu_policy"] != best["gpu_policy"]:
                    search["tested_gpu"].add(candidate["gpu_policy"])
                else:
                    search["tested"].add((candidate["policy"], candidate["cpu_kv_blocks"]))
                group["trials"].append(dict(config=candidate, reason=reason, selection=analysis["selection"],
                                            order=["candidate", "baseline"] if n % 2 else ["baseline", "candidate"]))
            screens.append(group)
            self.save()
        plan = group.get("plan", dict(requests=min(30, best["requests"]), split=None))
        for n, trial in enumerate(group["trials"], 1):
            if "eligible" in trial:
                continue
            for role in trial["order"]:
                if role not in trial:
                    cfg = best if role == "baseline" else trial["config"]
                    short = validate_config(dict(cfg, requests=plan["requests"]))
                    trial[role] = self.measure(short, "screen_" + role, index, n)
                    self.save()
            a, b = trial["baseline"], trial["candidate"]
            _, reason, metrics = evaluate_quick_pair([trial], self.options.threshold)
            problem = None
            if reason not in ("exploration_balanced_gain", "exploration_gain_below_threshold"):
                problem = reason
            elif (a["identities"] != b["identities"] or a["identities"] != source["identities"]
                  or a["identities"]["git_worktree_dirty"] is not False or None in a["identities"].values()):
                problem = "unverified_or_changed_experiment_identity"
            elif best["trace_profile"] == "ebpf" and not comparable([a["collector"], b["collector"]]):
                problem = "ebpf_quality_degraded_exploration_only"
            else:
                problem = performance_problem(a["request_summary"], b["request_summary"], evidence_only=self._balanced())
            gain = next(iter(metrics["ttft_p95_gain_pct"]), None)
            if not problem and plan["split"]:
                problem, trial["phase_gains"] = phase_check(self._requests(a), self._requests(b), plan)
            if self._balanced() and problem in (None, "phase_ttft_regression"):
                trial["components"] = score_pair(trial)
                trial["score_pct"] = trial["components"]["score"]
                problem = None if math.isfinite(trial["score_pct"]) else "performance_evidence_missing"
            if not problem and (gain is None or trial.get("score_pct", gain) <= 1e-9):
                problem = "screen_no_gain"
            trial.update(eligible=problem is None, screening_reason=problem or "eligible", gain_pct=gain)
            self.save()
        eligible = [t for t in group["trials"] if t["eligible"]]
        if not eligible:
            if all(t["screening_reason"] == "screen_no_gain" for t in group["trials"]):
                raise StopTask("completed", "screen_no_gain")
            raise StopTask("completed", "screen_no_eligible_candidate")
        winner = max(eligible, key=lambda t: t.get("score_pct", t["gain_pct"]))
        group["selected_run_id"] = winner["candidate"]["run_id"]
        analysis["selection"] = deepcopy(winner["selection"])
        analysis["selection"]["screen_plan"] = plan
        gain_text = (f"综合得分 {winner['score_pct']:+.2f}%" if self._balanced()
                     else f"首段改善 {winner['gain_pct']:+.2f}%")
        analysis["selection"]["reason"] += f" 试跑{gain_text}，进入独立正式对照。"
        return winner["config"], winner["reason"]

    def propose(self, source, *, analysis_source=None, preloaded_analysis=None):
        evidence_source = analysis_source or source
        ebpf_degraded = (source["config"].get("trace_profile") == "ebpf"
                         and not comparable([source.get("collector", {})]))
        if preloaded_analysis is not None and analysis_source is None:
            analysis = deepcopy(preloaded_analysis)
        else:
            analysis = read_json(self.jobs.resolve(evidence_source["run_id"]) / "analysis.json")
        analysis["monitor_results"] = deepcopy(evidence_source.get("monitor_results", {}))
        best = self._active_config()
        rounds = self.state["rounds"]
        tried = [self.state["initial"]["config"], *(step["candidate_config"] for step in rounds)]
        gpu_policy = best["gpu_policy"]
        cur_conc = best.get("concurrency", 1)
        analysis["search"] = {
            "live": self.options.live,
            "policies": list(self.options.policies),
            "gpu_policies": list(self.options.gpu_policies),
            "explore_candidates": self.options.explore_candidates,
            "telemetry_confidence": "degraded" if ebpf_degraded else "ok",
            "tested_gpu": {cfg.get("gpu_policy", "gpu_lru") for cfg in tried
                           if (cfg["policy"], cfg["cpu_kv_blocks"], cfg.get("concurrency", 1))
                           == (best["policy"], best["cpu_kv_blocks"], cur_conc)},
            "tested": {(cfg["policy"], cfg["cpu_kv_blocks"]) for cfg in tried
                       if (cfg.get("gpu_policy", "gpu_lru"), cfg.get("concurrency", 1))
                       == (gpu_policy, cur_conc)},
            "mismatched": {step["candidate_config"]["policy"] for step in rounds
                           if step.get("reason") == "output_mismatch"
                           and step["candidate_config"]["gpu_policy"] == gpu_policy},
        }
        if self.options.strategy == "adaptive_multi":
            from app.window_advice import WindowUnavailable, analyze_window
            self.state.pop("last_window", None)
            query = WindowStrategyRequest(run_id=evidence_source["run_id"], window_seconds=self.options.window_seconds,
                                          candidate_cpu_kv_blocks=self.options.budgets[0])
            try:
                analysis["window_advice"], _ = analyze_window(self.jobs, None, query)
            except WindowUnavailable as exc:
                # Older runners supply only aggregate monitoring. Native runs
                # must never turn an invalid or stale window into a blind search.
                metrics = (analysis.get("kv_monitoring") or {}).get("metrics") or {}
                if "kv_usage_peak" in metrics or best["trace_profile"] == "off":
                    self.state["last_window"] = {"source_run_id": evidence_source["run_id"], "reason": str(exc)}
                    raise StopTask("completed", "insufficient_window_evidence") from exc
        if self._screen_enabled() and "window_advice" in analysis and not ebpf_degraded:
            candidate, reason = self._screen(source, best, analysis)
        else:
            candidate, reason = self.policy.propose(deepcopy(best), analysis, list(self.options.budgets))
        if candidate is None:
            if "selection" in analysis:
                self.state["last_window"] = analysis["selection"]
            raise StopTask("completed", reason)
        # When candidate was selected from a pressure probe, apply only cache keys onto original best config.
        if analysis_source is not None:
            cache_patch = {k: candidate[k] for k in ("policy", "gpu_policy", "cpu_kv_blocks") if k in candidate}
            candidate = dict(best, **cache_patch)
        return self._build_round_step(
            source, best, candidate, reason, ebpf_degraded,
            selection=analysis.get("selection"),
            block_reuse=analysis.get("block_reuse"),
            probe_run_id=evidence_source["run_id"] if analysis_source is not None else None,
        )

    def propose_with_diagnostic(self, source):
        """Translate structured run diagnostics into concrete next-round actions or 1-shot supplementary probes."""
        from app.decisions import extract_diagnostic_next_action
        active = self._active_config()
        rounds = self.state["rounds"]
        diagnostics = self.state.setdefault("diagnostics", [])
        ebpf_degraded = (source["config"].get("trace_profile") == "ebpf"
                         and not comparable([source.get("collector", {})]))
        run_dir = self.jobs.resolve(source["run_id"])
        analysis = read_json(run_dir / "analysis.json")
        run_action = extract_diagnostic_next_action(run_dir, analysis)
        # 1. Check structured CPU contention diagnosis BEFORE analyze_window (even if cache window is empty).
        tried_concurrencies = {
            cfg.get("concurrency", 1)
            for cfg in [self.state["initial"]["config"], *(r["candidate_config"] for r in rounds)]
            if (cfg["policy"], cfg.get("gpu_policy", "gpu_lru"), cfg["cpu_kv_blocks"],
                bool(cfg.get("disable_thinking")))
            == (active["policy"], active.get("gpu_policy", "gpu_lru"), active["cpu_kv_blocks"],
                bool(active.get("disable_thinking")))
        }
        diag_cand, diag_reason, diag_meta = diagnostic_action(
            active, analysis, tried_concurrencies=tried_concurrencies, live=self.options.live, run_action=run_action,
        )
        if diag_reason == "reduce_cpu_kv_blocks_or_disable_offload":
            raise StopTask("completed", diag_reason)
        if diag_cand is not None:
            self._ensure_round_budget()
            step = self._build_round_step(
                source, active, diag_cand, diag_reason, ebpf_degraded,
                diagnostic_trigger=diag_meta, action_kind="concurrency",
            )
            diagnostics.append({
                "kind": "cpu_contention_concurrency_trial",
                "source_run_id": source["run_id"],
                "trigger": diag_meta,
                "action": f"concurrency {active.get('concurrency', 1)} -> {diag_cand['concurrency']}",
                "applied": True,
            })
            self.save()
            return step
        # 2. Normal cache candidate proposal, with 1-shot diagnostic supplement on missing evidence.
        try:
            return self.propose(source, preloaded_analysis=analysis)
        except StopTask as stop:
            if (self.options.live or self.options.strategy != "adaptive_multi"
                    or stop.reason not in ("insufficient_window_evidence", "no_supported_candidate")):
                raise
            already_supplemented = any(
                d.get("source_run_id") == source["run_id"]
                and d.get("kind") in ("resample_window", "pressure_probe")
                for d in diagnostics
            )
            if already_supplemented:
                raise
            if stop.reason == "insufficient_window_evidence":
                self._ensure_round_budget(extra_runs=1)
                resampled = self.measure(deepcopy(active), "diagnostic_resample", len(rounds) + 1, 0)
                diagnostics.append({
                    "kind": "resample_window",
                    "source_run_id": source["run_id"],
                    "probe_run_id": resampled["run_id"],
                    "trigger": "insufficient_window_evidence",
                    "action": "resample_current_config_once",
                    "applied": True,
                })
                self.save()
                return self.propose(resampled)
            if self._screen_enabled():
                raise
            # Legacy recommendation-only / quick exploration path.
            pressure_path = (ROOT / "workloads" / "kv-reuse-pressure.jsonl").resolve()
            current_wl = Path(active["workload_path"])
            if not current_wl.is_absolute():
                current_wl = (ROOT / current_wl).resolve()
            else:
                current_wl = current_wl.resolve()
            if not pressure_path.is_file() or current_wl == pressure_path:
                raise
            self._ensure_round_budget(extra_runs=1)
            probe_cfg = validate_config(dict(active, workload_path=str(pressure_path)))
            probe_snap = self.measure(probe_cfg, "diagnostic_pressure", len(rounds) + 1, 0)
            diagnostics.append({
                "kind": "pressure_probe",
                "source_run_id": source["run_id"],
                "probe_run_id": probe_snap["run_id"],
                "trigger": "no_supported_candidate_low_reuse",
                "action": "run_pressure_workload_for_candidate_selection_only",
                "applied": True,
            })
            self.save()
            return self.propose(source, analysis_source=probe_snap)

    def loop(self):
        state = self.state
        if "initial" not in state:
            state["initial"] = self.measure(self._active_config(), "initial", 0, 0)
            if self.options.quick_explore:
                state["exploration_source_run_id"] = state["initial"]["run_id"]
            self.save()
        if not state["initial"]["request_summary"].get("successful_requests"):
            raise ValueError("Baseline has no successful requests")
        self.check()
        self._check_baseline_output()
        if not self.options.quick_explore and state["initial"]["config"]["requests"] < 100:
            raise StopTask("completed", "insufficient_successful_requests")
        state.setdefault("best_run_ids", [state["initial"]["run_id"]])
        if self.options.quick_explore and not state.get("exploration_source_run_id"):
            state["exploration_source_run_id"] = state["initial"]["run_id"]
            self.save()
        rounds = state["rounds"]
        while True:
            self.check()
            if rounds and not rounds[-1].get("evaluated") and rounds[-1].get("outcome") not in ("accept", "provisional_accept"):
                step = rounds[-1]
                step.update(outcome="running")
                step.pop("reason", None)
            else:
                if len(rounds) >= self.options.max_rounds:
                    self._record_unexecuted(self._compute_remaining_candidates())
                    raise StopTask("completed", "round_budget_reached")
                self._ensure_round_budget()
                source = None
                if self.options.quick_explore and state.get("exploration_source_run_id"):
                    source = self._find_snapshot_by_run_id(state["exploration_source_run_id"])
                if source is None:
                    source = state["initial"]
                    if rounds:
                        previous = rounds[-1]
                        role = "candidate" if previous["outcome"] in ("accept", "provisional_accept") else "baseline"
                        source = previous["pairs"][-1][role]
                step = self.propose_with_diagnostic(source)
            for pair in step["pairs"]:
                for role in pair["order"]:
                    if role not in pair:
                        pair[role] = self.measure(validate_config(step[role + "_config"]), role, step["round"], pair["repeat"])
                        self.save()
                        if self.live and (not pair[role]["output_digest"] or
                                          pair[role]["output_digest"] != state["initial"]["output_digest"]):
                            from tools.live_cache import switch
                            step.update(outcome="inconclusive", reason="output_mismatch", evaluated=True,
                                        applied=switch(self.live.path, self._active_config()["policy"]))
                            raise StopTask("completed", "output_mismatch")
            self.check()
            if self.options.quick_explore:
                decision, reason, eval_details = evaluate_quick_pair(
                    deepcopy(step["pairs"]), self.options.threshold,
                )
                gains = eval_details["ttft_p95_gain_pct"]
                step["exploration_metrics"] = eval_details
                step["evaluation_mode"] = "exploration"
                req_n = step["candidate_config"]["requests"]
                step["sample_limitation"] = (
                    f"短实验探索对照（每组 {req_n} 条请求，{len(step['pairs'])} 对），仅更新暂优配置；"
                    "正式采纳需至少 3 对且每组 ≥ 100 条完整成功请求。"
                )
            else:
                step["evaluation_mode"] = "formal"
                plan = (step.get("selection") or {}).get("screen_plan") or {}
                issues = []
                if plan.get("split"):
                    for pair in step["pairs"]:
                        issue, pair["phase_gains"] = phase_check(
                            self._requests(pair["baseline"]), self._requests(pair["candidate"]), plan)
                        if issue:
                            issues.append(issue)
                            if issue == "phase_evidence_missing":
                                pair["phase_missing"] = True
                if self._balanced():
                    decision, reason, gains = evaluate_pairs(step["pairs"], self.options.threshold, balanced=True)
                    if reason.startswith("composite_"):
                        for pair in step["pairs"]:
                            pair["components"] = score_pair(pair)
                        scores = [pair["components"]["score"] for pair in step["pairs"]]
                        step.update(median_score_pct=median(scores), positive_pairs=sum(s > 1e-9 for s in scores))
                else:
                    decision, reason, gains = self.policy.evaluate(deepcopy(step["pairs"]), self.options.threshold)
                    if issues and decision == "accept":
                        reason = issues[0]
                        decision = "rollback" if reason == "phase_ttft_regression" else "inconclusive"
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
            if decision not in ("accept", "provisional_accept", "rollback", "inconclusive", "stop"):
                raise ValueError("Unknown strategy decision")
            if self.live:
                from tools.live_cache import switch
                selected = step["candidate_config"] if decision in ("accept", "provisional_accept") else self._active_config()
                step["applied"] = switch(self.live.path, selected["policy"])
            base_runs = [p["baseline"] for p in step["pairs"] if "baseline" in p]
            cand_runs = [p["candidate"] for p in step["pairs"] if "candidate" in p]
            base_ref = {
                "client_ttft_ms_p95": _mean_metric(base_runs, "client_ttft_ms_p95"),
                "successful_output_tokens_per_second": _mean_metric(base_runs, "successful_output_tokens_per_second"),
                "successful_requests_per_second": _mean_metric(base_runs, "successful_requests_per_second"),
            }
            step["vs_baseline"] = _relative_delta(base_ref, cand_runs)
            step["vs_initial"] = _relative_delta(state["initial"].get("request_summary"), cand_runs)
            step.update(outcome=decision, reason=reason, paired_ttft_p95_gain_pct=gains, evaluated=True)
            if decision == "accept":
                state["best_config"] = step["candidate_config"]
                state["best_run_ids"] = [r["run_id"] for r in cand_runs]
            elif decision == "provisional_accept":
                state["exploration_config"] = step["candidate_config"]
                state["provisional_config"] = step["candidate_config"]
                state["exploration_source_run_id"] = step["pairs"][-1]["candidate"]["run_id"]
                state["provisional_run_id"] = step["pairs"][-1]["candidate"]["run_id"]
            elif self.options.quick_explore:
                # Retain round baseline if valid; otherwise preserve the previous valid evidence run.
                last_base = step["pairs"][-1].get("baseline")
                if self._snapshot_is_valid(last_base):
                    state["exploration_source_run_id"] = last_base["run_id"]
                if reason not in (
                    "exploration_gain_below_threshold",
                    "output_mismatch",
                    "ebpf_quality_degraded_exploration_only",
                    "output_incomplete_or_truncated",
                    "incomplete_successful_requests",
                    "key_metrics_unavailable",
                    "candidate_failed_slo",
                    "candidate_host_memory_below_floor",
                    "candidate_host_memory_unobserved",
                    "no_gpu_eviction_observed",
                    "gpu_policy_unverified",
                ):
                    raise StopTask("completed", reason)
            elif not (self.policy.continue_on_rejection and
                      (decision == "rollback" or reason in (
                          "output_mismatch",
                          "ebpf_quality_degraded_exploration_only",
                      ))):
                raise StopTask("completed", reason)
            self.save()

    def _run(self, lease, background):
        try:
            try:
                self.loop()
            except StopTask as stop:
                if stop.reason in ("experiment_budget_reached", "time_budget_reached", "round_budget_reached",
                                   "screen_no_eligible_candidate", "screen_no_gain"):
                    self._record_unexecuted(self._compute_remaining_candidates())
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
                        self._closing_live = live
                if live is not None:
                    try:
                        term_timeout = self._SHUTDOWN_WAIT_TIMEOUT if self._shutdown.is_set() else 22
                        live.close(force=self._shutdown.is_set(), term_timeout=term_timeout)
                    finally:
                        with self._state_lock:
                            if self._closing_live is live:
                                self._closing_live = None
                with locked(self.path.parent):
                    state = self.state
                    if (self.path.parent / "cancel.flag").exists():
                        state.update(status="cancelled", stop_reason="user_cancelled")
                    if state["rounds"] and state["rounds"][-1]["outcome"] == "running":
                        state["rounds"][-1].update(
                            outcome="paused" if state["status"] == "paused" else "incomplete",
                            reason=state.get("stop_reason") or state.get("status"),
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
