"""Single-process job supervisor. Every API run owns its inference process."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from contracts.schema import utc_now
from engine.llamacpp import is_gguf
from app.runtime import alive, signal_verified, port_busy
from app.monitor_data import metadata
from tools.run_experiment import ROOT, create_run, validate_config, write_json

ARTIFACTS = {
    "diagnosis_record.json", "report.html",
    "decision_record.json", "kv_monitoring.json", "next_detection.json", "monitoring_profile.json",
    "manifest.json", "requests.jsonl", "request_summary.json", "analysis.json", "warmup.jsonl",
    "report.md", "snapshots.jsonl", "aligned_snapshots.jsonl", "kv_samples.jsonl", "kv_block_events.jsonl",
    "gpu_samples.jsonl", "system_samples.jsonl", "kv_transfers.jsonl", "kv_cpu_occupancy.jsonl",
    "summary.json", "bottleneck_diagnosis.json", "telemetry_summary.json", "sched_events.jsonl", "sched_summary.json", "stage_summary.json",
    "logs/runner.log", "logs/server-launcher.log", "server/server.log",
}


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


class Jobs:
    _CLOSE_WAIT_TIMEOUT = 40.0
    def __init__(self, result_root):
        self.root = Path(result_root).resolve()
        self.lock = threading.Lock()
        self.process = None
        self.active_id = None
        self.reservation = None

    def resolve(self, name):
        if not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in name):
            raise ValueError("Invalid run_id")
        target = self.root / name
        if target.is_symlink() or target.resolve().parent != self.root or not target.is_dir():
            raise FileNotFoundError(name)
        return target

    def model_roots(self):
        primary = Path(os.environ.get("TRACEKV_MODEL_ROOT", "/opt/tracekv/models")).resolve()
        roots = [primary]
        if "TRACEKV_MODEL_ROOT" not in os.environ and not primary.is_dir():
            home_models = (Path.home() / "tracekv-models").resolve()
            if home_models.is_dir() and home_models not in roots:
                roots.append(home_models)
        extra_env = os.environ.get("TRACEKV_EXTRA_MODEL_ROOTS", "")
        for part in extra_env.split(":"):
            if part.strip():
                p = Path(part.strip()).resolve()
                if p not in roots:
                    roots.append(p)
        repo_models = (ROOT / "models").resolve()
        if repo_models.is_dir() and repo_models not in roots:
            roots.append(repo_models)
        return roots

    def models(self, roots=None):
        found = []
        seen = set()
        for root in (self.model_roots() if roots is None else roots):
            try:
                if not root.is_dir():
                    continue
                children = sorted(root.iterdir())
            except OSError:
                continue
            # Keep directory models first so adding GGUF does not switch the default.
            directories = []
            for p in children:
                try:
                    if p.is_dir():
                        directories.append(p)
                except OSError:
                    continue
            candidates = [p for p in directories if (p / "config.json").is_file()]
            for folder in [root, *directories]:
                try:
                    ggufs = sorted(folder.glob("*.[gG][gG][uU][fF]"))
                except OSError:
                    continue
                candidates.extend(p for p in ggufs
                                  if p.resolve().is_relative_to(root) and is_gguf(p))
            for candidate in candidates:
                resolved = str(candidate.resolve())
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(resolved)
        return found

    def validate_paths(self, cfg):
        model_path = cfg.get("model_path")
        workload_path = cfg.get("workload_path")
        if not isinstance(model_path, str) or not model_path.strip():
            raise ValueError("Select a model from the configured model root")
        if not isinstance(workload_path, str) or not workload_path.strip():
            raise ValueError("Workload must be inside the repository workloads directory")
        if str(Path(model_path).resolve()) not in self.models():
            raise ValueError("Select a model from the configured model root")
        workload_root = (ROOT / "workloads").resolve()
        candidate = Path(workload_path)
        if not candidate.is_absolute():
            candidate = ROOT / candidate
        if not candidate.resolve().is_relative_to(workload_root):
            raise ValueError("Workload must be inside the repository workloads directory")

    def start(self, config, comparison_id=None, reservation=None, recommendation=None, optimization_id=None):
        cfg = validate_config(config, check_paths=False)
        self.validate_paths(cfg)
        cfg = validate_config(cfg)
        with self.lock:
            if self.reservation is not None and self.reservation != reservation:
                raise RuntimeError("An automatic comparison owns the experiment queue")
            if self.process is not None and self.process.poll() is None:
                raise RuntimeError("An experiment is already running")
            if any(run.get("status") == "running" for run in self.list()) or port_busy(cfg["port"]):
                raise RuntimeError("A verified experiment already owns the inference resource")
            if sys.platform != "linux":
                raise ValueError("Start experiments from Linux")
            out, manifest = create_run(cfg, self.root, origin="platform", comparison_id=comparison_id,
                                       recommendation=recommendation, optimization_id=optimization_id)
            name = manifest["run_id"]
            try:
                with (out / "logs/runner.log").open("w") as log:
                    self.process = subprocess.Popen(
                        [sys.executable, "-m", "tools.run_experiment", "--run-dir", str(out)],
                        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            except OSError as exc:
                manifest.update(status="failed", phase="finished", error=str(exc), finished_at_utc=utc_now())
                write_json(out / "manifest.json", manifest)
                raise
            self.active_id = name
            return manifest

    def stop(self, name):
        with self.lock:
            try:
                out = self.resolve(name)
                manifest = json.loads((out / "manifest.json").read_text())
            except (OSError, ValueError) as exc:
                raise ValueError("Experiment not found") from exc
            if manifest.get("status") != "running":
                raise ValueError("Experiment has already ended")
            owned = self.active_id == name and self.process is not None and self.process.poll() is None
            external = alive(manifest.get("runner_identity"))
            if not owned and not external:
                raise ValueError("No verified running process belongs to this run_id")
            (out / "cancel.flag").touch()
            if owned and manifest.get("runner_ready"):
                try:
                    self.process.send_signal(signal.SIGTERM)
                except ProcessLookupError as exc:
                    raise ValueError("Experiment has already ended") from exc
            elif external:
                try:
                    signal_verified(manifest["runner_identity"])
                except (OSError, RuntimeError) as exc:
                    raise ValueError(str(exc)) from exc
            return {"run_id": name, "status": "stopping"}

    def list(self):
        runs = []
        if not self.root.exists():
            return runs
        for folder in sorted(self.root.iterdir(), reverse=True):
            if folder.name.startswith(".") or folder.is_symlink() or not folder.is_dir():
                continue
            try:
                manifest = metadata(folder / "manifest.json")
                if isinstance(manifest, dict) and isinstance(manifest.get("config"), dict) and "policy" in manifest["config"]:
                    is_running = manifest.get("status") == "running"
                    owned = is_running and self.active_id == folder.name and self.process is not None and self.process.poll() is None
                    external = is_running and not owned and alive(manifest.get("runner_identity"))
                    manifest["can_stop"] = bool(is_running and (owned or external))
                    manifest["process_status"] = "verified" if owned or external else "not_running_or_unknown"
                    if is_running and not owned and not external:
                        manifest["status"] = "orphaned"
                        manifest["error"] = "No matching process identity; inspect saved logs. No PID was adopted."
                    if manifest.get("status")=="running" and (folder/"cancel.flag").exists():
                        manifest["phase"]="stopping"
                        manifest["can_stop"]=False
                    runs.append(manifest)
                    if len(runs) == 100:
                        break
            except (OSError, ValueError):
                continue
        return runs

    def close(self, timeout=None):
        wait_timeout = self._CLOSE_WAIT_TIMEOUT if timeout is None else timeout
        with self.lock:
            process = self.process
            active_id = self.active_id
        if not process:
            return
        run_dir = (self.root / active_id) if active_id else None
        if process.poll() is None:
            if run_dir and run_dir.is_dir():
                try:
                    (run_dir / "cancel.flag").touch()
                except OSError:
                    pass
            signaled = False
            deadline = time.monotonic() + max(0.0, float(wait_timeout))
            while process.poll() is None:
                if not signaled:
                    ready = False
                    if run_dir:
                        try:
                            manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
                            ready = bool(manifest.get("runner_ready"))
                        except (OSError, ValueError):
                            ready = False
                    else:
                        ready = True
                    if ready:
                        try:
                            process.send_signal(signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                        signaled = True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                if signaled:
                    try:
                        process.wait(timeout=remaining)
                    except subprocess.TimeoutExpired:
                        break
                else:
                    time.sleep(min(0.05, remaining))
            if process.poll() is None:
                if run_dir:
                    try:
                        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
                        server_pid = manifest.get("server_pid")
                        if server_pid and alive(manifest.get("server_identity")):
                            pgid = os.getpgid(server_pid)
                            if pgid != os.getpgid(0):
                                os.killpg(pgid, signal.SIGKILL)
                            else:
                                os.kill(server_pid, signal.SIGKILL)
                    except (OSError, ValueError, ProcessLookupError):
                        pass
                _kill_process_group(process, signal.SIGKILL)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
