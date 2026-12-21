"""Local policy control and a single model lifetime per optimization session."""
from contextlib import nullcontext
import json
import multiprocessing
import os
import shutil
import signal
import socket
import tempfile
import threading
import time
from pathlib import Path

from contracts.cache import CPU_POLICIES, GPU_POLICIES


def engine_signature(cfg):
    """Return structural vLLM engine settings; changes require an engine restart."""
    return (
        cfg.get("model_path"),
        cfg.get("backend", "vllm"),
        cfg.get("served_name", "tracekv-model"),
        cfg.get("vllm_version", "0.11.2"),
        cfg.get("gpu_kv_blocks"),
        cfg.get("cpu_kv_blocks", 0),
        cfg.get("policy") == "gpu_only",
        cfg.get("max_model_len"),
        cfg.get("max_num_seqs"),
        cfg.get("port"),
        bool(cfg.get("batch_invariant", False)),
        cfg.get("seed", 0),
    )


def serve_policy(path, manager):
    # The parent owns the private 0700 socket directory.
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(path)
    listener.listen(4)

    def serve():
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            with conn:
                conn.settimeout(2)
                try:
                    raw = conn.makefile("rb").readline(4096).decode("utf-8").strip()
                    try:
                        if raw.startswith("{"):
                            req = json.loads(raw)
                            if not isinstance(req, dict):
                                raise ValueError("Policy request must be a JSON object")
                            algorithm = req.get("algorithm")
                            reset_cache = req.get("reset_cache", False)
                            if not isinstance(reset_cache, bool):
                                raise ValueError("reset_cache must be a boolean")
                            if reset_cache:
                                reply = manager.switch_policy(algorithm, reset_cache=True)
                            else:
                                reply = manager.switch_policy(algorithm)
                        else:
                            reply = manager.switch_policy(raw)
                    except BlockingIOError:
                        reply = {"busy": True}
                    except (ValueError, RuntimeError, TypeError, json.JSONDecodeError) as exc:
                        reply = {"error": str(exc)}
                    conn.sendall(json.dumps(reply).encode("utf-8"))
                except (OSError, UnicodeError):
                    continue

    threading.Thread(target=serve, daemon=True, name="tracekv-policy").start()
    return listener


def serve_gpu_policy(path, controller):
    # The parent owns the private 0700 socket directory.
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(path)
    listener.listen(4)

    def serve():
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            with conn:
                conn.settimeout(2)
                try:
                    raw = conn.makefile("rb").readline(4096).decode("utf-8").strip()
                    try:
                        if raw.startswith("{"):
                            req = json.loads(raw)
                            if not isinstance(req, dict):
                                raise ValueError("GPU policy request must be a JSON object")
                            action = req.get("action", "switch")
                            if action == "status":
                                reply = controller.gpu_policy_status()
                            elif action == "switch":
                                gpu_policy = req.get("gpu_policy")
                                reset_cache = req.get("reset_cache", True)
                                if not isinstance(reset_cache, bool):
                                    raise ValueError("reset_cache must be a boolean")
                                reply = controller.switch_gpu_policy(gpu_policy, reset_cache=reset_cache)
                            else:
                                raise ValueError(f"Unsupported GPU control action: {action}")
                        elif raw == "status":
                            reply = controller.gpu_policy_status()
                        else:
                            reply = controller.switch_gpu_policy(raw, reset_cache=True)
                    except BlockingIOError:
                        reply = {"busy": True}
                    except (ValueError, RuntimeError, TypeError, json.JSONDecodeError) as exc:
                        reply = {"error": str(exc)}
                    conn.sendall(json.dumps(reply).encode("utf-8"))
                except (OSError, UnicodeError):
                    continue

    threading.Thread(target=serve, daemon=True, name="tracekv-gpu-policy").start()
    return listener


def switch(path, policy, *, reset_cache=False, timeout=10.0):
    algorithm = CPU_POLICIES[policy]
    payload = (json.dumps({"algorithm": algorithm, "reset_cache": bool(reset_cache)}) + "\n").encode("utf-8")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(3)
            client.connect(path)
            client.sendall(payload)
            with client.makefile("rb") as stream:
                reply = json.loads(stream.read(4096))
        if reply.get("busy"):
            time.sleep(.05)
            continue
        if reply.get("algorithm") != algorithm:
            raise RuntimeError(reply.get("error", "Cache policy was not acknowledged"))
        if reset_cache and not reply.get("cache_reset"):
            raise RuntimeError(reply.get("error", "CPU cache reset was not acknowledged"))
        return reply
    raise TimeoutError("KV transfers did not drain before the switch deadline")


def switch_gpu(path, gpu_policy, *, reset_cache=True, timeout=10.0):
    if gpu_policy not in GPU_POLICIES:
        raise ValueError(f"Unsupported GPU cache policy: {gpu_policy}")
    payload = (json.dumps({
        "action": "switch",
        "gpu_policy": gpu_policy,
        "reset_cache": bool(reset_cache),
    }) + "\n").encode("utf-8")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(3)
            client.connect(path)
            client.sendall(payload)
            with client.makefile("rb") as stream:
                reply = json.loads(stream.read(4096))
        if reply.get("busy"):
            time.sleep(.05)
            continue
        if reply.get("gpu_policy") != gpu_policy:
            raise RuntimeError(reply.get("error", "GPU cache policy was not acknowledged"))
        if reset_cache and not reply.get("cache_reset"):
            raise RuntimeError(reply.get("error", "GPU cache reset was not acknowledged"))
        return reply
    raise TimeoutError("GPU KV blocks did not drain before the switch deadline")


def gpu_status(path, *, timeout=3.0):
    payload = (json.dumps({"action": "status"}) + "\n").encode("utf-8")
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(timeout)
        client.connect(path)
        client.sendall(payload)
        with client.makefile("rb") as stream:
            reply = json.loads(stream.read(4096))
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply


def _unlink_live_sockets(live):
    for key in ("socket", "cpu_socket", "gpu_socket"):
        sock = live.get(key)
        if sock:
            try:
                Path(sock).unlink(missing_ok=True)
            except OSError:
                pass


def _worker(pipe, socket_dir=None):
    def _on_terminate(signum, _frame):
        raise SystemExit(128 + signum)

    def _install_worker_signals():
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, _on_terminate)

    _install_worker_signals()
    from tools.run_experiment import execute, stop_server, validate_config
    from app.runtime import PortLease
    owned_tmp = None
    if socket_dir is None:
        owned_tmp = tempfile.TemporaryDirectory(prefix="tracekv-live-")
        tmp = owned_tmp.name
    else:
        tmp = str(socket_dir)
        Path(tmp).mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(tmp, 0o700)
    cpu_sock = str(Path(tmp) / "policy.sock")
    gpu_sock = str(Path(tmp) / "gpu_policy.sock")
    live = {
        "socket": cpu_sock,
        "cpu_socket": cpu_sock,
        "gpu_socket": gpu_sock,
        "server": None,
        "signature": None,
        "port_num": None,
    }
    pending_error = None
    try:
        while True:
            out = pipe.recv()
            if out is None:
                return
            cfg = validate_config(json.loads((out / "manifest.json").read_text(encoding="utf-8"))["config"])
            if cfg.get("backend") == "llama_cpp":
                raise ValueError("Live sessions require the vLLM backend")
            if cfg.get("policy") not in ("gpu_only", *CPU_POLICIES):
                raise ValueError("Unsupported cache policy for live session")
            sig = engine_signature(cfg)
            if live["server"] is not None:
                server_dead = live["server"].poll() is not None
                if server_dead or live.get("signature") != sig:
                    stop_server(live.get("server"))
                    live["server"] = None
                    live["signature"] = None
                    live.pop("command", None)
                    live.pop("dir", None)
                    _unlink_live_sockets(live)
                    if live.get("port") is not None and live.get("port_num") != cfg.get("port"):
                        live["port"].release()
                        live["port"] = None
                        live["port_num"] = None
            if live["server"] is None:
                _unlink_live_sockets(live)
                if live.get("port") is None:
                    live["port"] = PortLease(cfg["port"]).acquire(out.name)
                    live["port_num"] = cfg["port"]
                if live.get("gpu") is None:
                    live["gpu"] = PortLease("managed-gpu").acquire(out.name)
                live["dir"] = out / "server"
                live.pop("command", None)
            try:
                rc = execute(out, cfg, live)
            finally:
                _install_worker_signals()
            if rc:
                raise RuntimeError(json.loads((out / "manifest.json").read_text(encoding="utf-8")).get("error", "Window failed"))
            if live["server"] is not None:
                live["signature"] = sig
            pipe.send((live["socket"], None))
    except (EOFError, SystemExit, KeyboardInterrupt):
        return
    except Exception as exc:
        pending_error = str(exc)
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, signal.SIG_IGN)
        try:
            stop_server(live.get("server"))
            _unlink_live_sockets(live)
        finally:
            for key in ("gpu", "port"):
                lease = live.get(key)
                if lease is not None:
                    try:
                        lease.release()
                    except Exception:
                        pass
            if pending_error is not None:
                try:
                    pipe.send((None, pending_error))
                except (OSError, BrokenPipeError, EOFError):
                    pass
            try:
                pipe.close()
            except Exception:
                pass
            if owned_tmp is not None:
                try:
                    owned_tmp.cleanup()
                except Exception:
                    pass
            else:
                shutil.rmtree(tmp, ignore_errors=True)


def _kill_recorded_server(out, wait_timeout=2.0):
    if out is None:
        return False
    try:
        from app.runtime import alive
        manifest = json.loads((Path(out) / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            return False
        server_pid = manifest.get("server_pid")
        server_identity = manifest.get("server_identity")
        if not (server_pid and isinstance(server_identity, dict)
                and server_identity.get("pid") == server_pid and alive(server_identity)):
            return False
        pgid = os.getpgid(server_pid)
        if pgid != os.getpgid(0):
            os.killpg(pgid, signal.SIGKILL)
        else:
            os.kill(server_pid, signal.SIGKILL)
        deadline = time.monotonic() + max(0.0, float(wait_timeout))
        while time.monotonic() < deadline and alive(server_identity):
            time.sleep(0.02)
        return True
    except (OSError, ValueError, ProcessLookupError):
        return False


def _cleanup_live_tmp_dir(path):
    if path is None:
        return
    try:
        candidate = Path(path)
        if not candidate.name.startswith("tracekv-live-"):
            return
        if candidate.parent.resolve() != Path(tempfile.gettempdir()).resolve():
            return
        shutil.rmtree(candidate, ignore_errors=True)
    except OSError:
        pass


class LiveSession:
    def __init__(self):
        ctx = multiprocessing.get_context("spawn")
        self._lock = threading.Lock()
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="tracekv-live-"))
        os.chmod(self._tmp_dir, 0o700)
        self.pipe, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker, args=(child, str(self._tmp_dir)))
        self.proc.start()
        child.close()
        self.path = None
        self.cpu_socket = str(self._tmp_dir / "policy.sock")
        self.gpu_socket = str(self._tmp_dir / "gpu_policy.sock")
        self.active_out = None
        self._outs = []
        self._pipe_closed = False

    def _record_out(self, out):
        self.active_out = out
        outs = getattr(self, "_outs", None)
        if outs is None:
            outs = []
            self._outs = outs
        if out not in outs:
            outs.append(out)

    def _cleanup_resources(self):
        seen = []
        active_out = getattr(self, "active_out", None)
        if active_out is not None:
            seen.append(active_out)
        for item in reversed(getattr(self, "_outs", ()) or ()):
            if item not in seen:
                seen.append(item)
        for out in seen:
            _kill_recorded_server(out)
        _cleanup_live_tmp_dir(getattr(self, "_tmp_dir", None))
        sock_path = getattr(self, "path", None)
        if sock_path:
            _cleanup_live_tmp_dir(Path(sock_path).parent)

    def measure(self, out, check):
        self._record_out(out)
        try:
            self.pipe.send(out)
            while not self.pipe.poll(.2):
                if not self.proc.is_alive() and not self.pipe.poll(0):
                    raise RuntimeError(f"Live cache worker exited unexpectedly (exitcode={self.proc.exitcode})")
                try:
                    check(between_runs=False)
                except BaseException:
                    try:
                        (Path(out) / "cancel.flag").touch()
                    except OSError:
                        pass
                    try:
                        manifest_data = json.loads((Path(out) / "manifest.json").read_text(encoding="utf-8"))
                        if isinstance(manifest_data, dict) and manifest_data.get("runner_ready"):
                            self.proc.terminate()
                    except (OSError, ValueError):
                        pass
                    if not self.proc.is_alive():
                        self._cleanup_resources()
                    raise
            self.path, error = self.pipe.recv()
            if self.path:
                self.cpu_socket = self.path
            if error:
                if not self.proc.is_alive():
                    self._cleanup_resources()
                raise RuntimeError(error)
            manifest = json.loads((Path(out) / "manifest.json").read_text(encoding="utf-8"))
            return manifest.get("live_policy", manifest.get("gpu_cache"))
        except (EOFError, OSError):
            try:
                self.proc.join(1)
            except Exception:
                pass
            self._cleanup_resources()
            raise
        except RuntimeError:
            if not self.proc.is_alive():
                try:
                    self.proc.join(1)
                except Exception:
                    pass
                self._cleanup_resources()
            raise

    def close(self, *, force=False, timeout=25, term_timeout=22):
        lock = getattr(self, "_lock", None)
        with (lock if lock is not None else nullcontext()):
            if not getattr(self, "_pipe_closed", False):
                self._pipe_closed = True
                try:
                    self.pipe.send(None)
                except (OSError, ValueError):
                    pass
                try:
                    self.pipe.close()
                except (OSError, ValueError):
                    pass
            try:
                if force:
                    if self.proc.is_alive():
                        active_out = getattr(self, "active_out", None)
                        if active_out is not None:
                            try:
                                (Path(active_out) / "cancel.flag").touch()
                            except OSError:
                                pass
                        self.proc.terminate()
                        self.proc.join(term_timeout)
                else:
                    self.proc.join(timeout)
                    if self.proc.is_alive():
                        self.proc.terminate()
                        self.proc.join(term_timeout)
                if self.proc.is_alive():
                    self.proc.kill()
                    self.proc.join(5)
                else:
                    self.proc.join(1)
            finally:
                # Always run fallback cleanup even if _worker exited early (OOM/SIGKILL/crash).
                self._cleanup_resources()
