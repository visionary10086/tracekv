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

from contracts.cache import CPU_POLICIES


def serve_policy(path, manager):
    # The parent owns the private 0700 socket directory.
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(path)
    listener.listen(1)

    def serve():
        while True:
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(2)
                try:
                    algorithm = conn.makefile("rb").readline(64).decode().strip()
                    try:
                        reply = manager.switch_policy(algorithm)
                    except BlockingIOError:
                        reply = {"busy": True}
                    except (ValueError, RuntimeError) as exc:
                        reply = {"error": str(exc)}
                    conn.sendall(json.dumps(reply).encode())
                except (OSError, UnicodeError):
                    continue

    threading.Thread(target=serve, daemon=True, name="tracekv-policy").start()


def switch(path, policy):
    algorithm = CPU_POLICIES[policy]
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(3)
            client.connect(path)
            client.sendall((algorithm + "\n").encode())
            with client.makefile("rb") as stream:
                reply = json.loads(stream.read(4096))
        if reply.get("busy"):
            time.sleep(.05)
            continue
        if reply.get("algorithm") != algorithm:
            raise RuntimeError(reply.get("error", "Cache policy was not acknowledged"))
        return reply
    raise TimeoutError("KV transfers did not drain before the switch deadline")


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
    live = {"socket": str(Path(tmp) / "policy.sock"), "server": None}
    pending_error = None
    try:
        while True:
            out = pipe.recv()
            if out is None:
                return
            cfg = validate_config(json.loads((out / "manifest.json").read_text())["config"])
            fixed = {k: v for k, v in cfg.items() if k != "policy"}
            if cfg["policy"] not in CPU_POLICIES or fixed != live.setdefault("fixed", fixed):
                raise ValueError("Live sessions require identical settings except CPU policy")
            if live["server"] is None:
                live["port"] = PortLease(cfg["port"]).acquire(out.name)
                live["gpu"] = PortLease("managed-gpu").acquire(out.name)
                live["dir"] = out / "server"
            try:
                rc = execute(out, cfg, live)
            finally:
                _install_worker_signals()
            if rc:
                raise RuntimeError(json.loads((out / "manifest.json").read_text()).get("error", "Window failed"))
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
        self.pipe, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker, args=(child, str(self._tmp_dir)))
        self.proc.start()
        child.close()
        self.path = None
        self.active_out = None
        self._outs = []
        self._leases = []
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
        leases = getattr(self, "_leases", None)
        if leases:
            for lease in list(leases):
                try:
                    lease.release()
                except Exception:
                    pass
            leases.clear()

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
                        if json.loads((Path(out) / "manifest.json").read_text(encoding="utf-8")).get("runner_ready"):
                            self.proc.terminate()
                    except (OSError, ValueError):
                        pass
                    if not self.proc.is_alive():
                        self._cleanup_resources()
                    raise
            self.path, error = self.pipe.recv()
            if error:
                if not self.proc.is_alive():
                    self._cleanup_resources()
                raise RuntimeError(error)
            manifest = json.loads((Path(out) / "manifest.json").read_text(encoding="utf-8"))
            return manifest["live_policy"]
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
