"""Local policy control and a single model lifetime per optimization session."""
import json
import multiprocessing
import os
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


def _worker(pipe):
    def _on_terminate(signum, _frame):
        raise SystemExit(128 + signum)

    def _install_worker_signals():
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, _on_terminate)

    _install_worker_signals()
    from tools.run_experiment import execute, stop_server, validate_config
    from app.runtime import PortLease
    with tempfile.TemporaryDirectory(prefix="tracekv-live-") as tmp:
        live = {"socket": str(Path(tmp) / "policy.sock"), "server": None}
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
            try:
                pipe.send((None, str(exc)))
            except (OSError, BrokenPipeError, EOFError):
                pass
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
                try:
                    pipe.close()
                except Exception:
                    pass


def _kill_recorded_server(out):
    if out is None:
        return
    try:
        from app.runtime import alive
        manifest = json.loads((Path(out) / "manifest.json").read_text(encoding="utf-8"))
        server_pid = manifest.get("server_pid")
        if server_pid and alive(manifest.get("server_identity")):
            pgid = os.getpgid(server_pid)
            if pgid != os.getpgid(0):
                os.killpg(pgid, signal.SIGKILL)
            else:
                os.kill(server_pid, signal.SIGKILL)
    except (OSError, ValueError, ProcessLookupError):
        pass


class LiveSession:
    def __init__(self):
        ctx = multiprocessing.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker, args=(child,))
        self.proc.start()
        child.close()
        self.path = None
        self.active_out = None

    def measure(self, out, check):
        self.active_out = out
        self.pipe.send(out)
        while not self.pipe.poll(.2):
            try:
                check(between_runs=False)
            except BaseException:
                try:
                    (out / "cancel.flag").touch()
                except OSError:
                    pass
                try:
                    if json.loads((out / "manifest.json").read_text()).get("runner_ready"):
                        self.proc.terminate()
                except (OSError, ValueError):
                    pass
                raise
        self.path, error = self.pipe.recv()
        if error:
            raise RuntimeError(error)
        manifest = json.loads((out / "manifest.json").read_text())
        return manifest["live_policy"]

    def close(self, *, force=False, timeout=25, term_timeout=10):
        try:
            self.pipe.send(None)
        except OSError:
            pass
        try:
            self.pipe.close()
        except OSError:
            pass
        if force:
            if self.proc.is_alive():
                if self.active_out is not None:
                    try:
                        (Path(self.active_out) / "cancel.flag").touch()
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
            _kill_recorded_server(self.active_out)
            self.proc.kill()
            self.proc.join(5)
