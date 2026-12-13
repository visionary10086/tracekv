"""Local policy control and a single model lifetime per optimization session."""
import json
import multiprocessing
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
                if execute(out, cfg, live):
                    raise RuntimeError(json.loads((out / "manifest.json").read_text()).get("error", "Window failed"))
                pipe.send((live["socket"], None))
        except EOFError:
            return
        except Exception as exc:
            pipe.send((None, str(exc)))
        finally:
            stop_server(live["server"])
            pipe.close()


class LiveSession:
    def __init__(self):
        ctx = multiprocessing.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker, args=(child,))
        self.proc.start()
        child.close()
        self.path = None

    def measure(self, out, check):
        self.pipe.send(out)
        while not self.pipe.poll(.2):
            try:
                check(between_runs=False)
            except BaseException:
                (out / "cancel.flag").touch()
                if json.loads((out / "manifest.json").read_text()).get("runner_ready"):
                    self.proc.terminate()
                raise
        self.path, error = self.pipe.recv()
        if error:
            raise RuntimeError(error)
        manifest = json.loads((out / "manifest.json").read_text())
        return manifest["live_policy"]

    def close(self):
        try:
            self.pipe.send(None)
        except OSError:
            pass
        self.pipe.close()
        self.proc.join(25)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(10)
