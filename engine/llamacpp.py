"""Local llama.cpp GGUF inference and native Prometheus metrics."""
import math
import os
from pathlib import Path
import re
import sysconfig
import time
import urllib.request

DEFAULT_SERVER = "/opt/tracekv/runtimes/llama-b12359/llama-b12359/llama-server"


def is_gguf(path):
    if path.suffix.lower() != ".gguf" or not path.is_file():
        return False
    try:
        with path.open("rb") as stream:
            return stream.read(4) == b"GGUF"
    except OSError:
        return False


def launch_command(cfg, host, env):
    binary = Path(os.environ.get("TRACEKV_LLAMA_SERVER", DEFAULT_SERVER)).resolve()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError(f"llama-server unavailable: {binary}. Check TRACEKV_LLAMA_SERVER.")
    # The local CUDA release ships its libraries alongside the server archive.
    base = binary.parent
    libs = [base, base.parent / "cudart-llama-b12359-bin-ubuntu-cuda-12.8-x64",
            Path(sysconfig.get_path("purelib")) / "torch/lib"]
    paths = [str(p) for p in libs if p.is_dir()]
    if env.get("LD_LIBRARY_PATH"):
        paths.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(paths)
    slots = cfg["concurrency"]
    return [str(binary), "--model", str(Path(cfg["model_path"]).resolve()), "--alias", cfg["served_name"],
            "--host", host, "--port", str(cfg["port"]),
            "--ctx-size", str(cfg["max_model_len"] * slots), "--parallel", str(slots),
            "--gpu-layers", "99", "--fit", "off", "--threads", "4", "--threads-batch", "4",
            "--batch-size", "256", "--ubatch-size", "128", "--metrics", "--jinja",
            "--reasoning", "off", "--reasoning-budget", "0", "--no-context-shift",
            "--cache-ram", "0", "--no-cache-idle-slots"]


METRIC = re.compile(r'^llamacpp:([a-z0-9_]+)(?:\{[^}]*\})?\s+(\S+)')


def parse_metrics(body):
    values = {}
    for line in body.splitlines():
        match = METRIC.match(line)
        if not match:
            continue
        try:
            value = float(match[2])
        except ValueError:
            continue
        if math.isfinite(value) and value >= 0:
            values.setdefault(match[1], []).append(value)
    return {key: items[0] for key, items in values.items() if len(items) == 1}


class LlamaCppAdapter:
    name = "llama_cpp"

    def __init__(self, url):
        self.url = url
        self.previous = None
        self.last_sample_monotonic = self.last_window_ms = None
        self.last_histograms = []
        self.last_series = []

    def sample(self):
        with urllib.request.urlopen(self.url, timeout=2) as response:
            current = parse_metrics(response.read().decode("utf-8"))
        now = time.monotonic()
        if self.last_sample_monotonic is not None:
            self.last_window_ms = max(1, round((now - self.last_sample_monotonic) * 1000))
        self.last_sample_monotonic = now
        self.last_counters = {k: v for k, v in current.items() if k.endswith("_total")}
        previous = self.previous or {}
        self.last_deltas = {k: v - previous[k] for k, v in self.last_counters.items()
                            if k in previous and v >= previous[k]}
        self.previous = self.last_counters

        def count(name):
            value = current.get(name)
            return int(value) if value is not None and value.is_integer() else None

        return {"usage_ratio": None, "prefix_hit_ratio": None,
                "running_requests": count("requests_processing"),
                "waiting_requests": count("requests_deferred"), "engine_metrics": current}
