"""Version-checked Linux vLLM launcher. Does not install or upgrade anything."""
import argparse
import importlib.metadata
import ipaddress
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
from datetime import datetime, timezone


def loopback_host():
    value = os.environ.get("TRACEKV_LOOPBACK_HOST", "127.0.0.1")
    try:
        address = ipaddress.IPv4Address(value)
    except ipaddress.AddressValueError as exc:
        raise ValueError("TRACEKV_LOOPBACK_HOST must be an IPv4 loopback address") from exc
    if not address.is_loopback:
        raise ValueError("TRACEKV_LOOPBACK_HOST must be an IPv4 loopback address")
    return str(address)


def cpu_lru_config(cpu_blocks, output, eviction_policy="lru", seed=0):
    return {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "num_cpu_blocks": cpu_blocks,
            "eviction_policy": "lru",
            "tracekv_eviction_policy": eviction_policy,
            "tracekv_seed": seed,
            "spec_name": "TraceKVCPUOffloadingSpec",
            "spec_module_path": "tracekv_offload",
            "trace_dir": str(output.resolve()),
        },
    }


def qwen3_awq_cache_args(model, blocks, max_len):
    """Use the actual FP16 KV budget for the single-GPU Qwen3-8B-AWQ runner."""
    config = Path(model) / "config.json"
    if not blocks or not config.is_file():
        return []
    cfg = json.loads(config.read_text(encoding="utf-8"))
    quant = cfg.get("quantization_config") or {}
    if (cfg.get("model_type") != "qwen3" or cfg.get("hidden_size") != 4096
            or cfg.get("num_hidden_layers") != 36 or cfg.get("torch_dtype") != "float16"
            or quant.get("quant_method") != "awq" or quant.get("bits") != 4):
        return []
    # Reserve the null block. The other pages must fit at least one complete sequence.
    page = 16
    if (blocks - 1) * page < max_len:
        raise ValueError(f"Qwen3-8B-AWQ needs at least {(max_len + page - 1) // page + 1} GPU KV blocks for {max_len} tokens")
    # K and V, two bytes per element. Bound prefill workspace separately from KV.
    per_token = 2 * 2 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * cfg["head_dim"]
    return ["--block-size", str(page), "--kv-cache-memory-bytes", str(blocks * page * per_token),
            "--enable-chunked-prefill", "--max-num-batched-tokens", "512"]


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from policy.replacement import ALGORITHMS
    from contracts.cache import GPU_POLICIES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local model directory or explicit Hugging Face model ID")
    parser.add_argument("--revision", help="Pin a remote model to its commit SHA")
    parser.add_argument("--expected-version", required=True, help="Exact installed vLLM distribution version")
    parser.add_argument("--served-name", default="tracekv-model")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.65)
    parser.add_argument("--max-num-seqs", type=int, default=4)
    parser.add_argument("--num-gpu-blocks-override", type=int, help="Fix the GPU KV block budget for an experiment")
    parser.add_argument("--gpu-policy", choices=GPU_POLICIES, help="GPU prefix cache replacement policy")
    parser.add_argument("--cpu-kv-blocks", type=int, help="Enable traced CPU KV offloading with this LRU block budget")
    parser.add_argument("--cpu-eviction-policy", choices=ALGORITHMS, default="lru")
    parser.add_argument("--cache-policy-seed", type=int, default=0)
    parser.add_argument("--enforce-eager", action="store_true", help="Avoid CUDA graph capture for initial low-memory checks")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    host = loopback_host()
    if platform.system() != "Linux":
        parser.error("Run the inference server in a verified Linux environment; Windows inventory alone is insufficient")
    if not 0 < args.gpu_memory_utilization < 1 or args.max_model_len <= 0 or args.max_num_seqs <= 0 or not 1 <= args.port <= 65535:
        parser.error("Invalid capacity/port setting")
    if any(blocks is not None and blocks <= 0 for blocks in
           (args.num_gpu_blocks_override, args.cpu_kv_blocks)):
        parser.error("KV block budgets must be positive")
    if args.cpu_kv_blocks is not None and args.expected_version != "0.11.2":
        parser.error("Traced CPU LRU requires vLLM 0.11.2")
    if args.gpu_policy and args.expected_version != "0.11.2":
        parser.error("GPU cache policies require vLLM 0.11.2")
    if args.cpu_kv_blocks is None and args.cpu_eviction_policy != "lru":
        parser.error("--cpu-eviction-policy requires --cpu-kv-blocks")
    if not 0 <= args.cache_policy_seed <= 2147483647:
        parser.error("--cache-policy-seed must be a nonnegative 32-bit integer")
    if not Path(args.model).is_dir() and not args.revision:
        parser.error("Remote model requires --revision; alternatively provide a local model directory")
    version = importlib.metadata.version("vllm")
    if version != args.expected_version:
        parser.error(f"Installed vLLM {version} differs from requested {args.expected_version}")
    command = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
               "--model", args.model, "--served-model-name", args.served_name,
               "--host", host, "--port", str(args.port),
               "--max-model-len", str(args.max_model_len),
               "--gpu-memory-utilization", str(args.gpu_memory_utilization),
               "--max-num-seqs", str(args.max_num_seqs)]
    if args.enforce_eager:
        command += ["--enforce-eager"]
    if args.revision:
        command += ["--revision", args.revision]
    if args.num_gpu_blocks_override is not None:
        command += ["--num-gpu-blocks-override", str(args.num_gpu_blocks_override)]
        command += qwen3_awq_cache_args(args.model, args.num_gpu_blocks_override, args.max_model_len)
    env = None
    if args.cpu_kv_blocks is not None:
        command += ["--kv-transfer-config",
                    json.dumps(cpu_lru_config(args.cpu_kv_blocks, args.out, args.cpu_eviction_policy, args.cache_policy_seed))]
    if args.cpu_kv_blocks is not None or args.gpu_policy:
        command += ["--enable-prefix-caching"]
        env = os.environ.copy()
        python_paths = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
        if env.get("PYTHONPATH"):
            python_paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(python_paths)
    if args.gpu_policy:
        command += ["--scheduler-cls", "tracekv_gpu.TraceKVGPUScheduler", "--no-async-scheduling"]
        env.update(TRACEKV_GPU_POLICY=args.gpu_policy, TRACEKV_GPU_TRACE_DIR=str(args.out.resolve()))
        gpu_socket = os.environ.get("TRACEKV_GPU_POLICY_SOCKET")
        if gpu_socket:
            env["TRACEKV_GPU_POLICY_SOCKET"] = gpu_socket
        else:
            env.pop("TRACEKV_GPU_POLICY_SOCKET", None)
    elif env is not None:
        env.pop("TRACEKV_GPU_POLICY_SOCKET", None)
    if args.cpu_kv_blocks is None and env is not None:
        env.pop("TRACEKV_POLICY_SOCKET", None)
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {"started_at_utc": datetime.now(timezone.utc).isoformat(),
                "vllm_version": version, "python": sys.version, "command": command, "gpu_policy": args.gpu_policy,
                "note": "Conservative smoke-test settings, not a performance-optimized configuration. "
                        "For a local model, separately record its source revision/checksums."}
    (args.out / "server_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    (args.out / "requirements_actual.txt").write_text(freeze.stdout, encoding="utf-8")
    if freeze.returncode:
        (args.out / "requirements_error.txt").write_text(freeze.stderr, encoding="utf-8")
    print(f"Starting foreground server on {host}; logs:", args.out / "server.log", flush=True)
    # Catch SIGTERM in Python (resets to SIG_DFL in child across exec) so this wrapper
    # stays alive while vLLM tears down in the same process group and server_identity remains valid.
    prev_term = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, lambda _signum, _frame: None)
    try:
        with (args.out / "server.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
    finally:
        signal.signal(signal.SIGTERM, prev_term)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
