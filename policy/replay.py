"""Offline KV cache access trace replay simulator (CPU-only, zero model inference)."""
from collections import OrderedDict
import json
from pathlib import Path
import time

from contracts.cache import CPU_POLICIES, GPU_POLICIES
from policy.gpu import Clock, LFU, SegmentedLRU
from policy.replacement import ReplacementPolicy


LIMITATIONS = (
    "离线轨迹回放仅用于零成本预筛候选，实际 TTFT/E2E 与卸载传输开销仍需真实推理验证。"
)

_GPU_INDEX_CLASSES = {
    "gpu_lfu": LFU,
    "gpu_clock": Clock,
    "gpu_slru": SegmentedLRU,
}

_CPU_TRACE_OPS = frozenset({"store", "load", "miss"})
_GPU_TRACE_IGNORE_OPS = frozenset({"evict", "eviction", "reserve", "free", "reset", "allocate"})


def _parse_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _extract_kv_block_events(path: Path) -> list[str]:
    rows = _parse_jsonl(path)
    timed_rows = []
    for idx, row in enumerate(rows):
        if row.get("synthetic"):
            continue
        op = row.get("operation")
        keys = row.get("keys")
        if op not in _CPU_TRACE_OPS or not isinstance(keys, list):
            continue
        valid_keys = [k for k in keys if isinstance(k, str) and k]
        if not valid_keys:
            continue
        ts = row.get("monotonic_ns")
        sort_ts = float(ts) if isinstance(ts, (int, float)) and not isinstance(ts, bool) else float(idx)
        timed_rows.append((sort_ts, idx, valid_keys))
    timed_rows.sort(key=lambda item: (item[0], item[1]))
    blocks: list[str] = []
    for _, _, keys in timed_rows:
        blocks.extend(keys)
    return blocks


def _extract_gpu_block_events(path: Path) -> list[str]:
    rows = _parse_jsonl(path)
    # WP-1 GPUFreeQueue emits "release" (with block_hash) once per used block for both misses and hits,
    # and additionally emits "hit" on warm hits. Prefer "release" when present to avoid double-counting hits.
    has_hashed_release = any(
        not row.get("synthetic")
        and str(row.get("operation", "")).lower() == "release"
        and isinstance(row.get("block_hash"), str)
        and row["block_hash"]
        for row in rows
    )
    timed_rows = []
    for idx, row in enumerate(rows):
        if row.get("synthetic"):
            continue
        op = row.get("operation", row.get("event"))
        op_lower = op.lower() if isinstance(op, str) else ""
        if op_lower in _GPU_TRACE_IGNORE_OPS:
            continue
        if has_hashed_release and op_lower != "release":
            continue
        extracted: list[str] = []
        for list_field in ("keys", "block_hashes", "block_ids", "blocks"):
            value = row.get(list_field)
            if isinstance(value, list):
                extracted = [str(item) for item in value if isinstance(item, (str, int)) and not isinstance(item, bool)]
                break
        if not extracted:
            # Never fall back to physical slot block_id when block_hash is explicitly null.
            fields = ("key", "block_hash") if "block_hash" in row else ("key", "block_hash", "block_id")
            for single_field in fields:
                value = row.get(single_field)
                if isinstance(value, (str, int)) and not isinstance(value, bool) and str(value):
                    extracted = [str(value)]
                    break
        if not extracted:
            continue
        ts = row.get("monotonic_ns", row.get("timestamp_ns", row.get("ts")))
        sort_ts = float(ts) if isinstance(ts, (int, float)) and not isinstance(ts, bool) else float(idx)
        timed_rows.append((sort_ts, idx, extracted))
    timed_rows.sort(key=lambda item: (item[0], item[1]))
    blocks: list[str] = []
    for _, _, keys in timed_rows:
        blocks.extend(keys)
    return blocks


def _extract_request_prefix_trace(path: Path, *, block_size: int = 16) -> list[str]:
    rows = _parse_jsonl(path)
    if not rows:
        return []
    indexed = []
    for idx, row in enumerate(rows):
        req_id = row.get("request_id")
        sort_key = (0, req_id) if isinstance(req_id, int) and not isinstance(req_id, bool) else (1, idx)
        indexed.append((sort_key, idx, row))
    indexed.sort(key=lambda item: (item[0], item[1]))

    effective_block_size = max(1, int(block_size))
    blocks: list[str] = []
    for _, idx, row in indexed:
        prefix = row.get("input_prefix_sha256")
        case_id = row.get("case_id")
        prefix_key = prefix if isinstance(prefix, str) and prefix else (
            case_id if isinstance(case_id, str) and case_id else None
        )
        if not prefix_key:
            continue
        prompt_tokens = row.get("prompt_tokens")
        if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool) and prompt_tokens > 0:
            num_blocks = max(1, prompt_tokens // effective_block_size)
        else:
            num_blocks = 1
        req_tag = row.get("request_id")
        if isinstance(req_tag, bool) or not isinstance(req_tag, (int, str)):
            req_tag = idx
        case_tag = case_id if isinstance(case_id, str) and case_id else "case"
        if num_blocks == 1:
            blocks.append(f"prefix:{prefix_key}:0")
        else:
            for block_idx in range(num_blocks - 1):
                blocks.append(f"prefix:{prefix_key}:{block_idx}")
            blocks.append(f"tail:{prefix_key}:{case_tag}:{req_tag}:{num_blocks - 1}")
    return blocks


def extract_trace(run_dir, *, block_size: int = 16) -> dict:
    """Extract an ordered block access trace from a run directory.

    Priority:
      1. kv_block_events.jsonl (CPU offload block-level trace)
      2. gpu_block_events.jsonl (GPU block-level trace, if present)
      3. requests.jsonl (deterministic request-level prefix expansion fallback)
    """
    folder = Path(run_dir)
    effective_block_size = max(1, int(block_size))

    sources = (
        ("kv_block_events", lambda: _extract_kv_block_events(folder / "kv_block_events.jsonl")),
        ("gpu_block_events", lambda: _extract_gpu_block_events(folder / "gpu_block_events.jsonl")),
        ("request_prefix_trace", lambda: _extract_request_prefix_trace(
            folder / "requests.jsonl", block_size=effective_block_size)),
    )
    for source_name, loader in sources:
        blocks = loader()
        if len(blocks) >= 2:
            return {
                "status": "ok",
                "trace_source": source_name,
                "blocks": blocks,
                "total_accesses": len(blocks),
                "unique_blocks": len(set(blocks)),
                "block_size": effective_block_size,
            }

    return {
        "status": "insufficient_trace",
        "trace_source": "none",
        "blocks": [],
        "total_accesses": 0,
        "unique_blocks": 0,
        "block_size": effective_block_size,
    }


def _build_policy_metrics(policy: str, capacity: int, total: int, hits: int,
                          misses: int, evictions: int, block_size: int) -> dict:
    return {
        "policy": policy,
        "capacity": int(capacity),
        "total_accesses": total,
        "hits": hits,
        "misses": misses,
        "hit_rate": round(hits / total, 6) if total > 0 else 0.0,
        "evictions": evictions,
        "recomputed_blocks": misses,
        "recomputed_tokens_est": misses * max(1, int(block_size)),
    }


def simulate_gpu_policy(trace_blocks, capacity: int, policy: str, *, block_size: int = 16) -> dict:
    """Simulate a GPU prefix cache replacement policy over a block access sequence."""
    if policy not in GPU_POLICIES:
        raise ValueError(f"Unsupported GPU policy: {policy}")
    cap = int(capacity)
    blocks = list(trace_blocks)
    total = len(blocks)
    if cap <= 0 or total == 0:
        return _build_policy_metrics(policy, cap, total, 0, total, 0, block_size)

    hits = 0
    misses = 0
    evictions = 0

    if policy == "gpu_lru":
        cache: OrderedDict[str, None] = OrderedDict()
        for key in blocks:
            if key in cache:
                hits += 1
                cache.move_to_end(key)
            else:
                misses += 1
                if len(cache) >= cap:
                    cache.popitem(last=False)
                    evictions += 1
                cache[key] = None
    else:
        index = _GPU_INDEX_CLASSES[policy](cap)
        cached: set[str] = set()
        for key in blocks:
            if key in cached:
                hits += 1
                index.pin(key)
                index.hit(key)
                index.release(key)
            else:
                misses += 1
                if len(cached) >= cap:
                    victim = index.victim()
                    cached.remove(victim)
                    evictions += 1
                cached.add(key)
                index.release(key)

    return _build_policy_metrics(policy, cap, total, hits, misses, evictions, block_size)


def simulate_cpu_policy(trace_blocks, capacity: int, policy: str, *, seed: int = 0, block_size: int = 16) -> dict:
    """Simulate a CPU offload cache replacement policy using policy.replacement.ReplacementPolicy."""
    if policy != "gpu_only" and policy not in CPU_POLICIES:
        raise ValueError(f"Unsupported CPU policy: {policy}")
    cap = int(capacity)
    blocks = list(trace_blocks)
    total = len(blocks)
    if policy == "gpu_only" or cap <= 0 or total == 0:
        return _build_policy_metrics(policy, 0 if policy == "gpu_only" else cap, total, 0, total, 0, block_size)

    repl = ReplacementPolicy(CPU_POLICIES[policy], seed=seed)
    hits = 0
    misses = 0
    evictions = 0

    for key in blocks:
        if key in repl.entries:
            hits += 1
            repl.access((key,))
        else:
            misses += 1
            if len(repl.entries) >= cap:
                victims = repl.victims(repl.entries, 1)
                if victims:
                    for victim in victims:
                        repl.remove(victim)
                        evictions += 1
            repl.insert(key)

    return _build_policy_metrics(policy, cap, total, hits, misses, evictions, block_size)


def _default_capacity(unique_blocks: int) -> int:
    if unique_blocks <= 1:
        return max(1, unique_blocks)
    return max(2, min(unique_blocks - 1, max(4, unique_blocks // 2)))


def _rank_results(results: list[dict]) -> list[dict]:
    return sorted(
        results,
        key=lambda item: (-item["hit_rate"], item["recomputed_blocks"], item["evictions"], item["policy"]),
    )


def replay_candidates(
    run_dir,
    *,
    gpu_policies=(),
    cpu_policies=(),
    gpu_capacity=None,
    cpu_capacity=None,
    incumbent_gpu: str = "gpu_lru",
    incumbent_cpu: str = "gpu_only",
    block_size: int = 16,
    seed: int = 0,
) -> dict:
    """Replay candidate GPU and CPU cache policies against an extracted run trace."""
    started = time.perf_counter()
    trace = extract_trace(run_dir, block_size=block_size)
    if trace["status"] != "ok":
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return {
            "status": "insufficient_trace",
            "trace_source": trace["trace_source"],
            "total_accesses": trace["total_accesses"],
            "unique_blocks": trace["unique_blocks"],
            "elapsed_ms": elapsed_ms,
            "gpu_results": [],
            "cpu_results": [],
            "recommended_gpu": [],
            "recommended_cpu": [],
            "limitations": LIMITATIONS,
        }

    blocks = trace["blocks"]
    unique_blocks = trace["unique_blocks"]
    gpu_list = list(dict.fromkeys(gpu_policies))
    cpu_list = list(dict.fromkeys(cpu_policies))
    if not gpu_list and not cpu_list:
        gpu_list = list(GPU_POLICIES)
        cpu_list = list(CPU_POLICIES.keys())

    eff_gpu_cap = _default_capacity(unique_blocks) if gpu_capacity is None else int(gpu_capacity)
    eff_cpu_cap = _default_capacity(unique_blocks) if cpu_capacity is None else int(cpu_capacity)

    gpu_results: list[dict] = []
    if gpu_list:
        raw_gpu = {
            pol: simulate_gpu_policy(blocks, eff_gpu_cap, pol, block_size=block_size)
            for pol in gpu_list
        }
        if incumbent_gpu in raw_gpu:
            base_gpu_hit_rate = raw_gpu[incumbent_gpu]["hit_rate"]
        elif incumbent_gpu in GPU_POLICIES:
            base_gpu_hit_rate = simulate_gpu_policy(
                blocks, eff_gpu_cap, incumbent_gpu, block_size=block_size
            )["hit_rate"]
        else:
            base_gpu_hit_rate = 0.0
        for item in raw_gpu.values():
            item["hit_rate_delta_vs_incumbent"] = round(item["hit_rate"] - base_gpu_hit_rate, 6)
        gpu_results = _rank_results(list(raw_gpu.values()))

    cpu_results: list[dict] = []
    if cpu_list:
        raw_cpu = {
            pol: simulate_cpu_policy(blocks, eff_cpu_cap, pol, seed=seed, block_size=block_size)
            for pol in cpu_list
        }
        if incumbent_cpu == "gpu_only":
            base_cpu_hit_rate = 0.0
        elif incumbent_cpu in raw_cpu:
            base_cpu_hit_rate = raw_cpu[incumbent_cpu]["hit_rate"]
        elif incumbent_cpu in CPU_POLICIES:
            base_cpu_hit_rate = simulate_cpu_policy(
                blocks, eff_cpu_cap, incumbent_cpu, seed=seed, block_size=block_size
            )["hit_rate"]
        else:
            base_cpu_hit_rate = 0.0
        for item in raw_cpu.values():
            item["hit_rate_delta_vs_incumbent"] = round(item["hit_rate"] - base_cpu_hit_rate, 6)
        cpu_results = _rank_results(list(raw_cpu.values()))

    recommended_gpu = [
        item["policy"]
        for item in gpu_results
        if item["policy"] != incumbent_gpu and item["hit_rate_delta_vs_incumbent"] >= 0.0
    ]
    recommended_cpu = [
        item["policy"]
        for item in cpu_results
        if item["policy"] != incumbent_cpu and item["hit_rate_delta_vs_incumbent"] >= 0.0
    ]

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
    return {
        "status": "ok",
        "trace_source": trace["trace_source"],
        "total_accesses": trace["total_accesses"],
        "unique_blocks": unique_blocks,
        "elapsed_ms": elapsed_ms,
        "gpu_results": gpu_results,
        "cpu_results": cpu_results,
        "recommended_gpu": recommended_gpu,
        "recommended_cpu": recommended_cpu,
        "limitations": LIMITATIONS,
    }
