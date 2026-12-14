"""Traced vLLM 0.11.2 CPU caching with protected block replacement."""

from copy import copy, deepcopy
import json
import os
import threading
from functools import wraps
from pathlib import Path
from time import monotonic_ns, thread_time_ns
from itertools import tee, islice

import torch
from vllm.v1.kv_offload.cpu import CPUOffloadingSpec
from vllm.v1.kv_offload.mediums import GPULoadStoreSpec
from vllm.v1.kv_offload.worker.worker import OffloadingHandler
from vllm.v1.kv_offload.lru_manager import LRUOffloadingManager
from policy.replacement import ALGORITHMS, ReplacementPolicy


def serialized(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self.lock:
            return method(self, *args, **kwargs)
    return call


class PolicyOffloadingManager(LRUOffloadingManager):
    def __init__(self, backend, algorithm, enable_events=False, seed=0):
        super().__init__(backend, enable_events)
        self.replacement = ReplacementPolicy(algorithm, seed)
        self.lock = threading.RLock()
        self.version = 0

    @serialized
    def switch_policy(self, algorithm):
        if algorithm not in ALGORITHMS:
            raise ValueError("Unsupported cache policy")
        if any(not b.is_ready or b.ref_cnt for b in self.blocks.values()):
            raise BlockingIOError("KV transfers in progress")
        if self.blocks.keys() != self.replacement.entries.keys():
            raise RuntimeError("Cache metadata mismatch")
        previous = self.replacement.algorithm
        if previous != algorithm:
            new = self.replacement.switched(algorithm)
            if algorithm == "lru":
                for key in new.entries:
                    self.blocks.move_to_end(key)
            self.replacement = new
            self.version += 1
        return dict(previous=previous, algorithm=algorithm, version=self.version,
                    occupied_blocks=len(self.blocks), pid=os.getpid())

    @serialized
    def prepare_load(self, block_hashes):
        return super().prepare_load(block_hashes)

    @serialized

    def touch(self, block_hashes):
        # The connector calls touch during both lookup and store preparation.
        # Count actual CPU loads below so store callbacks cannot inflate LFU.
        if self.replacement.algorithm == "lru":
            super().touch(block_hashes)

    @serialized
    def complete_load(self, block_hashes):
        keys = list(block_hashes)
        super().complete_load(keys)
        self.replacement.access(reversed(keys))

    @serialized
    def prepare_store(self, block_hashes):
        keys = list(dict.fromkeys(block_hashes))
        needed = max(0, sum(key not in self.blocks for key in keys) - self.backend.get_num_free_blocks())
        eligible = {key for key, block in self.blocks.items() if block.ref_cnt == 0 and block.is_ready}
        if needed > len(eligible):
            return None

        # Stage vLLM 0.11.2 CPUBackend bookkeeping. prepare_store allocates IDs
        # but does not transfer data. Discard all staged mutations on failure.
        blocks, backend, events = self.blocks, self.backend, self.events
        staged = copy(backend)
        staged.allocated_blocks_free_list = backend.allocated_blocks_free_list.copy()
        policy = self.replacement
        if needed and policy.algorithm in ("clock", "sieve", "random"):
            policy = deepcopy(policy)
        self.blocks, self.backend = blocks.copy(), staged
        self.events = [] if events is not None else None
        try:
            if needed and policy.algorithm != "lru":
                for key in reversed(policy.victims(eligible, needed)):
                    self.blocks.move_to_end(key, last=False)
            result = super().prepare_store(keys)
            if result is None:
                return None
            staged_blocks, staged_events = self.blocks, self.events
        finally:
            self.blocks, self.backend, self.events = blocks, backend, events

        backend.num_allocated_blocks = staged.num_allocated_blocks
        backend.allocated_blocks_free_list = staged.allocated_blocks_free_list
        self.blocks = staged_blocks
        if events is not None:
            events.extend(staged_events)
        for key in result.block_hashes_evicted:
            policy.remove(key)
        for key in result.block_hashes_to_store:
            policy.insert(key)
        self.replacement = policy
        return result

    @serialized
    def complete_store(self, block_hashes, success=True):
        keys = list(dict.fromkeys(block_hashes))
        super().complete_store(keys, success)
        if not success:
            for key in keys:
                if key not in self.blocks:
                    self.replacement.remove(key)


def append_event(path, **event):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event) + "\n")


class TracedTransfer(OffloadingHandler):
    def __init__(self, handler, path):
        self.handler = handler
        self.path = path
        self.pending = {}

    def transfer_async(self, job_id, spec):
        source, target = spec
        is_store = isinstance(source, GPULoadStoreSpec)
        gpu_spec = source if is_store else target
        job = {
            "job_id": job_id,
            "direction": "gpu_to_cpu" if is_store else "cpu_to_gpu",
            "gpu_blocks": len(gpu_spec.block_ids),
            "submitted_ns": monotonic_ns(),
        }
        if is_store:
            # vLLM 0.11.2 submits stores from wait_for_save while the forward
            # kernels can still be writing KV on the current CUDA stream.
            # Order the copy after those writes without blocking the host.
            self.handler.d2h_stream.wait_stream(torch.cuda.current_stream())
        if not self.handler.transfer_async(job_id, spec):
            append_event(self.path, **job, status="submission_failed")
            return False
        self.pending[job_id] = job
        return True

    def get_finished(self):
        results = self.handler.get_finished()
        observed_ns = monotonic_ns()
        for job_id, success in results:
            job = self.pending.pop(job_id)
            append_event(self.path, **job, observed_ns=observed_ns,
                         elapsed_ms=(observed_ns - job["submitted_ns"]) / 1_000_000,
                         status="completed" if success else "failed")
        return results


class TracedLRU:
    def __init__(self, manager, capacity, path, algorithm="lru"):
        self.manager = manager
        self.capacity = capacity
        self.path = path
        self.block_path = path.with_name("kv_block_events.jsonl")
        self.algorithm = algorithm
        self.record("initialize")

    def __getattr__(self, name):
        return getattr(self.manager, name)

    def block_event(self, operation, keys=(), **fields):
        append_event(self.block_path, monotonic_ns=monotonic_ns(), operation=operation,
                     keys=[key.hex() if isinstance(key, bytes) else str(key) for key in keys], **fields)

    def lookup(self, block_hashes):
        # Native lookup examines a prefix and stops on its first miss.
        work, observed = tee(block_hashes)
        hits = self.manager.lookup(work)
        first_miss = next(islice(observed, hits, hits + 1), None)
        if first_miss is not None:
            self.block_event("miss", [first_miss])
        return hits

    def complete_load(self, block_hashes):
        keys = list(block_hashes)
        self.manager.complete_load(keys)
        if keys:
            self.block_event("load", keys)

    def record(self, operation, evicted=0, evicted_keys=()):
        append_event(self.path, monotonic_ns=monotonic_ns(), operation=operation,
                     capacity_blocks=self.capacity, occupied_blocks=len(self.manager.blocks),
                     evicted_blocks=evicted, eviction_policy=self.manager.replacement.algorithm if hasattr(self.manager, "replacement") else self.algorithm,
                     evicted_cache_keys=[key.hex() if isinstance(key, bytes) else str(key) for key in evicted_keys])

    def prepare_store(self, block_hashes):
        start = thread_time_ns()
        result = self.manager.prepare_store(dict.fromkeys(block_hashes))
        spent = thread_time_ns() - start
        if result is not None and result.block_hashes_to_store:
            self.block_event("reserve", result.block_hashes_evicted, manager_cpu_ns=spent)
            self.record("reserve_store", len(result.block_hashes_evicted), result.block_hashes_evicted)
        return result

    def complete_store(self, block_hashes, success=True):
        keys = list(dict.fromkeys(block_hashes))
        self.manager.complete_store(keys, success)
        if success and keys:
            self.block_event("store", keys)
        if not success:
            self.record("rollback_store")


class TraceKVCPUOffloadingSpec(CPUOffloadingSpec):
    def __init__(self, vllm_config):
        super().__init__(vllm_config)
        self.algorithm = self.extra_config.get("tracekv_eviction_policy", self.eviction_policy)
        if self.eviction_policy != "lru" or self.algorithm not in ALGORITHMS:
            raise ValueError("Unsupported TraceKV eviction policy")
        self.trace_dir = Path(self.extra_config["trace_dir"])
        self.traced_manager = None
        self.traced_handler = None

    def get_manager(self):
        if self.traced_manager is None:
            manager = super().get_manager()
            control = os.environ.get("TRACEKV_POLICY_SOCKET")
            if self.algorithm != "lru" or control:
                manager = PolicyOffloadingManager(manager.backend, self.algorithm, manager.events is not None,
                                                  self.extra_config.get("tracekv_seed", 0))
                self._manager = manager
            self.traced_manager = TracedLRU(
                manager, self.num_cpu_blocks, self.trace_dir / "kv_cpu_occupancy.jsonl", self.algorithm
            )
            if control:
                from tools.live_cache import serve_policy
                serve_policy(control, manager)
        return self.traced_manager

    def get_handlers(self, kv_caches):
        for source, target, handler in super().get_handlers(kv_caches):
            # Both directions share one handler and its completion queue.
            if self.traced_handler is None:
                self.traced_handler = TracedTransfer(handler, self.trace_dir / "kv_transfers.jsonl")
            yield source, target, self.traced_handler
