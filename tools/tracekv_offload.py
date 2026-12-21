"""Traced vLLM 0.11.2 CPU caching with protected block replacement."""

import atexit
from contextlib import nullcontext
from copy import copy
import json
import os
import threading
import weakref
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
        self._seed = seed
        self.replacement = ReplacementPolicy(algorithm, seed)
        self.lock = threading.RLock()
        self.version = 0

    @serialized
    def switch_policy(self, algorithm, *, reset_cache=False):
        if algorithm not in ALGORITHMS:
            raise ValueError("Unsupported cache policy")
        if any(not b.is_ready or b.ref_cnt for b in self.blocks.values()):
            raise BlockingIOError("KV transfers in progress")
        if self.blocks.keys() != self.replacement.entries.keys():
            raise RuntimeError("Cache metadata mismatch")
        previous = self.replacement.algorithm
        cache_reset = False
        if reset_cache:
            evicted_hashes = list(self.blocks.keys())
            for block in self.blocks.values():
                if hasattr(self.backend, "free"):
                    self.backend.free(getattr(block, "block", block))
            self.blocks.clear()
            if (hasattr(self.backend, "allocated_blocks_free_list")
                    and hasattr(self.backend, "num_allocated_blocks")):
                if len(self.backend.allocated_blocks_free_list) != self.backend.num_allocated_blocks:
                    raise RuntimeError("CPU backend free list mismatch during cache reset")
                self.backend.allocated_blocks_free_list.clear()
                self.backend.num_allocated_blocks = 0
            if (hasattr(self.backend, "num_blocks")
                    and hasattr(self.backend, "get_num_free_blocks")
                    and self.backend.get_num_free_blocks() != self.backend.num_blocks):
                raise RuntimeError("CPU backend free blocks did not recover after cache reset")
            if self.events is not None and evicted_hashes:
                try:
                    from vllm.v1.kv_offload.abstract import OffloadingEvent
                    self.events.append(OffloadingEvent(
                        block_hashes=evicted_hashes,
                        block_size=self.backend.block_size,
                        medium=self.backend.medium,
                        removed=True,
                    ))
                except Exception:
                    pass
            self.replacement = ReplacementPolicy(algorithm, self._seed)
            self.version += 1
            cache_reset = True
        elif previous != algorithm:
            new = self.replacement.switched(algorithm)
            if algorithm == "lru":
                for key in new.entries:
                    self.blocks.move_to_end(key)
            self.replacement = new
            self.version += 1
        return dict(previous=previous, algorithm=algorithm, version=self.version,
                    occupied_blocks=len(self.blocks), cache_reset=cache_reset,
                    pid=os.getpid())

    @serialized
    def lookup(self, block_hashes):
        return super().lookup(block_hashes)

    @serialized
    def take_events(self):
        return super().take_events()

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
        eligible = None
        if needed:
            eligible = {key for key, block in self.blocks.items() if block.ref_cnt == 0 and block.is_ready}
            if needed > len(eligible):
                return None

        # Stage vLLM 0.11.2 CPUBackend bookkeeping. prepare_store allocates IDs
        # but does not transfer data. Discard all staged mutations on failure.
        blocks, backend, events = self.blocks, self.backend, self.events
        staged = copy(backend)
        staged.allocated_blocks_free_list = backend.allocated_blocks_free_list.copy()
        policy = self.replacement
        saved_rng = policy.rng.getstate() if needed and policy.algorithm == "random" else None
        saved_hand = policy.hand if needed and policy.algorithm in ("clock", "sieve") else None
        cleared_visited = [] if needed and policy.algorithm in ("clock", "sieve") else None
        committed = False
        self.blocks, self.backend = blocks.copy(), staged
        self.events = [] if events is not None else None
        try:
            if needed and policy.algorithm != "lru":
                victims = policy.victims(eligible, needed, cleared_out=cleared_visited)
                if victims is None:
                    return None
                for key in reversed(victims):
                    self.blocks.move_to_end(key, last=False)
            result = super().prepare_store(keys)
            if result is None:
                return None
            staged_blocks, staged_events = self.blocks, self.events
            committed = True
        finally:
            self.blocks, self.backend, self.events = blocks, backend, events
            if not committed:
                if saved_rng is not None:
                    policy.rng.setstate(saved_rng)
                if saved_hand is not None:
                    policy.hand = saved_hand
                if cleared_visited:
                    for key in cleared_visited:
                        entry = policy.entries.get(key)
                        if entry is not None:
                            entry.visited = True

        backend.num_allocated_blocks = staged.num_allocated_blocks
        backend.allocated_blocks_free_list = staged.allocated_blocks_free_list
        self.blocks = staged_blocks
        if events is not None:
            events.extend(staged_events)
        for key in result.block_hashes_evicted:
            policy.remove(key)
        for key in result.block_hashes_to_store:
            policy.insert(key)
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


class _LineAppender:
    """Line-buffered append writer avoiding per-event open/close syscalls."""

    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._stream = None
        ref = weakref.ref(self)
        atexit.register(self._atexit_close, ref)

    @staticmethod
    def _atexit_close(ref):
        inst = ref()
        if inst is not None:
            inst.close()

    def _ensure_open(self):
        if self._stream is None or self._stream.closed:
            self._stream = self.path.open("a", encoding="utf-8", buffering=1)
        return self._stream

    def write_event(self, event):
        line = json.dumps(event) + "\n"
        with self._lock:
            self._ensure_open().write(line)

    def write_events(self, events):
        if not events:
            return
        chunk = "".join(json.dumps(event) + "\n" for event in events)
        with self._lock:
            self._ensure_open().write(chunk)

    def close(self):
        with self._lock:
            if self._stream is not None and not self._stream.closed:
                try:
                    self._stream.close()
                except OSError:
                    pass
                self._stream = None

    def __del__(self):
        self.close()


class TracedTransfer(OffloadingHandler):
    def __init__(self, handler, path):
        self.handler = handler
        self.path = path
        self.pending = {}
        self._writer = _LineAppender(path)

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
            self._writer.write_event({**job, "status": "submission_failed"})
            return False
        self.pending[job_id] = job
        return True

    def get_finished(self):
        results = self.handler.get_finished()
        if not results:
            return results
        observed_ns = monotonic_ns()
        batch = []
        for job_id, success in results:
            job = self.pending.pop(job_id)
            batch.append({
                **job,
                "observed_ns": observed_ns,
                "elapsed_ms": (observed_ns - job["submitted_ns"]) / 1_000_000,
                "status": "completed" if success else "failed",
            })
        self._writer.write_events(batch)
        return results


class TracedLRU:
    def __init__(self, manager, capacity, path, algorithm="lru"):
        self.manager = manager
        self.capacity = capacity
        self.path = path
        self.block_path = path.with_name("kv_block_events.jsonl")
        self.algorithm = algorithm
        self._occ_writer = _LineAppender(self.path)
        self._block_writer = _LineAppender(self.block_path)
        self.record("initialize")

    def __getattr__(self, name):
        return getattr(self.manager, name)

    def block_event(self, operation, keys=(), **fields):
        self._block_writer.write_event({
            "monotonic_ns": monotonic_ns(),
            "operation": operation,
            "keys": [key.hex() if isinstance(key, bytes) else str(key) for key in keys],
            **fields,
        })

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
        lock = getattr(self.manager, "lock", None)
        with (lock if lock is not None else nullcontext()):
            occupied = len(self.manager.blocks)
            policy_name = self.manager.replacement.algorithm if hasattr(self.manager, "replacement") else self.algorithm
        self._occ_writer.write_event({
            "monotonic_ns": monotonic_ns(),
            "operation": operation,
            "capacity_blocks": self.capacity,
            "occupied_blocks": occupied,
            "evicted_blocks": evicted,
            "eviction_policy": policy_name,
            "evicted_cache_keys": [key.hex() if isinstance(key, bytes) else str(key) for key in evicted_keys],
        })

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
