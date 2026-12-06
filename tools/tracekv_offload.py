"""Traced vLLM 0.11.2 CPU caching with protected block replacement."""

import json
from pathlib import Path
from time import monotonic_ns

from vllm.v1.kv_offload.cpu import CPUOffloadingSpec
from vllm.v1.kv_offload.mediums import GPULoadStoreSpec
from vllm.v1.kv_offload.worker.worker import OffloadingHandler
from vllm.v1.kv_offload.lru_manager import LRUOffloadingManager
from policy.replacement import ALGORITHMS, ReplacementPolicy


class PolicyOffloadingManager(LRUOffloadingManager):
    def __init__(self, backend, algorithm, enable_events=False, seed=0):
        super().__init__(backend, enable_events)
        self.replacement = ReplacementPolicy(algorithm, seed)

    def touch(self, block_hashes):
        # The connector calls touch during both lookup and store preparation.
        # Count actual CPU loads below so store callbacks cannot inflate LFU.
        pass

    def complete_load(self, block_hashes):
        keys = list(block_hashes)
        super().complete_load(keys)
        self.replacement.access(reversed(keys))

    def prepare_store(self, block_hashes):
        keys = list(block_hashes)
        new_keys = [key for key in keys if key not in self.blocks]
        needed = max(0, len(new_keys) - self.backend.get_num_free_blocks())
        eligible = {key for key, block in self.blocks.items() if block.ref_cnt == 0 and block.is_ready}
        victims = self.replacement.victims(eligible, needed)
        if victims is None:
            return None
        for key in reversed(victims):
            self.blocks.move_to_end(key, last=False)
        result = super().prepare_store(keys)
        if result is not None:
            for key in result.block_hashes_evicted:
                self.replacement.remove(key)
            for key in result.block_hashes_to_store:
                self.replacement.insert(key)
        return result

    def complete_store(self, block_hashes, success=True):
        keys = list(block_hashes)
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
        self.algorithm = algorithm
        self.record("initialize")

    def __getattr__(self, name):
        return getattr(self.manager, name)

    def record(self, operation, evicted=0, evicted_keys=()):
        append_event(self.path, monotonic_ns=monotonic_ns(), operation=operation,
                     capacity_blocks=self.capacity, occupied_blocks=len(self.manager.blocks),
                     evicted_blocks=evicted, eviction_policy=self.algorithm,
                     evicted_cache_keys=[key.hex() if isinstance(key, bytes) else str(key) for key in evicted_keys])

    def prepare_store(self, block_hashes):
        result = self.manager.prepare_store(block_hashes)
        if result is not None and result.block_hashes_to_store:
            self.record("reserve_store", len(result.block_hashes_evicted), result.block_hashes_evicted)
        return result

    def complete_store(self, block_hashes, success=True):
        self.manager.complete_store(block_hashes, success)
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
            if self.algorithm != "lru":
                manager = PolicyOffloadingManager(manager.backend, self.algorithm, manager.events is not None,
                                                  self.extra_config.get("tracekv_seed", 0))
                self._manager = manager
            self.traced_manager = TracedLRU(
                manager, self.num_cpu_blocks, self.trace_dir / "kv_cpu_occupancy.jsonl", self.algorithm
            )
        return self.traced_manager

    def get_handlers(self, kv_caches):
        for source, target, handler in super().get_handlers(kv_caches):
            # Both directions share one handler and its completion queue.
            if self.traced_handler is None:
                self.traced_handler = TracedTransfer(handler, self.trace_dir / "kv_transfers.jsonl")
            yield source, target, self.traced_handler
