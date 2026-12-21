"""vLLM 0.11.2 V1 scheduler entry point, loaded inside the engine process."""
import json
import mmap
import os
from pathlib import Path

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus

from policy.gpu import COUNTERS, PEAK, install_queue, record_active_peak


class TraceKVGPUScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        folder = Path(os.environ["TRACEKV_GPU_TRACE_DIR"])
        policy = os.environ["TRACEKV_GPU_POLICY"]
        pool = self.kv_cache_manager.block_pool
        with (folder / "gpu_counters.bin").open("x+b") as stream:
            stream.truncate(COUNTERS.size)
            counters = mmap.mmap(stream.fileno(), COUNTERS.size)
        with (folder / "gpu_peak.bin").open("x+b") as stream:
            stream.truncate(PEAK.size)
            peak = mmap.mmap(stream.fileno(), PEAK.size)

        def publish(hits, allocations, evictions):
            COUNTERS.pack_into(counters, 0, hits, allocations, evictions)
            record_active_peak(peak, pool.num_gpu_blocks - 1, pool.free_block_queue.num_free_blocks)

        install_queue(pool, policy, publish)
        self._tracekv_queue = pool.free_block_queue
        self._tracekv_events = folder / "gpu_reorders.jsonl"
        self._tracekv_completed = 0
        receipt = {"gpu_policy": policy, "pid": os.getpid(), "blocks": pool.num_gpu_blocks}
        (folder / "gpu_policy.json").write_text(json.dumps(receipt), encoding="utf-8")

    def _free_blocks(self, request):
        # Scheduler._free_blocks is called on terminal release, unlike
        # KVCacheManager.free which also runs during preemption.
        super()._free_blocks(request)
        if (request.status not in (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED)
                or request.cache_salt):
            return
        self._tracekv_completed += 1
        streak = self._tracekv_queue.zero_hit_streak
        if self._tracekv_queue.request_finished(request.num_cached_tokens):
            with self._tracekv_events.open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(completed=self._tracekv_completed, misses=streak + 1,
                                        policy=self._tracekv_queue.policy)) + "\n")
