"""vLLM 0.11.2 V1 scheduler entry point, loaded inside the engine process."""
import json
import mmap
import os
from pathlib import Path

from vllm.v1.core.sched.scheduler import Scheduler

from policy.gpu import COUNTERS, install_queue


class TraceKVGPUScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        folder = Path(os.environ["TRACEKV_GPU_TRACE_DIR"])
        policy = os.environ["TRACEKV_GPU_POLICY"]
        pool = self.kv_cache_manager.block_pool
        with (folder / "gpu_counters.bin").open("x+b") as stream:
            stream.truncate(COUNTERS.size)
            counters = mmap.mmap(stream.fileno(), COUNTERS.size)

        def publish(hits, allocations, evictions):
            COUNTERS.pack_into(counters, 0, hits, allocations, evictions)

        install_queue(pool, policy, publish)
        receipt = {"gpu_policy": policy, "pid": os.getpid(), "blocks": pool.num_gpu_blocks}
        (folder / "gpu_policy.json").write_text(json.dumps(receipt), encoding="utf-8")
