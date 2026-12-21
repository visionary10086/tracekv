"""vLLM 0.11.2 V1 scheduler entry point, loaded inside the engine process."""
import json
import mmap
import os
from pathlib import Path
import tempfile
import threading

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus

from contracts.cache import GPU_POLICIES
from policy.gpu import COUNTERS, PEAK, LineAppender, install_queue, record_active_peak


class TraceKVGPUScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        folder = Path(os.environ["TRACEKV_GPU_TRACE_DIR"])
        policy = os.environ["TRACEKV_GPU_POLICY"]
        pool = self.kv_cache_manager.block_pool
        self._tracekv_lock = threading.RLock()
        self._tracekv_folder = folder
        self._tracekv_pool = pool
        with (folder / "gpu_counters.bin").open("x+b") as stream:
            stream.truncate(COUNTERS.size)
            counters = mmap.mmap(stream.fileno(), COUNTERS.size)
        with (folder / "gpu_peak.bin").open("x+b") as stream:
            stream.truncate(PEAK.size)
            peak = mmap.mmap(stream.fileno(), PEAK.size)
        self._tracekv_counters_mmap = counters
        self._tracekv_peak_mmap = peak
        self._tracekv_block_writer = LineAppender(folder / "gpu_block_events.jsonl")

        def publish(hits, allocations, evictions):
            COUNTERS.pack_into(counters, 0, hits, allocations, evictions)
            record_active_peak(peak, pool.num_gpu_blocks - 1, pool.free_block_queue.num_free_blocks)

        install_queue(pool, policy, publish, event_sink=self._tracekv_block_writer.write_events)
        self._tracekv_queue = pool.free_block_queue
        self._tracekv_events = folder / "gpu_reorders.jsonl"
        self._tracekv_completed = 0
        self._tracekv_control_listener = None
        receipt = {
            "gpu_policy": policy,
            "version": self._tracekv_queue.version,
            "pid": os.getpid(),
            "blocks": pool.num_gpu_blocks,
        }
        self._write_policy_receipt(receipt)
        control = os.environ.get("TRACEKV_GPU_POLICY_SOCKET")
        if control:
            from tools.live_cache import serve_gpu_policy
            self._tracekv_control_listener = serve_gpu_policy(control, self)

    def _write_policy_receipt(self, receipt):
        path = self._tracekv_folder / "gpu_policy.json"
        payload = json.dumps(receipt)
        temp = None
        try:
            with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as handle:
                temp = Path(handle.name)
                handle.write(payload)
            temp.replace(path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    def _is_idle(self):
        if getattr(self, "running", None) or getattr(self, "waiting", None):
            return False
        return self._tracekv_queue.num_free_blocks == self._tracekv_queue.capacity

    def gpu_policy_status(self):
        with self._tracekv_lock:
            queue = self._tracekv_queue
            return {
                "gpu_policy": queue.policy,
                "version": queue.version,
                "blocks": self._tracekv_pool.num_gpu_blocks,
                "capacity": queue.capacity,
                "num_free_blocks": queue.num_free_blocks,
                "idle": self._is_idle(),
                "counters": queue.snapshot_counters(),
                "pid": os.getpid(),
            }

    def switch_gpu_policy(self, new_policy, *, reset_cache=True):
        with self._tracekv_lock:
            if new_policy not in GPU_POLICIES:
                raise ValueError(f"Unsupported GPU cache policy: {new_policy}")
            if not self._is_idle():
                raise BlockingIOError("GPU scheduler is busy")
            pool = self._tracekv_pool
            queue = self._tracekv_queue
            cache_reset = False
            if reset_cache:
                if not pool.reset_prefix_cache():
                    raise BlockingIOError("GPU prefix cache reset busy")
                cache_reset = True
            ack = queue.switch_policy(new_policy, reset_cache=False)
            receipt = {
                "previous": ack["previous"],
                "gpu_policy": ack["gpu_policy"],
                "version": ack["version"],
                "cache_reset": cache_reset,
                "pid": os.getpid(),
                "blocks": pool.num_gpu_blocks,
            }
            self._write_policy_receipt(receipt)
            return receipt

    def schedule(self, *args, **kwargs):
        with self._tracekv_lock:
            return super().schedule(*args, **kwargs)

    def update_from_output(self, *args, **kwargs):
        with self._tracekv_lock:
            return super().update_from_output(*args, **kwargs)

    def add_request(self, *args, **kwargs):
        with self._tracekv_lock:
            return super().add_request(*args, **kwargs)

    def finish_requests(self, *args, **kwargs):
        with self._tracekv_lock:
            return super().finish_requests(*args, **kwargs)

    def _free_blocks(self, request):
        # Scheduler._free_blocks is called on terminal release, unlike
        # KVCacheManager.free which also runs during preemption.
        with self._tracekv_lock:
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
