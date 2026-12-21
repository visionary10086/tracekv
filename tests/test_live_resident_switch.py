"""Offline regression tests for WP-1: resident model reuse, GPU/CPU runtime policy switching,
cache isolation, GPU block event slicing, and stage timing instrumentation."""

from collections import OrderedDict
import importlib
import json
import multiprocessing
import os
from pathlib import Path
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from contracts.cache import CPU_POLICIES, GPU_POLICIES
from policy.gpu import COUNTERS, GPUFreeQueue, LineAppender, install_queue, read_counters
from tools import launch_vllm, live_cache, run_experiment


class FreeList(list):
    @property
    def num_free_blocks(self):
        return len(self)

    def get_all_free_blocks(self):
        return list(self)

    def append_n(self, blocks):
        self.extend(blocks)

    def popleft_n(self, n):
        result = self[:n]
        del self[:n]
        return result


def _make_fake_vllm_gpu_modules():
    """Build lightweight in-memory vLLM scheduler stubs without importing real vLLM."""
    vllm_mod = ModuleType("vllm")
    vllm_v1 = ModuleType("vllm.v1")
    vllm_core = ModuleType("vllm.v1.core")
    vllm_sched_pkg = ModuleType("vllm.v1.core.sched")
    vllm_sched_mod = ModuleType("vllm.v1.core.sched.scheduler")
    vllm_req_mod = ModuleType("vllm.v1.request")

    class FakeRequestStatus:
        FINISHED_STOPPED = "FINISHED_STOPPED"
        FINISHED_LENGTH_CAPPED = "FINISHED_LENGTH_CAPPED"
        RUNNING = "RUNNING"

    class FakeScheduler:
        def __init__(self, kv_cache_manager):
            self.kv_cache_manager = kv_cache_manager
            self.running = []
            self.waiting = []
            self.schedule_calls = 0

        def schedule(self):
            self.schedule_calls += 1
            return {"scheduled": len(self.running)}

        def update_from_output(self, sched_out, runner_out):
            return {"updated": True}

        def add_request(self, request):
            self.waiting.append(request)

        def finish_requests(self, request_ids, finished_status):
            self.running = [r for r in self.running if getattr(r, "request_id", None) not in request_ids]

        def _free_blocks(self, request):
            pass

    vllm_sched_mod.Scheduler = FakeScheduler
    vllm_req_mod.RequestStatus = FakeRequestStatus
    return {
        "vllm": vllm_mod,
        "vllm.v1": vllm_v1,
        "vllm.v1.core": vllm_core,
        "vllm.v1.core.sched": vllm_sched_pkg,
        "vllm.v1.core.sched.scheduler": vllm_sched_mod,
        "vllm.v1.request": vllm_req_mod,
    }


def _make_fake_vllm_offload_modules():
    """Build lightweight in-memory vLLM 0.11.2 CPU offload stubs matching CPUBackend & LRUOffloadingManager."""
    torch_mod = ModuleType("torch")
    vllm_mod = ModuleType("vllm")
    vllm_v1 = ModuleType("vllm.v1")
    kv_offload = ModuleType("vllm.v1.kv_offload")
    cpu_mod = ModuleType("vllm.v1.kv_offload.cpu")
    mediums_mod = ModuleType("vllm.v1.kv_offload.mediums")
    worker_pkg = ModuleType("vllm.v1.kv_offload.worker")
    worker_mod = ModuleType("vllm.v1.kv_offload.worker.worker")
    lru_mod = ModuleType("vllm.v1.kv_offload.lru_manager")
    abstract_mod = ModuleType("vllm.v1.kv_offload.abstract")

    class FakeOffloadingEvent:
        def __init__(self, block_hashes, block_size, medium, removed=False):
            self.block_hashes = block_hashes
            self.block_size = block_size
            self.medium = medium
            self.removed = removed

    class FakeAllocatedBlock:
        def __init__(self, block_id):
            self.block_id = block_id

    class FakeBlockStatus:
        def __init__(self, block):
            self.block = block
            self.ref_cnt = -1

        @property
        def is_ready(self):
            return self.ref_cnt >= 0

    class FakeCPUBackend:
        def __init__(self, block_size=16, num_blocks=4):
            self.block_size = block_size
            self.num_blocks = num_blocks
            self.medium = "CPU"
            self.num_allocated_blocks = 0
            self.allocated_blocks_free_list = []
            self.freed_calls = []

        def get_num_free_blocks(self):
            return len(self.allocated_blocks_free_list) + self.num_blocks - self.num_allocated_blocks

        def allocate_blocks(self, block_hashes):
            allocated = []
            for _ in block_hashes:
                if self.allocated_blocks_free_list:
                    bid = self.allocated_blocks_free_list.pop()
                elif self.num_allocated_blocks < self.num_blocks:
                    bid = self.num_allocated_blocks
                    self.num_allocated_blocks += 1
                else:
                    raise RuntimeError("Out of CPU blocks")
                allocated.append(FakeAllocatedBlock(bid))
            return allocated

        def free(self, block):
            bid = block.block_id if hasattr(block, "block_id") else block
            self.allocated_blocks_free_list.append(bid)
            self.freed_calls.append(bid)

    class FakePrepareStoreOutput:
        def __init__(self, to_store, evicted):
            self.block_hashes_to_store = to_store
            self.block_hashes_evicted = evicted

    class FakeLRUOffloadingManager:
        def __init__(self, backend, enable_events=False):
            self.backend = backend
            self.blocks = OrderedDict()
            self.events = [] if enable_events else None

        def lookup(self, block_hashes):
            hits = 0
            for h in block_hashes:
                st = self.blocks.get(h)
                if st is None or not st.is_ready:
                    break
                hits += 1
            return hits

        def take_events(self):
            if self.events is None:
                return []
            out = list(self.events)
            self.events.clear()
            return out

        def prepare_load(self, block_hashes):
            for h in block_hashes:
                self.blocks[h].ref_cnt += 1
            return True

        def touch(self, block_hashes):
            for h in block_hashes:
                if h in self.blocks:
                    self.blocks.move_to_end(h)

        def complete_load(self, block_hashes):
            for h in block_hashes:
                self.blocks[h].ref_cnt -= 1

        def prepare_store(self, block_hashes):
            to_store = [h for h in block_hashes if h not in self.blocks]
            if not to_store:
                return FakePrepareStoreOutput([], [])
            needed = max(0, len(to_store) - self.backend.get_num_free_blocks())
            evicted = []
            for h, st in list(self.blocks.items()):
                if len(evicted) >= needed:
                    break
                if st.is_ready and st.ref_cnt == 0:
                    evicted.append(h)
            if len(evicted) < needed:
                return None
            for h in evicted:
                st = self.blocks.pop(h)
                self.backend.free(st.block)
            allocated = self.backend.allocate_blocks(to_store)
            for h, blk in zip(to_store, allocated):
                self.blocks[h] = FakeBlockStatus(blk)
            if self.events is not None and evicted:
                self.events.append(FakeOffloadingEvent(evicted, self.backend.block_size, self.backend.medium, removed=True))
            return FakePrepareStoreOutput(to_store, evicted)

        def complete_store(self, block_hashes, success=True):
            for h in block_hashes:
                st = self.blocks.get(h)
                if st is None:
                    continue
                if success:
                    st.ref_cnt = 0
                else:
                    del self.blocks[h]
                    self.backend.free(st.block)

    class FakeCPUOffloadingSpec:
        def __init__(self, vllm_config):
            self.extra_config = {}
            self.eviction_policy = "lru"

    class FakeGPULoadStoreSpec:
        def __init__(self, block_ids):
            self.block_ids = block_ids

    class FakeOffloadingHandler:
        pass

    cpu_mod.CPUOffloadingSpec = FakeCPUOffloadingSpec
    mediums_mod.GPULoadStoreSpec = FakeGPULoadStoreSpec
    worker_mod.OffloadingHandler = FakeOffloadingHandler
    lru_mod.LRUOffloadingManager = FakeLRUOffloadingManager
    abstract_mod.OffloadingEvent = FakeOffloadingEvent

    modules = {
        "torch": torch_mod,
        "vllm": vllm_mod,
        "vllm.v1": vllm_v1,
        "vllm.v1.kv_offload": kv_offload,
        "vllm.v1.kv_offload.cpu": cpu_mod,
        "vllm.v1.kv_offload.mediums": mediums_mod,
        "vllm.v1.kv_offload.worker": worker_pkg,
        "vllm.v1.kv_offload.worker.worker": worker_mod,
        "vllm.v1.kv_offload.lru_manager": lru_mod,
        "vllm.v1.kv_offload.abstract": abstract_mod,
    }
    return modules, FakeCPUBackend


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_dead(pid: int, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.03)
    return not _pid_alive(pid)


def _resident_worker_harness(child_pipe, socket_dir: str, events_file: str):
    """Run tools.live_cache._worker with a stubbed execute() that spawns dummy session-leader servers."""
    import tools.live_cache as lc
    import tools.run_experiment as rx

    def fake_validate(cfg):
        return cfg

    def fake_execute(out, cfg, live=None):
        reused = live["server"] is not None
        if not reused:
            proc = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                start_new_session=True,
            )
            live["server"] = proc
            Path(live["gpu_socket"]).write_text("dummy-gpu-sock", encoding="utf-8")
            if cfg["policy"] != "gpu_only":
                Path(live["socket"]).write_text("dummy-cpu-sock", encoding="utf-8")
        event = {
            "run": out.name,
            "policy": cfg["policy"],
            "gpu_policy": cfg.get("gpu_policy"),
            "requests": cfg.get("requests"),
            "cpu_kv_blocks": cfg.get("cpu_kv_blocks", 0),
            "reused": reused,
            "server_pid": live["server"].pid,
            "has_gpu_socket": bool(live.get("gpu_socket")),
            "has_cpu_socket": bool(live.get("socket")),
            "dir_mode": oct(stat.S_IMODE(os.stat(Path(live["gpu_socket"]).parent).st_mode)),
        }
        with Path(events_file).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event) + "\n")
        manifest_path = out / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["runner_ready"] = True
        manifest["reused_server"] = reused
        manifest["live_policy"] = {
            "policy": cfg["policy"],
            "gpu_policy": cfg.get("gpu_policy"),
            "reused": reused,
            "server_pid": live["server"].pid,
        }
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return 0

    with patch.object(rx, "validate_config", fake_validate), \
            patch.object(rx, "execute", fake_execute):
        lc._worker(child_pipe, socket_dir=socket_dir)


class TestGPUFreeQueueRuntimeSwitch(unittest.TestCase):
    def _make_queue(self, policy="gpu_lru", n=4, *, hashed=True, event_sink=None):
        blocks = FreeList(
            SimpleNamespace(block_id=i, block_hash=(f"h{i}" if hashed else None), ref_cnt=0, is_null=False)
            for i in range(n)
        )
        counters = []
        queue = GPUFreeQueue(blocks, policy, n, lambda h, a, e: counters.append((h, a, e)), event_sink=event_sink)
        return queue, blocks, counters

    def test_all_four_gpu_policies_pairwise_switch_and_cache_reset(self):
        queue, blocks, _ = self._make_queue("gpu_lru", n=4, hashed=True)
        expected_version = 0
        for target in (*GPU_POLICIES, *reversed(GPU_POLICIES)):
            with self.subTest(target=target):
                # Put fresh hashes before each reset_cache=True switch
                for idx, blk in enumerate(blocks):
                    blk.block_hash = f"hash-{expected_version}-{idx}"
                if queue.index is not None:
                    queue.reset()
                ack = queue.switch_policy(target, reset_cache=True)
                expected_version += 1
                self.assertEqual(ack["gpu_policy"], target)
                self.assertEqual(ack["version"], expected_version)
                self.assertTrue(ack["cache_reset"])
                self.assertEqual(queue.policy, target)
                self.assertEqual(queue.version, expected_version)
                # All cached block hashes must be cleared when reset_cache=True
                self.assertTrue(all(b.block_hash is None for b in blocks))
                if target == "gpu_lru":
                    self.assertIsNone(queue.index)
                else:
                    self.assertIsNotNone(queue.index)
                    self.assertEqual(queue.cached, {})
                    self.assertEqual(len(queue.empty), 4)

    def test_pairwise_switch_without_reset_preserves_cached_blocks(self):
        queue, blocks, _ = self._make_queue("gpu_lru", n=4, hashed=True)
        for src_idx, target in enumerate(("gpu_lfu", "gpu_clock", "gpu_slru", "gpu_lru", "gpu_slru", "gpu_lfu")):
            ack = queue.switch_policy(target, reset_cache=False)
            self.assertFalse(ack["cache_reset"])
            self.assertEqual(ack["gpu_policy"], target)
            self.assertEqual(ack["version"], src_idx + 1)
            self.assertTrue(all(b.block_hash is not None for b in blocks))
            if target != "gpu_lru":
                self.assertEqual(len(queue.cached), 4)
                self.assertEqual(len(queue.empty), 0)
        # Pop and verify all 4 blocks are evictable under the active policy
        popped = queue.popleft_n(4)
        self.assertEqual(len(popped), 4)
        self.assertEqual(queue.snapshot_counters(), {"prefix_block_hits": 0, "allocated_blocks": 4, "evicted_blocks": 4})
        queue.reset_stats()
        self.assertEqual(queue.snapshot_counters(), {"prefix_block_hits": 0, "allocated_blocks": 0, "evicted_blocks": 0})

    def test_inflight_blocks_raise_blocking_io_until_released(self):
        queue, blocks, _ = self._make_queue("gpu_lfu", n=3, hashed=True)
        in_use = queue.popleft()
        in_use.ref_cnt = 1
        with self.assertRaisesRegex(BlockingIOError, "GPU KV blocks in use"):
            queue.switch_policy("gpu_clock", reset_cache=True)
        # Policy and version must remain untouched after failed switch
        self.assertEqual(queue.policy, "gpu_lfu")
        self.assertEqual(queue.version, 0)
        # Release block back and retry
        in_use.ref_cnt = 0
        queue.append(in_use)
        ack = queue.switch_policy("gpu_clock", reset_cache=True)
        self.assertEqual(ack["previous"], "gpu_lfu")
        self.assertEqual(ack["gpu_policy"], "gpu_clock")
        self.assertEqual(ack["version"], 1)
        self.assertTrue(ack["cache_reset"])
        with self.assertRaises(ValueError):
            queue.switch_policy("gpu_invalid")

    def test_gpu_block_event_logging_to_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gpu_block_events.jsonl"
            writer = LineAppender(path)
            queue, blocks, _ = self._make_queue("gpu_lfu", n=3, hashed=True, event_sink=writer.write_events)
            blk = blocks[0]
            queue.remove(blk)
            queue.record_hits([[blk]])
            queue.append(blk)
            popped = queue.popleft()
            writer.close()

            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            ops = [row["operation"] for row in rows]
            self.assertIn("hit", ops)
            self.assertIn("release", ops)
            self.assertIn("evict", ops)
            self.assertIn("allocate", ops)
            for row in rows:
                self.assertIn("monotonic_ns", row)
                self.assertIn("block_hash", row)
                self.assertIsInstance(row["monotonic_ns"], int)
            self.assertIsNotNone(popped)


class TestTraceKVGPUSchedulerSocket(unittest.TestCase):
    def test_scheduler_socket_status_busy_drain_switch_and_plain_fallback(self):
        fake_mods = _make_fake_vllm_gpu_modules()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "server"
            folder.mkdir()
            sock_path = str(Path(tmp) / "gpu_policy.sock")
            blocks = FreeList(
                SimpleNamespace(block_id=i, block_hash=f"bh-{i}", ref_cnt=0, is_null=False)
                for i in range(3)
            )
            reset_calls = []

            def fake_reset_prefix_cache():
                reset_calls.append(True)
                for b in blocks:
                    b.block_hash = None
                return True

            pool = SimpleNamespace(
                enable_caching=True,
                free_block_queue=blocks,
                num_gpu_blocks=4,
                reset_prefix_cache=fake_reset_prefix_cache,
                touch=lambda groups: None,
            )
            kv_mgr = SimpleNamespace(block_pool=pool)

            with patch.dict(sys.modules, fake_mods), \
                    patch.dict(os.environ, {
                        "TRACEKV_GPU_TRACE_DIR": str(folder),
                        "TRACEKV_GPU_POLICY": "gpu_lru",
                        "TRACEKV_GPU_POLICY_SOCKET": sock_path,
                    }):
                sys.modules.pop("tools.tracekv_gpu", None)
                tracekv_gpu = importlib.import_module("tools.tracekv_gpu")
                sched = tracekv_gpu.TraceKVGPUScheduler(kv_mgr)
                try:
                    # Initial status
                    status = live_cache.gpu_status(sock_path)
                    self.assertEqual(status["gpu_policy"], "gpu_lru")
                    self.assertEqual(status["version"], 0)
                    self.assertTrue(status["idle"])

                    # Mark scheduler busy with a running request, then release asynchronously
                    sched.running.append(SimpleNamespace(request_id="req-1"))

                    def release_later():
                        time.sleep(0.12)
                        with sched._tracekv_lock:
                            sched.running.clear()

                    t = threading.Thread(target=release_later)
                    t.start()
                    ack = live_cache.switch_gpu(sock_path, "gpu_lfu", reset_cache=True)
                    t.join(timeout=2)

                    self.assertEqual(ack["previous"], "gpu_lru")
                    self.assertEqual(ack["gpu_policy"], "gpu_lfu")
                    self.assertEqual(ack["version"], 1)
                    self.assertTrue(ack["cache_reset"])
                    self.assertEqual(ack["pid"], os.getpid())
                    self.assertEqual(len(reset_calls), 1)
                    self.assertTrue(all(b.block_hash is None for b in blocks))

                    # gpu_policy.json updated synchronously
                    receipt = json.loads((folder / "gpu_policy.json").read_text(encoding="utf-8"))
                    self.assertEqual(receipt["gpu_policy"], "gpu_lfu")
                    self.assertEqual(receipt["version"], 1)
                    self.assertTrue(receipt["cache_reset"])

                    # Plain-text fallback protocol over the same Unix socket
                    with socket.socket(socket.AF_UNIX) as client:
                        client.connect(sock_path)
                        client.sendall(b"gpu_slru\n")
                        plain_reply = json.loads(client.makefile("rb").read(4096))
                    self.assertEqual(plain_reply["gpu_policy"], "gpu_slru")
                    self.assertEqual(plain_reply["version"], 2)
                    self.assertTrue(plain_reply["cache_reset"])

                    # Verify GPU block events file is populated
                    blk = pool.free_block_queue.popleft()
                    blk.block_hash = "new-hash"
                    pool.touch([[blk]])
                    pool.free_block_queue.append(blk)
                    sched._tracekv_block_writer.flush()
                    events = [
                        json.loads(line)
                        for line in (folder / "gpu_block_events.jsonl").read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    ]
                    self.assertTrue(any(e["operation"] == "hit" and e["block_hash"] == "new-hash" for e in events))
                finally:
                    if sched._tracekv_control_listener is not None:
                        sched._tracekv_control_listener.close()
                    sched._tracekv_block_writer.close()
                    sched._tracekv_counters_mmap.close()
                    sched._tracekv_peak_mmap.close()
                    sys.modules.pop("tools.tracekv_gpu", None)


class TestCPUOffloadSwitchAndCacheReset(unittest.TestCase):
    def test_cpu_switch_reset_cache_and_legacy_plaintext_protocol(self):
        fake_mods, FakeCPUBackend = _make_fake_vllm_offload_modules()
        with patch.dict(sys.modules, fake_mods):
            sys.modules.pop("tools.tracekv_offload", None)
            tracekv_offload = importlib.import_module("tools.tracekv_offload")
            try:
                backend = FakeCPUBackend(block_size=16, num_blocks=4)
                manager = tracekv_offload.PolicyOffloadingManager(backend, "lru", enable_events=True, seed=7)

                # Store 3 blocks and leave one storing (not ready)
                manager.prepare_store([b"A", b"B", b"C"])
                self.assertEqual(backend.get_num_free_blocks(), 1)
                with self.assertRaises(BlockingIOError):
                    manager.switch_policy("lfu", reset_cache=True)

                manager.complete_store([b"A", b"B", b"C"])
                # Start a load on A -> ref_cnt > 0 must block switch
                manager.prepare_load([b"A"])
                with self.assertRaises(BlockingIOError):
                    manager.switch_policy("lfu", reset_cache=True)
                manager.complete_load([b"A"])

                with tempfile.TemporaryDirectory() as tmp:
                    sock_path = str(Path(tmp) / "policy.sock")
                    listener = live_cache.serve_policy(sock_path, manager)
                    try:
                        # 1) Legacy plain-text line protocol ("fifo\n") keeps blocks (reset_cache=False)
                        with socket.socket(socket.AF_UNIX) as client:
                            client.connect(sock_path)
                            client.sendall(b"fifo\n")
                            legacy_reply = json.loads(client.makefile("rb").read(4096))
                        self.assertEqual(legacy_reply["algorithm"], "fifo")
                        self.assertFalse(legacy_reply["cache_reset"])
                        self.assertEqual(legacy_reply["occupied_blocks"], 3)
                        self.assertEqual(len(manager.blocks), 3)
                        self.assertEqual(backend.get_num_free_blocks(), 1)

                        # 2) Same algorithm without reset does NOT increment version
                        ver_before = legacy_reply["version"]
                        same_ack = live_cache.switch(sock_path, "cpu_fifo", reset_cache=False)
                        self.assertEqual(same_ack["version"], ver_before)
                        self.assertFalse(same_ack["cache_reset"])
                        self.assertEqual(same_ack["occupied_blocks"], 3)

                        # 3) New JSON protocol with reset_cache=True frees all blocks & restores backend capacity
                        reset_ack = live_cache.switch(sock_path, "cpu_lfu", reset_cache=True)
                        self.assertEqual(reset_ack["previous"], "fifo")
                        self.assertEqual(reset_ack["algorithm"], "lfu")
                        self.assertTrue(reset_ack["cache_reset"])
                        self.assertEqual(reset_ack["occupied_blocks"], 0)
                        self.assertEqual(reset_ack["version"], ver_before + 1)
                        self.assertEqual(len(manager.blocks), 0)
                        self.assertEqual(len(manager.replacement.entries), 0)
                        self.assertEqual(backend.allocated_blocks_free_list, [])
                        self.assertEqual(backend.num_allocated_blocks, 0)
                        self.assertEqual(backend.get_num_free_blocks(), backend.num_blocks)
                        # Events recorded removal
                        events = manager.take_events()
                        self.assertTrue(any(ev.removed and set(ev.block_hashes) == {b"A", b"B", b"C"} for ev in events))

                        # 4) Verify fresh cache works cleanly after reset
                        res = manager.prepare_store([b"X", b"Y"])
                        self.assertEqual(res.block_hashes_to_store, [b"X", b"Y"])
                        manager.complete_store([b"X", b"Y"])
                        self.assertEqual(backend.get_num_free_blocks(), 2)
                    finally:
                        listener.close()
            finally:
                sys.modules.pop("tools.tracekv_offload", None)


class TestEngineSignature(unittest.TestCase):
    def _base_cfg(self):
        return {
            "model_path": "/opt/models/qwen",
            "backend": "vllm",
            "served_name": "tracekv-model",
            "vllm_version": "0.11.2",
            "policy": "cpu_lru",
            "gpu_policy": "gpu_lru",
            "gpu_kv_blocks": 64,
            "cpu_kv_blocks": 128,
            "max_model_len": 1024,
            "max_num_seqs": 4,
            "port": 8000,
            "batch_invariant": False,
            "seed": 0,
            "requests": 20,
            "warmup": 2,
            "concurrency": 1,
            "sample_interval_ms": 1000,
        }

    def test_runtime_only_changes_keep_identical_signature(self):
        base = self._base_cfg()
        sig = live_cache.engine_signature(base)
        for patch_fields in (
            {"gpu_policy": "gpu_lfu"},
            {"gpu_policy": "gpu_slru"},
            {"policy": "cpu_lfu"},
            {"policy": "cpu_clock", "gpu_policy": "gpu_clock"},
            {"requests": 100},
            {"warmup": 0, "concurrency": 4, "sample_interval_ms": 250},
        ):
            with self.subTest(patch=patch_fields):
                self.assertEqual(live_cache.engine_signature(dict(base, **patch_fields)), sig)

    def test_structural_changes_produce_different_signature(self):
        base = self._base_cfg()
        sig = live_cache.engine_signature(base)
        for patch_fields in (
            {"policy": "gpu_only", "cpu_kv_blocks": 0},
            {"cpu_kv_blocks": 256},
            {"gpu_kv_blocks": 128},
            {"model_path": "/opt/models/other"},
            {"max_model_len": 2048},
            {"max_num_seqs": 8},
            {"port": 8001},
            {"batch_invariant": True},
            {"seed": 42},
        ):
            with self.subTest(patch=patch_fields):
                self.assertNotEqual(live_cache.engine_signature(dict(base, **patch_fields)), sig)

    def test_gpu_only_policy_switch_keeps_signature(self):
        gpu_base = dict(self._base_cfg(), policy="gpu_only", cpu_kv_blocks=0)
        self.assertEqual(
            live_cache.engine_signature(gpu_base),
            live_cache.engine_signature(dict(gpu_base, gpu_policy="gpu_slru", requests=50, concurrency=2)),
        )


class TestLiveSessionMultiRoundAndRestart(unittest.TestCase):
    def test_worker_reuses_and_restarts_on_signature_change_and_cleans_up_on_sigterm(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sock_dir = tmp_path / "tracekv-live-test"
            events_file = tmp_path / "events.jsonl"
            test_port = 18981

            configs = [
                ("run-1", {"policy": "gpu_only", "gpu_policy": "gpu_lru", "gpu_kv_blocks": 64,
                           "cpu_kv_blocks": 0, "port": test_port, "requests": 4}),
                ("run-2", {"policy": "gpu_only", "gpu_policy": "gpu_lfu", "gpu_kv_blocks": 64,
                           "cpu_kv_blocks": 0, "port": test_port, "requests": 10}),
                ("run-3", {"policy": "cpu_lru", "gpu_policy": "gpu_lfu", "gpu_kv_blocks": 64,
                           "cpu_kv_blocks": 32, "port": test_port, "requests": 10}),
                ("run-4", {"policy": "cpu_clock", "gpu_policy": "gpu_slru", "gpu_kv_blocks": 64,
                           "cpu_kv_blocks": 32, "port": test_port, "requests": 25, "concurrency": 2}),
                ("run-5", {"policy": "cpu_clock", "gpu_policy": "gpu_slru", "gpu_kv_blocks": 64,
                           "cpu_kv_blocks": 64, "port": test_port, "requests": 25}),
            ]
            run_dirs = []
            for name, cfg in configs:
                out = tmp_path / name
                out.mkdir()
                (out / "manifest.json").write_text(json.dumps({"config": cfg}), encoding="utf-8")
                run_dirs.append(out)

            ctx = multiprocessing.get_context("spawn")
            parent_pipe, child_pipe = ctx.Pipe()
            proc = ctx.Process(
                target=_resident_worker_harness,
                args=(child_pipe, str(sock_dir), str(events_file)),
            )
            proc.start()
            child_pipe.close()
            pids_seen = []
            try:
                for out in run_dirs:
                    parent_pipe.send(out)
                    self.assertTrue(parent_pipe.poll(10), f"{out.name} timed out")
                    sock_path, err = parent_pipe.recv()
                    self.assertIsNone(err, f"Unexpected worker error on {out.name}: {err}")
                    self.assertTrue(sock_path)

                events = [json.loads(line) for line in events_file.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(events), 5)
                pids_seen = [e["server_pid"] for e in events]

                # Round 1 -> Round 2 (gpu_only, gpu_lru -> gpu_lfu, requests 4 -> 10): 0 restart!
                self.assertFalse(events[0]["reused"])
                self.assertTrue(events[1]["reused"])
                self.assertEqual(events[0]["server_pid"], events[1]["server_pid"])
                self.assertEqual(events[0]["dir_mode"], "0o700")

                # Round 2 -> Round 3 (gpu_only -> cpu_lru): restarted cleanly, old server stopped
                self.assertFalse(events[2]["reused"])
                self.assertNotEqual(events[2]["server_pid"], events[1]["server_pid"])
                self.assertTrue(_wait_dead(events[1]["server_pid"]))

                # Round 3 -> Round 4 (cpu_lru -> cpu_clock, gpu_lfu -> gpu_slru, requests 10 -> 25): 0 restart!
                self.assertTrue(events[3]["reused"])
                self.assertEqual(events[3]["server_pid"], events[2]["server_pid"])

                # Round 4 -> Round 5 (cpu_kv_blocks 32 -> 64): restarted cleanly
                self.assertFalse(events[4]["reused"])
                self.assertNotEqual(events[4]["server_pid"], events[3]["server_pid"])
                self.assertTrue(_wait_dead(events[3]["server_pid"]))

                # Terminate worker via SIGTERM and verify final server & socket dir are cleaned up
                last_pid = events[4]["server_pid"]
                self.assertTrue(_pid_alive(last_pid))
                proc.terminate()
                proc.join(10)
                self.assertFalse(proc.is_alive())
                self.assertTrue(_wait_dead(last_pid))
                self.assertFalse(sock_dir.exists())
            finally:
                parent_pipe.close()
                if proc.is_alive():
                    proc.kill()
                    proc.join(5)
                for pid in set(pids_seen):
                    if _pid_alive(pid):
                        try:
                            os.killpg(pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass

    def test_launch_vllm_propagates_gpu_policy_socket_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "server"
            argv = [
                "launch_vllm.py", "--model", tmp, "--out", str(out),
                "--expected-version", "0.11.2", "--gpu-policy", "gpu_lfu",
                "--num-gpu-blocks-override", "33",
            ]
            with patch.object(sys, "argv", argv), \
                    patch.dict(os.environ, {
                        "TRACEKV_GPU_POLICY_SOCKET": "/tmp/tracekv-live-x/gpu_policy.sock",
                        "TRACEKV_POLICY_SOCKET": "/tmp/tracekv-live-x/policy.sock",
                    }), \
                    patch.object(launch_vllm.platform, "system", return_value="Linux"), \
                    patch.object(launch_vllm.importlib.metadata, "version", return_value="0.11.2"), \
                    patch.object(launch_vllm.subprocess, "run") as mock_run:
                mock_run.return_value.returncode = 0
                mock_run.return_value.stdout = ""
                self.assertEqual(launch_vllm.main(), 0)
                # Second subprocess.run call is the vLLM server (first is pip freeze)
                server_env = mock_run.call_args_list[-1].kwargs["env"]
                self.assertEqual(server_env["TRACEKV_GPU_POLICY_SOCKET"], "/tmp/tracekv-live-x/gpu_policy.sock")
                self.assertEqual(server_env["TRACEKV_GPU_POLICY"], "gpu_lfu")
                # gpu_only run (--cpu-kv-blocks omitted) must NOT leak TRACEKV_POLICY_SOCKET
                self.assertNotIn("TRACEKV_POLICY_SOCKET", server_env)


class TestExecuteManifestTimingsAndIsolation(unittest.TestCase):
    def _make_base_cfg(self, model_dir: Path, workload_path: Path, **overrides):
        cfg = {
            "model_path": str(model_dir),
            "backend": "vllm",
            "served_name": "tracekv-model",
            "vllm_version": "0.11.2",
            "workload_path": str(workload_path),
            "policy": "cpu_lru",
            "gpu_policy": "gpu_lru",
            "requests": 2,
            "warmup": 1,
            "concurrency": 1,
            "max_tokens": 16,
            "gpu_kv_blocks": 32,
            "cpu_kv_blocks": 16,
            "max_model_len": 512,
            "max_num_seqs": 4,
            "port": 18985,
            "sample_interval_ms": 1000,
            "timeout": 30,
            "startup_timeout": 30,
            "trace_profile": "off",
            "seed": 0,
            "batch_invariant": False,
            "ebpf": {"probe_set": "full"},
            "slo_ttft_ms": None,
            "slo_e2e_ms": None,
            "slo_tpot_ms": None,
            "monitoring_profile": {},
        }
        cfg.update(overrides)
        return cfg

    def test_execute_live_reuse_records_stage_timings_switching_phase_and_gpu_event_slice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "model"
            model_dir.mkdir()
            workload = root / "workload.jsonl"
            workload.write_text(
                json.dumps({"id": "c1", "messages": [{"role": "user", "content": "hello"}]}) + "\n",
                encoding="utf-8",
            )

            sock_dir = root / "sock"
            sock_dir.mkdir(mode=0o700)
            gpu_sock = str(sock_dir / "gpu_policy.sock")
            cpu_sock = str(sock_dir / "policy.sock")
            server_dir = root / "run1" / "server"
            server_dir.mkdir(parents=True)

            # Prepare mock GPU & CPU socket servers
            gpu_state = {"gpu_policy": "gpu_lru", "version": 0, "blocks": 32, "cache_reset": False}
            cpu_state = {"algorithm": "lru", "version": 0, "occupied_blocks": 4, "cache_reset": False}
            gpu_switches = []
            cpu_switches = []

            class MockGPUController:
                def gpu_policy_status(self):
                    return dict(gpu_state, pid=os.getpid(), idle=True)

                def switch_gpu_policy(self, new_policy, *, reset_cache=True):
                    prev = gpu_state["gpu_policy"]
                    gpu_state["gpu_policy"] = new_policy
                    gpu_state["version"] += 1
                    gpu_state["cache_reset"] = bool(reset_cache)
                    gpu_switches.append((new_policy, reset_cache))
                    receipt = dict(gpu_state, previous=prev, pid=os.getpid())
                    (server_dir / "gpu_policy.json").write_text(json.dumps(receipt), encoding="utf-8")
                    return receipt

            class MockCPUManager:
                def switch_policy(self, algorithm, *, reset_cache=False):
                    prev = cpu_state["algorithm"]
                    cpu_switches.append((algorithm, reset_cache))
                    if reset_cache:
                        cpu_state["occupied_blocks"] = 0
                        cpu_state["version"] += 1
                    elif prev != algorithm:
                        cpu_state["version"] += 1
                    cpu_state["algorithm"] = algorithm
                    cpu_state["cache_reset"] = bool(reset_cache)
                    return dict(cpu_state, previous=prev, pid=os.getpid())

            gpu_listener = live_cache.serve_gpu_policy(gpu_sock, MockGPUController())
            cpu_listener = live_cache.serve_policy(cpu_sock, MockCPUManager())
            try:
                (server_dir / "gpu_counters.bin").write_bytes(COUNTERS.pack(0, 0, 0))
                (server_dir / "gpu_policy.json").write_text(
                    json.dumps({"gpu_policy": "gpu_lru", "version": 0, "blocks": 32, "pid": os.getpid()}),
                    encoding="utf-8",
                )
                gpu_events_path = server_dir / "gpu_block_events.jsonl"
                gpu_events_path.write_text("", encoding="utf-8")

                fake_server = MagicMock()
                fake_server.pid = os.getpid()
                fake_server.poll.return_value = None

                observed_phases = []
                orig_write_json = run_experiment.write_json

                def spy_write_json(path, value):
                    if Path(path).name == "manifest.json" and isinstance(value, dict) and "phase" in value:
                        observed_phases.append((Path(path).parent.name, value["phase"]))
                    return orig_write_json(path, value)

                def fake_request_one(base, model, case, idx, max_tokens, timeout, **_kwargs):
                    with gpu_events_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({
                            "monotonic_ns": time.monotonic_ns(),
                            "operation": "hit",
                            "block_hash": f"{gpu_state['gpu_policy']}-req-{idx}",
                        }) + "\n")
                    return {
                        "request_id": idx,
                        "case_id": case["id"],
                        "success": True,
                        "started_at_utc": "2026-12-21T00:00:00+00:00",
                        "finished_at_utc": "2026-12-21T00:00:01Z",
                        "output_text": "ok",
                        "finish_reason": "stop",
                    }

                live_state = {
                    "socket": cpu_sock,
                    "cpu_socket": cpu_sock,
                    "gpu_socket": gpu_sock,
                    "server": None,
                    "dir": server_dir,
                }

                # Run 1: Fresh server in live mode
                out1 = root / "run1"
                (out1 / "logs").mkdir(parents=True, exist_ok=True)
                cfg1 = self._make_base_cfg(model_dir, workload, policy="cpu_lru", gpu_policy="gpu_lru")
                orig_write_json(out1 / "manifest.json", {
                    "schema_version": 1, "run_id": "run1", "status": "running", "phase": "queued",
                    "config": cfg1, "recorded_requests": 0, "sources": {},
                })

                # Run 2: Reused server switching BOTH GPU & CPU policy with cache isolation
                out2 = root / "run2"
                (out2 / "logs").mkdir(parents=True, exist_ok=True)
                cfg2 = self._make_base_cfg(model_dir, workload, policy="cpu_clock", gpu_policy="gpu_lfu")
                orig_write_json(out2 / "manifest.json", {
                    "schema_version": 1, "run_id": "run2", "status": "running", "phase": "queued",
                    "config": cfg2, "recorded_requests": 0, "sources": {},
                })

                # Run 3: Reused server in gpu_only mode (no CPU socket switch!)
                out3 = root / "run3"
                (out3 / "logs").mkdir(parents=True, exist_ok=True)
                cfg3 = self._make_base_cfg(model_dir, workload, policy="gpu_only", cpu_kv_blocks=0, gpu_policy="gpu_slru")
                orig_write_json(out3 / "manifest.json", {
                    "schema_version": 1, "run_id": "run3", "status": "running", "phase": "queued",
                    "config": cfg3, "recorded_requests": 0, "sources": {},
                })

                with patch.object(run_experiment, "write_json", side_effect=spy_write_json), \
                        patch.object(run_experiment.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")), \
                        patch.object(run_experiment.subprocess, "Popen", return_value=fake_server) as popen_mock, \
                        patch.object(run_experiment, "get_resource", return_value="ok"), \
                        patch.object(run_experiment, "request_one", side_effect=fake_request_one), \
                        patch.object(run_experiment, "analyze", return_value={}), \
                        patch.object(run_experiment.signal, "signal"):
                    rc1 = run_experiment.execute(out1, cfg1, live_state)
                    self.assertEqual(rc1, 0, json.loads((out1 / "manifest.json").read_text(encoding="utf-8")).get("error"))
                    self.assertEqual(popen_mock.call_count, 1)
                    # Env passed to launcher must include both sockets for cpu_lru
                    launch_env = popen_mock.call_args.kwargs["env"]
                    self.assertEqual(launch_env["TRACEKV_GPU_POLICY_SOCKET"], gpu_sock)
                    self.assertEqual(launch_env["TRACEKV_POLICY_SOCKET"], cpu_sock)

                    rc2 = run_experiment.execute(out2, cfg2, live_state)
                    self.assertEqual(rc2, 0)
                    self.assertEqual(popen_mock.call_count, 1)  # Reused!

                    rc3 = run_experiment.execute(out3, cfg3, live_state)
                    self.assertEqual(rc3, 0)
                    self.assertEqual(popen_mock.call_count, 1)  # Reused!

                m1 = json.loads((out1 / "manifest.json").read_text(encoding="utf-8"))
                m2 = json.loads((out2 / "manifest.json").read_text(encoding="utf-8"))
                m3 = json.loads((out3 / "manifest.json").read_text(encoding="utf-8"))

                # Verify stage timing fields on all manifests
                for name, m in (("run1", m1), ("run2", m2), ("run3", m3)):
                    with self.subTest(run=name):
                        self.assertEqual(m["status"], "completed")
                        self.assertIsInstance(m["reused_server"], bool)
                        for key in (
                            "server_startup_seconds",
                            "policy_switch_seconds",
                            "warmup_seconds",
                            "measurement_seconds",
                            "analysis_seconds",
                        ):
                            self.assertIn(key, m)
                            self.assertIsInstance(m[key], float)
                            self.assertGreaterEqual(m[key], 0.0)

                self.assertFalse(m1["reused_server"])
                self.assertTrue(m2["reused_server"])
                self.assertEqual(m2["server_startup_seconds"], 0.0)
                self.assertEqual(m2["cache_preparation"], "resident model, isolated reset cache, runtime policy switch")
                self.assertEqual(m2["gpu_cache"]["gpu_policy"], "gpu_lfu")
                self.assertTrue(m2["gpu_cache"]["cache_reset"])
                self.assertEqual(m2["live_policy"]["algorithm"], "clock")
                self.assertTrue(m2["live_policy"]["cache_reset"])
                self.assertEqual(m2["live_policy"]["occupied_blocks"], 0)

                # Verify run3 (gpu_only) switched GPU without touching CPU switch
                self.assertTrue(m3["reused_server"])
                self.assertEqual(m3["gpu_cache"]["gpu_policy"], "gpu_slru")
                self.assertEqual(m3["live_policy"]["policy"], "gpu_only")
                self.assertEqual(gpu_switches, [("gpu_lfu", True), ("gpu_slru", True)])
                # CPU switches: run1 start (False), run1 end verify (False), run2 start (True), run2 end verify (False)
                self.assertEqual(cpu_switches, [("lru", False), ("lru", False), ("clock", True), ("clock", False)])

                # Verify switching_policy phase was emitted
                self.assertIn(("run2", "switching_policy"), observed_phases)
                self.assertIn(("run3", "switching_policy"), observed_phases)

                # Verify gpu_block_events.jsonl byte-offset isolation between run1, run2, run3
                e1 = [json.loads(line) for line in (out1 / "gpu_block_events.jsonl").read_text(encoding="utf-8").splitlines()]
                e2 = [json.loads(line) for line in (out2 / "gpu_block_events.jsonl").read_text(encoding="utf-8").splitlines()]
                e3 = [json.loads(line) for line in (out3 / "gpu_block_events.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(e1), 3)  # 1 warmup + 2 requests
                self.assertEqual(len(e2), 3)
                self.assertEqual(len(e3), 3)
                self.assertTrue(all(row["run_id"] == "run1" and row["block_hash"].startswith("gpu_lru-") for row in e1))
                self.assertTrue(all(row["run_id"] == "run2" and row["block_hash"].startswith("gpu_lfu-") for row in e2))
                self.assertTrue(all(row["run_id"] == "run3" and row["block_hash"].startswith("gpu_slru-") for row in e3))
            finally:
                gpu_listener.close()
                cpu_listener.close()


if __name__ == "__main__":
    unittest.main()
