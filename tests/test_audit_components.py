"""Exercise queue ownership, protocol framing and worker lifecycle without a GPU."""
from contextlib import nullcontext
from io import BytesIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from collector import managed, system
from collector.ebpf.protocol import frame, status_frame
from policy.gpu import GPUFreeQueue, install_queue, read_counters, COUNTERS, MISS_LIMIT
from tools import live_cache, run_full_experiment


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


class Components(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_gpu_queue_and_binary_counters(self):
        for policy in ("gpu_lru", "gpu_lfu", "gpu_clock", "gpu_slru"):
            with self.subTest(policy=policy):
                blocks = FreeList(SimpleNamespace(block_id=i, block_hash=i or None, ref_cnt=0, is_null=False)
                                  for i in range(3))
                pool = SimpleNamespace(enable_caching=True, free_block_queue=blocks, num_gpu_blocks=4,
                                       reset_prefix_cache=lambda: True, touch=lambda groups: None)
                path = self.root / "gpu_counters.bin"
                install_queue(pool, policy, lambda *counts: path.write_bytes(COUNTERS.pack(*counts)))
                queue = pool.free_block_queue
                hot = blocks[1]
                queue.remove(hot)
                pool.touch([[hot]])
                queue.append(hot)
                self.assertEqual(queue.popleft().block_id, 0)
                # CLOCK scans the original ring. Both reference bits start set,
                # so the first sweep clears both before evicting block 1.
                victim = 1 if policy == "gpu_clock" else 2
                self.assertEqual(queue.popleft().block_id, victim)
                self.assertEqual(read_counters(self.root),
                                 {"prefix_block_hits": 1, "allocated_blocks": 2, "evicted_blocks": 1})
                self.assertTrue(pool.reset_prefix_cache())
                self.assertEqual(queue.popleft().block_id, 3 - victim)
                with self.assertRaises(ValueError):
                    queue.popleft()

    def test_priority_rebuild_requires_reuse_and_idle_queue(self):
        for name in ("gpu_lru", "gpu_clock", "gpu_lfu", "gpu_slru"):
            blocks = FreeList(SimpleNamespace(block_id=i, block_hash=i, ref_cnt=0, is_null=False)
                              for i in range(4))
            q = GPUFreeQueue(blocks, name, 4, lambda *args: None)
            old = q.index
            for _ in range(10):
                self.assertFalse(q.request_finished(0))
            q.request_finished(32)
            for _ in range(MISS_LIMIT - 1):
                self.assertFalse(q.request_finished(0))
            q.request_finished(16)
            hot = blocks[-1]
            q.remove(hot)
            hot.ref_cnt = 1
            q.record_hits([[hot]])
            for _ in range(MISS_LIMIT):
                self.assertFalse(q.request_finished(0))
            self.assertIs(q.index, old)
            hot.ref_cnt = 0
            q.append(hot)
            adaptive = name in ("gpu_lfu", "gpu_slru")
            self.assertEqual(q.request_finished(0), adaptive)
            self.assertEqual(q.index is not old, adaptive)
            self.assertEqual((q.hits, q.allocations, q.evictions), (1, 0, 0))
            self.assertEqual({b.block_hash for b in q.popleft_n(4)}, set(range(4)))

    def test_managed_status_and_v1_fallback(self):
        def connection(reply):
            return nullcontext((None, BytesIO(reply)))
        digest = managed.probe_digest()
        info = {"digest": digest, "missing": {"full": ["x"], "light": []}, "busy": False}
        with patch.object(managed, "connect", return_value=connection(b"TRACEKV_V2 " + json.dumps(info).encode())):
            self.assertEqual(managed.check_service()["probe_sets"], ["light"])
        replies = [connection(b""), connection(("TRACEKV_V1 " + digest).encode())]
        with patch.object(managed, "connect", side_effect=replies):
            self.assertEqual(managed.check_service()["protocol_version"], 1)
        with self.assertRaisesRegex(ValueError, "Upgrade"):
            managed.collect("run", None, 1, [], None, None, version=1, profile="light", start_ticks=1, progress={})
        self.assertEqual(list(managed._stream_v1(BytesIO(b"ok\nTRACEKV_DONE\n"))), ["ok\n"])
        with self.assertRaises(RuntimeError):
            list(managed._stream_v1(BytesIO(b"ok\n")))

    def test_managed_frames_require_matching_session_and_done(self):
        start = status_frame("ATTACHING", profile="sync", session="s")
        data = frame(b"D", b"FUT") + frame(b"D", b"EX|-110\n")
        done = status_frame("DONE", session="s", exit_code=0)
        progress = {}
        self.assertEqual(list(managed._stream_v2(BytesIO(start + data + done), "sync", progress)), ["FUTEX|-110"])
        self.assertEqual(progress["session_id"], "s")
        for bad in (data, start + frame(b"D", b"partial") + done, start + status_frame("DONE", session="other"),
                    start + status_frame("ERROR", message="failed")):
            with self.assertRaises(RuntimeError):
                list(managed._stream_v2(BytesIO(bad), "sync", {}))
        with self.assertRaises(ConnectionError):
            list(managed._stream_v2(BytesIO(start + data), "sync", {}))

    def test_live_session_windows_and_worker_error(self):
        ctx = Mock()
        pipe = Mock()
        ctx.Pipe.return_value = (pipe, Mock())
        with patch.object(live_cache.multiprocessing, "get_context", return_value=ctx):
            session = live_cache.LiveSession()
        ctx.Process.return_value.start.assert_called_once()
        pipe.recv.side_effect = [("socket", None), ("socket", None), (None, "bad window")]
        for policy in ["cpu_lru", "cpu_clock"]:
            out = self.root / policy
            out.mkdir()
            (out / "manifest.json").write_text(json.dumps({"live_policy": policy}))
            self.assertEqual(session.measure(out, Mock()), policy)
        with self.assertRaisesRegex(RuntimeError, "bad window"):
            session.measure(self.root, Mock())
        session.proc.is_alive.return_value = False
        session.close()
        pipe.send.assert_called_with(None)
        pipe.close.assert_called_once()
        session.proc.terminate.assert_not_called()

    def test_live_cancellation_and_stubborn_worker(self):
        session = live_cache.LiveSession.__new__(live_cache.LiveSession)
        session.pipe, session.proc = Mock(), Mock()
        session.pipe.poll.return_value = False
        (self.root / "manifest.json").write_text('{"runner_ready":true}')
        with self.assertRaises(InterruptedError):
            session.measure(self.root, Mock(side_effect=InterruptedError))
        self.assertTrue((self.root / "cancel.flag").exists())
        session.proc.terminate.assert_called_once()
        with patch.object(live_cache, "_kill_recorded_server") as cleanup:
            session.close(force=True)
            cleanup.assert_called_once_with(self.root)
        session.proc.kill.assert_called_once()

    def test_monitor_cleanup_on_collector_error(self):
        with (patch.object(run_full_experiment, "GpuMonitor") as gpu,
              patch.object(run_full_experiment, "SystemMonitor") as host,
              patch.object(run_full_experiment, "run_collector", side_effect=RuntimeError("probe failed")),
              self.assertRaisesRegex(RuntimeError, "probe failed")):
            run_full_experiment.run_orchestrated_experiment("run", 1, self.root / "test")
        gpu.return_value.stop.assert_called_once()
        host.return_value.stop.assert_called_once()

    def test_bad_pressure_does_not_discard_other_values(self):
        (self.root / "memory").write_text("some avg10=nan\nfull avg10=1.5\n")
        with self.assertLogs("collector.system", level="WARNING"):
            values = system._read_psi(self.root)
        self.assertIsNone(values["psi_mem_some_avg10"])
        self.assertEqual(values["psi_mem_full_avg10"], 1.5)
