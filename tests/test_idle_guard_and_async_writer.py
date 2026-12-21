"""Unit tests for P2 IdleGuard scheduling gate and AsyncJsonlWriter."""
import json
from pathlib import Path
import tempfile
import threading
import unittest

from collector.async_writer import AsyncJsonlWriter
from policy.idle_guard import IdleGuard


class IdleGuardTests(unittest.TestCase):
    def test_all_six_runtime_states_and_exponential_backoff(self):
        guard = IdleGuard(
            high_gpu_util_pct=85.0,
            high_kv_usage=0.80,
            base_backoff_seconds=60.0,
            max_backoff_seconds=300.0,
            no_gain_threshold=2,
        )

        # 1. Foreground generating -> pause_active_probe
        r1 = guard.evaluate({"kv": {"running_requests": 2, "waiting_requests": 0, "usage_ratio": 0.2}, "gpu": {"utilization_pct": 10.0}}, now=100.0)
        self.assertEqual(r1, {"action": "pause_active_probe", "reason": "foreground_generating", "allow_new_probe": False})

        # 2. Foreground waiting -> pause_active_probe
        r2 = guard.evaluate({"kv": {"running_requests": 0, "waiting_requests": 1, "usage_ratio": 0.2}, "gpu": {"utilization_pct": 10.0}}, now=100.0)
        self.assertEqual(r2, {"action": "pause_active_probe", "reason": "foreground_waiting", "allow_new_probe": False})

        # 3. High GPU util or high KV usage -> lightweight_only
        r3_gpu = guard.evaluate({"running_requests": 0, "waiting_requests": 0, "gpu_util_pct": 90.0, "kv_usage": 0.3}, now=100.0)
        self.assertEqual(r3_gpu, {"action": "lightweight_only", "reason": "high_gpu_load", "allow_new_probe": False})
        r3_kv = guard.evaluate({"kv": {"running_requests": 0, "waiting_requests": 0, "usage_ratio": 0.85}, "gpu": {"utilization_pct": 20.0}}, now=100.0)
        self.assertEqual(r3_kv, {"action": "lightweight_only", "reason": "high_gpu_load", "allow_new_probe": False})

        # 4. Idle -> allow
        idle_snap = {"kv": {"running_requests": 0, "waiting_requests": 0, "usage_ratio": 0.1}, "gpu": {"utilization_pct": 5.0}}
        r4 = guard.evaluate(idle_snap, now=100.0)
        self.assertEqual(r4, {"action": "allow", "reason": "model_idle", "allow_new_probe": True})

        # 5. Immediate abort when foreground request arrives
        self.assertFalse(guard.should_abort_probe(idle_snap))
        self.assertTrue(guard.should_abort_probe({"running_requests": 1, "waiting_requests": 0}))
        self.assertTrue(guard.should_abort_probe({"kv": {"running_requests": 0, "waiting_requests": 3}}))

        # 6. Consecutive no-gain exponential backoff & reset on gain
        self.assertEqual(guard.record_outcome(False, now=100.0), 0.0)  # 1 < threshold(2)
        self.assertTrue(guard.evaluate(idle_snap, now=101.0)["allow_new_probe"])

        self.assertEqual(guard.record_outcome(False, now=100.0), 60.0)  # 2 -> base 60s
        r6 = guard.evaluate(idle_snap, now=120.0)
        self.assertEqual(r6["action"], "backoff_wait")
        self.assertEqual(r6["reason"], "no_gain_backoff")
        self.assertFalse(r6["allow_new_probe"])
        self.assertAlmostEqual(r6["retry_after_seconds"], 40.0)

        # After cooldown expires, allowed again
        self.assertTrue(guard.evaluate(idle_snap, now=161.0)["allow_new_probe"])

        # Exponential growth & cap at max_backoff_seconds
        self.assertEqual(guard.record_outcome(False, now=200.0), 120.0)
        self.assertEqual(guard.record_outcome(False, now=200.0), 240.0)
        self.assertEqual(guard.record_outcome(False, now=200.0), 300.0)  # capped

        # Gain resets backoff immediately
        self.assertEqual(guard.record_outcome(True, now=205.0), 0.0)
        self.assertEqual(guard.consecutive_no_gain, 0)
        self.assertTrue(guard.evaluate(idle_snap, now=205.0)["allow_new_probe"])


class AsyncJsonlWriterTests(unittest.TestCase):
    def test_concurrent_multi_file_writes_zero_loss(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = [root / f"stream_{i}.jsonl" for i in range(4)]
            per_thread = 100
            num_threads = 8

            with AsyncJsonlWriter(flush_interval_s=0.05, batch_size=16) as writer:
                def worker(tid: int):
                    for idx in range(per_thread):
                        target = files[(tid + idx) % len(files)]
                        writer.write(target, {"tid": tid, "idx": idx})

                threads = [threading.Thread(target=worker, args=(t,)) for t in range(num_threads)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                self.assertTrue(writer.flush(timeout=5.0))

            total_rows = 0
            seen = set()
            for path in files:
                lines = path.read_text(encoding="utf-8").splitlines()
                for line in lines:
                    row = json.loads(line)
                    seen.add((row["tid"], row["idx"]))
                    total_rows += 1

            self.assertEqual(total_rows, num_threads * per_thread)
            self.assertEqual(len(seen), num_threads * per_thread)

    def test_write_after_close_raises_and_preserves_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ordered.jsonl"
            writer = AsyncJsonlWriter(flush_interval_s=0.5, batch_size=64)
            for i in range(25):
                writer.write(path, {"seq": i})
            writer.close(timeout=5.0)
            rows = [json.loads(line)["seq"] for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(rows, list(range(25)))
            with self.assertRaises(RuntimeError):
                writer.write(path, {"seq": 26})


if __name__ == "__main__":
    unittest.main()
