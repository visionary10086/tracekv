import json
from pathlib import Path
import tempfile
import time
import unittest

from contracts.cache import CPU_POLICIES, GPU_POLICIES
from policy.replay import (
    LIMITATIONS,
    extract_trace,
    replay_candidates,
    simulate_cpu_policy,
    simulate_gpu_policy,
)


class ReplaySimulatorTests(unittest.TestCase):
    def test_hotspot_and_scan_favors_lfu_and_slru_over_lru(self):
        # Capacity = 5: 3 hot blocks (H0, H1, H2) warmed up first, then repeated bursts
        # of 5 unique scan blocks flush pure LRU while LFU and SLRU protect the hot set.
        hot = ["H0", "H1", "H2"]
        trace = []
        # Warm up hot blocks so they are promoted in SLRU and gain frequency in LFU.
        for _ in range(3):
            trace.extend(hot)
        scan_id = 0
        for _ in range(8):
            for _ in range(5):
                trace.append(f"S{scan_id}")
                scan_id += 1
            trace.extend(hot)

        lru = simulate_gpu_policy(trace, 5, "gpu_lru")
        lfu = simulate_gpu_policy(trace, 5, "gpu_lfu")
        slru = simulate_gpu_policy(trace, 5, "gpu_slru")

        self.assertGreater(lfu["hit_rate"], lru["hit_rate"])
        self.assertGreater(slru["hit_rate"], lru["hit_rate"])
        self.assertLess(lfu["recomputed_blocks"], lru["recomputed_blocks"])
        self.assertLess(slru["recomputed_blocks"], lru["recomputed_blocks"])

    def test_hotspot_shift_favors_lru_and_clock_over_static_lfu(self):
        # Capacity = 4: Phase A heavily builds frequency on A0..A3;
        # Phase B shifts to B0..B3 with occasional noise. Static LFU clings to A0..A3
        # while LRU and CLOCK quickly adapt to B0..B3.
        phase_a = ["A0", "A1", "A2", "A3"]
        phase_b = ["B0", "B1", "B2", "B3"]
        trace = []
        for _ in range(12):
            trace.extend(phase_a)
        for _ in range(12):
            trace.extend(phase_b)

        lru = simulate_gpu_policy(trace, 4, "gpu_lru")
        clock = simulate_gpu_policy(trace, 4, "gpu_clock")
        lfu = simulate_gpu_policy(trace, 4, "gpu_lfu")

        self.assertGreater(lru["hit_rate"], lfu["hit_rate"])
        self.assertGreater(clock["hit_rate"], lfu["hit_rate"])

    def test_all_seven_cpu_policies_replay_kv_block_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            events = [
                {"monotonic_ns": 10, "operation": "store", "keys": ["h1", "h2", "h3"]},
                {"monotonic_ns": 20, "operation": "load", "keys": ["h1", "h2"]},
                {"monotonic_ns": 30, "operation": "store", "keys": ["c1", "c2", "c3", "c4"]},
                {"monotonic_ns": 35, "operation": "reserve", "keys": ["c1"]},
                {"monotonic_ns": 40, "operation": "load", "keys": ["h1", "h2", "h3"]},
                {"monotonic_ns": 50, "operation": "miss", "keys": ["c5", "c6"]},
                {"monotonic_ns": 60, "operation": "load", "keys": ["h1", "h2"]},
            ]
            (run_dir / "kv_block_events.jsonl").write_text(
                "\n".join(json.dumps(e) for e in events) + "\n",
                encoding="utf-8",
            )

            report = replay_candidates(
                run_dir,
                gpu_policies=GPU_POLICIES,
                cpu_policies=tuple(CPU_POLICIES.keys()),
                gpu_capacity=4,
                cpu_capacity=4,
                incumbent_gpu="gpu_lru",
                incumbent_cpu="gpu_only",
                seed=42,
            )

            # Verify JSON serializability and top-level contract.
            encoded = json.dumps(report, ensure_ascii=False)
            self.assertIsInstance(encoded, str)
            self.assertEqual(report["status"], "ok")
            self.assertEqual(report["trace_source"], "kv_block_events")
            self.assertEqual(report["total_accesses"], 16)
            self.assertEqual(report["unique_blocks"], 9)
            self.assertEqual(report["limitations"], LIMITATIONS)

            cpu_policies_seen = {row["policy"] for row in report["cpu_results"]}
            self.assertEqual(cpu_policies_seen, set(CPU_POLICIES.keys()))
            for row in report["cpu_results"]:
                self.assertEqual(row["hits"] + row["misses"], report["total_accesses"])
                self.assertEqual(row["recomputed_blocks"], row["misses"])
                self.assertEqual(row["recomputed_tokens_est"], row["misses"] * 16)
                self.assertGreaterEqual(row["hit_rate"], 0.0)
                self.assertLessEqual(row["hit_rate"], 1.0)
                self.assertAlmostEqual(row["hit_rate_delta_vs_incumbent"], row["hit_rate"], places=6)

            # Incumbent should never appear in recommended lists.
            self.assertNotIn("gpu_lru", report["recommended_gpu"])
            self.assertNotIn("gpu_only", report["recommended_cpu"])

            # Direct simulation consistency check for cpu_lru2, cpu_sieve, cpu_clock, cpu_lfu.
            trace = extract_trace(run_dir)
            for pol in ("cpu_lru2", "cpu_sieve", "cpu_clock", "cpu_lfu"):
                direct = simulate_cpu_policy(trace["blocks"], 4, pol, seed=42)
                matched = next(r for r in report["cpu_results"] if r["policy"] == pol)
                self.assertEqual(direct["hits"], matched["hits"])
                self.assertEqual(direct["misses"], matched["misses"])
                self.assertEqual(direct["evictions"], matched["evictions"])

    def test_gpu_block_events_source_priority_and_request_prefix_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            # Fallback 3: requests.jsonl only
            reqs = [
                {"request_id": 0, "case_id": "t0", "input_prefix_sha256": "pfx_hot", "prompt_tokens": 64},
                {"request_id": 1, "case_id": "t1", "input_prefix_sha256": "pfx_cold", "prompt_tokens": 64},
                {"request_id": 2, "case_id": "t2", "input_prefix_sha256": "pfx_hot", "prompt_tokens": 64},
            ]
            (run_dir / "requests.jsonl").write_text(
                "\n".join(json.dumps(r) for r in reqs) + "\n",
                encoding="utf-8",
            )
            trace = extract_trace(run_dir, block_size=16)
            self.assertEqual(trace["status"], "ok")
            self.assertEqual(trace["trace_source"], "request_prefix_trace")
            self.assertEqual(trace["total_accesses"], 12)
            # pfx_hot requests share 3 prefix blocks, distinct tails -> hits == 3 when capacity fits both prefixes
            res = replay_candidates(run_dir, gpu_policies=("gpu_lru", "gpu_lfu"), gpu_capacity=8)
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["trace_source"], "request_prefix_trace")
            self.assertTrue(any(r["hits"] == 3 for r in res["gpu_results"]))

            # Priority 2: adding gpu_block_events.jsonl overrides requests.jsonl
            gpu_events = [
                {"monotonic_ns": 1, "operation": "access", "keys": ["g1", "g2"]},
                {"monotonic_ns": 2, "operation": "access", "keys": ["g1", "g3"]},
            ]
            (run_dir / "gpu_block_events.jsonl").write_text(
                "\n".join(json.dumps(e) for e in gpu_events) + "\n",
                encoding="utf-8",
            )
            trace_gpu = extract_trace(run_dir)
            self.assertEqual(trace_gpu["trace_source"], "gpu_block_events")
            self.assertEqual(trace_gpu["total_accesses"], 4)

    def test_wp1_gpu_block_events_schema_avoids_allocate_and_double_hit(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            # Matches WP-1 GPUFreeQueue schema: allocate(null hash), release(cold), hit+release(warm), evict
            wp1_events = [
                {"monotonic_ns": 1, "operation": "allocate", "block_hash": None, "block_id": 1},
                {"monotonic_ns": 2, "operation": "release", "block_hash": "hash_a", "block_id": 1},
                {"monotonic_ns": 3, "operation": "hit", "block_hash": "hash_a", "block_id": 1},
                {"monotonic_ns": 4, "operation": "release", "block_hash": "hash_a", "block_id": 1},
                {"monotonic_ns": 5, "operation": "evict", "block_hash": "hash_a", "block_id": 1},
                {"monotonic_ns": 6, "operation": "allocate", "block_hash": None, "block_id": 1},
                {"monotonic_ns": 7, "operation": "release", "block_hash": "hash_b", "block_id": 1},
            ]
            (run_dir / "gpu_block_events.jsonl").write_text(
                "\n".join(json.dumps(e) for e in wp1_events) + "\n",
                encoding="utf-8",
            )
            trace = extract_trace(run_dir)
            self.assertEqual(trace["status"], "ok")
            self.assertEqual(trace["trace_source"], "gpu_block_events")
            # Must contain only ["hash_a", "hash_a", "hash_b"] — no physical block_id "1" and no double-counted hit!
            self.assertEqual(trace["blocks"], ["hash_a", "hash_a", "hash_b"])

    def test_insufficient_trace_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_dir = Path(tmp) / "empty"
            empty_dir.mkdir()
            report = replay_candidates(empty_dir)
            self.assertEqual(report["status"], "insufficient_trace")
            self.assertEqual(report["trace_source"], "none")
            self.assertEqual(report["gpu_results"], [])
            self.assertEqual(report["cpu_results"], [])
            self.assertEqual(report["recommended_gpu"], [])
            self.assertEqual(report["recommended_cpu"], [])

            tiny_dir = Path(tmp) / "tiny"
            tiny_dir.mkdir()
            (tiny_dir / "kv_block_events.jsonl").write_text(
                '{"monotonic_ns": 1, "operation": "store", "keys": ["only_one"]}\nnot-json\n',
                encoding="utf-8",
            )
            tiny_trace = extract_trace(tiny_dir)
            self.assertEqual(tiny_trace["status"], "insufficient_trace")
            self.assertEqual(tiny_trace["trace_source"], "none")

    def test_performance_5000_accesses_under_500ms(self):
        trace = [f"hot_{i % 16}" if i % 4 else f"cold_{i}" for i in range(5000)]

        t0 = time.perf_counter()
        for pol in GPU_POLICIES:
            res = simulate_gpu_policy(trace, 32, pol)
            self.assertEqual(res["total_accesses"], 5000)
        gpu_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(gpu_ms, 500.0, f"GPU replay of 5000 accesses took {gpu_ms:.1f}ms")

        t1 = time.perf_counter()
        for pol in CPU_POLICIES:
            res = simulate_cpu_policy(trace, 32, pol, seed=0)
            self.assertEqual(res["total_accesses"], 5000)
        cpu_ms = (time.perf_counter() - t1) * 1000.0
        self.assertLess(cpu_ms, 500.0, f"CPU replay of 5000 accesses took {cpu_ms:.1f}ms")


if __name__ == "__main__":
    unittest.main()
