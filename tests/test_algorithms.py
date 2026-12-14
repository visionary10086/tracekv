"""Known sequences, protected native blocks, and causal detector regression cases."""
import importlib.util
import json
from pathlib import Path
import unittest
import tempfile
from unittest.mock import Mock, call, patch

from pydantic import ValidationError
from contracts.monitoring import DetectorRule, MonitoringProfile
from contracts.platform import StrategyConfig
from contracts.cache import CPU_POLICIES
from policy.replacement import ALGORITHMS, ReplacementPolicy
from policy.detectors import Detector, evaluate_series
from policy.monitoring import evaluate


class ReplacementTests(unittest.TestCase):
    def test_switch_preserves_frequency_and_insertion_order(self):
        p = ReplacementPolicy("lru")
        for key in "ABC":
            p.insert(key)
        p.access(["A"])
        p.access(["A"])
        p.access(["B"])
        self.assertEqual(p.switched("fifo").victims(set("ABC"), 1), ["A"])
        self.assertEqual(p.switched("lru2").victims(set("ABC"), 2), ["C", "B"])
        self.assertEqual(p.switched("lfu").entries["A"].frequency, 2)

    def test_fifo_keeps_insertion_order_and_lru_tracks_hits(self):
        for algorithm, expected in (("fifo", "A"), ("lru", "B"), ("lfu", "B")):
            with self.subTest(algorithm=algorithm):
                policy = ReplacementPolicy(algorithm)
                policy.insert("A")
                policy.insert("B")
                policy.access(["A", "A"])
                self.assertEqual(policy.victims({"A", "B"}, 1), [expected])

    def test_clock_and_sieve_have_distinct_admission_bits(self):
        clock, sieve = ReplacementPolicy("clock"), ReplacementPolicy("sieve")
        for policy in (clock, sieve):
            for key in "ABC":
                policy.insert(key)
            policy.access(["A"])
        self.assertEqual(clock.victims(set("ABC"), 1), ["A"])
        self.assertEqual(sieve.victims(set("ABC"), 1), ["B"])
        for policy in (clock, sieve):
            policy.remove("A")
            policy.insert("D")
            self.assertEqual(set(policy.entries), set("BCD"))

    def test_protected_blocks_and_failed_selection_leave_metadata_intact(self):
        for algorithm in ALGORITHMS:
            with self.subTest(algorithm=algorithm):
                policy = ReplacementPolicy(algorithm)
                for key in "ABC":
                    policy.insert(key)
                before = (policy.hand, [entry.visited for entry in policy.entries.values()])
                self.assertIsNone(policy.victims({"C"}, 2))
                self.assertEqual(before, (policy.hand, [entry.visited for entry in policy.entries.values()]))
                self.assertEqual(policy.victims({"C"}, 1), ["C"])
                self.assertEqual(policy.victims(set(), 0), [])

    def test_clock_batch_slots_and_sieve_hand_survive_removals(self):
        for algorithm in ("clock", "sieve"):
            policy = ReplacementPolicy(algorithm)
            for key in range(4):
                policy.insert(key)
            victims = policy.victims(set(range(4)), 3)
            for key in victims:
                policy.remove(key)
            for key in range(4, 7):
                policy.insert(key)
            selected = policy.victims(set(policy.entries), 4)
            self.assertEqual(len(set(selected)), 4)
            for key in selected:
                policy.remove(key)
            policy.insert(8)
            self.assertEqual(policy.victims({8}, 1), [8])

    def test_all_cache_ids_preserve_budget_validation(self):
        for algorithm in ALGORITHMS:
            policy = "cpu_" + algorithm
            self.assertEqual(StrategyConfig(policy=policy, cpu_kv_blocks=72).policy, policy)
            with self.assertRaises(ValidationError):
                StrategyConfig(policy=policy, cpu_kv_blocks=0)

    def test_random_is_seeded_and_only_selects_eligible_blocks(self):
        policies = [ReplacementPolicy("random", seed=42) for _ in range(2)]
        for policy in policies:
            for key in range(20):
                policy.insert(key)
        self.assertEqual(policies[0].victims(set(range(20)), 5), policies[1].victims(set(range(20)), 5))
        self.assertEqual(policies[0].victims({17}, 1), [17])

    def test_lfu_batch_access_preserves_explicit_order_for_prefix_protection(self):
        results = []
        for keys in (["A", "B"], ["B", "A"]):
            policy = ReplacementPolicy("lfu")
            policy.insert("A")
            policy.insert("B")
            policy.access(keys)
            results.append(policy.victims({"A", "B"}, 1))
        # Later keys in access(keys) receive newer sequence numbers, so reversed(prefix) protects prefix roots.
        self.assertEqual(results, [["A"], ["B"]])

    def test_batch_access_protects_prefix_order_across_switched_lru_and_lru2(self):
        prefix = ["k0", "k1", "k2"]
        for algorithm in ("lru", "lfu"):
            with self.subTest(algorithm=algorithm):
                policy = ReplacementPolicy(algorithm)
                for key in prefix:
                    policy.insert(key)
                policy.access(reversed(prefix))
                self.assertLess(policy.entries["k2"].last_access, policy.entries["k1"].last_access)
                self.assertLess(policy.entries["k1"].last_access, policy.entries["k0"].last_access)
                self.assertEqual(policy.victims(set(prefix), 1), ["k2"])
                self.assertEqual(policy.switched("lru").victims(set(prefix), 1), ["k2"])

        lru2 = ReplacementPolicy("lru2")
        for key in prefix:
            lru2.insert(key)
        lru2.access(reversed(prefix))
        lru2.access(reversed(prefix))
        self.assertLess(lru2.entries["k2"].previous_access, lru2.entries["k1"].previous_access)
        self.assertLess(lru2.entries["k1"].previous_access, lru2.entries["k0"].previous_access)
        self.assertEqual(lru2.victims(set(prefix), 1), ["k2"])

class DetectorTests(unittest.TestCase):
    def rule(self, algorithm, **kwargs):
        config = dict(id="test", name="检测", algorithm=algorithm, series="kv_usage",
                      threshold=.5, window=4, warmup=3, breaches=2)
        config.update(kwargs)
        return DetectorRule(**config)

    def test_sma_and_ewma_values_and_warmup(self):
        sma = Detector(self.rule("sma", window=3, warmup=3))
        self.assertEqual(sma.update(0)["status"], "insufficient_data")
        sma.update(0)
        self.assertAlmostEqual(sma.update(1)["score"], 1 / 3)
        self.assertAlmostEqual(sma.update(1)["score"], 2 / 3)
        ewma = Detector(self.rule("ewma", alpha=.5, warmup=2))
        ewma.update(0)
        self.assertEqual(ewma.update(1)["score"], .5)
        self.assertEqual(ewma.update(1)["score"], .75)

    def test_mad_uses_previous_baseline_and_handles_constant_values(self):
        detector = Detector(self.rule("mad", threshold=3.5))
        for value in (1, 1, 1):
            self.assertEqual(detector.update(value)["status"], "insufficient_data")
        self.assertEqual(detector.update(1)["status"], "clear")
        result = detector.update(10)
        self.assertEqual(result["baseline"], 1)
        self.assertEqual(result["status"], "triggered")
        low = Detector(self.rule("mad", threshold=3.5, direction="low"))
        for value in (10, 10, 10):
            low.update(value)
        self.assertEqual(low.update(1)["status"], "triggered")

    def test_cusum_detects_accumulated_shift_and_resets_after_missing(self):
        detector = Detector(self.rule("cusum", threshold=.5, drift=.1))
        for value in (1, 1, 1):
            detector.update(value)
        self.assertEqual(detector.update(1.3)["status"], "clear")
        self.assertEqual(detector.update(1.3)["status"], "clear")
        self.assertEqual(detector.update(1.3)["status"], "triggered")
        self.assertEqual(detector.update(None)["status"], "insufficient_data")
        self.assertEqual(detector.update(1)["status"], "insufficient_data")

    def test_m_of_n_requires_complete_window_and_counts_recent_breaches(self):
        detector = Detector(self.rule("m_of_n", threshold=.8, window=3, warmup=2, breaches=2))
        self.assertEqual(detector.update(.9)["status"], "insufficient_data")
        self.assertEqual(detector.update(.1)["status"], "insufficient_data")
        self.assertEqual(detector.update(.9)["status"], "triggered")
        self.assertEqual(detector.update(.1)["status"], "clear")
        detector.update(float("nan"))
        self.assertEqual(detector.update(.9)["status"], "insufficient_data")

    def test_sampling_gaps_and_label_changes_restart_warmup(self):
        rule = self.rule("ewma")
        points = [{"timestamp": index, "value": .9, "scope": "a"} for index in range(3)]
        points += [{"timestamp": 20, "value": .9, "scope": "a"},
                   {"timestamp": 21, "value": .9, "scope": "b"}]
        result = evaluate_series(rule, points, 3)
        self.assertEqual(result["status"], "triggered")
        self.assertEqual(result["final_status"], "insufficient_data")
        self.assertEqual(result["state_resets"], 2)

    def test_invalid_detector_profiles_and_reference_validation(self):
        for changes in ({"alpha": 0}, {"warmup": 9}, {"threshold": float("inf")},
                        {"algorithm": "m_of_n", "breaches": 5}, {"series": "arbitrary"}):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                self.rule("sma", **changes) if "algorithm" not in changes else self.rule(**changes)
        profile = MonitoringProfile.model_validate({
            "enabled": ["capacity_pressure"],
            "detectors": [self.rule("ewma").model_dump()],
            "combinations": [{"id": "both", "name": "联合", "rules": ["capacity_pressure", "test"]}],
        })
        self.assertEqual(profile.model_dump()["detectors"][0]["algorithm"], "ewma")
        self.assertNotIn("detectors", MonitoringProfile().model_dump())

    def test_real_evidence_supports_five_detectors_and_combination(self):
        root = Path(__file__).resolve().parents[1]
        saved = json.loads((root / "evidence/20261204-kv-monitoring.json").read_text())
        rules = [self.rule(algorithm, id=algorithm).model_dump() for algorithm in ("sma", "ewma", "mad", "cusum", "m_of_n")]
        profile = {"enabled": [], "detectors": rules,
                   "combinations": [{"id": "smooth", "name": "平滑", "mode": "any", "rules": ["sma", "ewma"]}]}
        inputs = saved["replay_inputs"]
        result = evaluate(saved["manifest"], inputs["snapshots"], inputs["transfers"], inputs["occupancy"], inputs["requests"], profile)
        self.assertEqual(len(result["findings"]), 6)
        for finding in result["findings"][:5]:
            self.assertGreater(finding["evaluated_points"], 0)
            self.assertIn(finding["status"], ("clear", "triggered"))


class AlgorithmEntryPointTests(unittest.TestCase):
    def test_recorded_comparison_replays_detectors_and_preserves_native_lru_mismatch(self):
        root = Path(__file__).resolve().parents[1]
        saved = json.loads((root / "evidence/20261206-algorithms.json").read_text())
        arms = {arm["policy"]: arm for arm in saved["arms"]}
        self.assertEqual(set(arms), {"gpu_only", "cpu_lru", "cpu_fifo", "cpu_lfu", "cpu_clock", "cpu_sieve", "cpu_random"})
        self.assertEqual(saved["verification"]["successful_requests"], 70)
        baseline = {(row["request_id"], row["case_id"]): row["output_sha256"] for row in arms["gpu_only"]["requests"]}
        for arm in arms.values():
            with self.subTest(policy=arm["policy"]):
                self.assertFalse(arm["git_worktree_dirty"])
                self.assertEqual(arm["request_summary"]["successful_requests"], 10)
                self.assertLessEqual(arm["peak_cpu_occupied_blocks"], 72)
                actual = {(row["request_id"], row["case_id"]): row["output_sha256"] for row in arm["requests"]}
                self.assertEqual(actual == baseline, arm["outputs_match_gpu_only"])
                for replay in arm["detector_replays"]:
                    result = evaluate_series(DetectorRule.model_validate(replay["config"]), replay["points"], replay["max_gap_seconds"])
                    result.pop("recent_points")
                    self.assertEqual(result, replay["result"])
        self.assertEqual(arms["cpu_lru"]["comparison_result"], "output_mismatch")
        self.assertEqual(len(arms["cpu_lru"]["output_mismatches"]), 1)
        self.assertEqual(saved["comparison_decision"]["next_action"], "inspect_mismatch")
        self.assertFalse(saved["lru_follow_up"]["output_consistency"])
        follow_up = {arm["policy"]: {(row["request_id"], row["case_id"]): row["output_sha256"] for row in arm["requests"]} for arm in saved["lru_follow_up"]["arms"]}
        self.assertNotEqual(follow_up["cpu_lru"], follow_up["gpu_only"])
        customized = saved["customization_check"]
        original = next(replay for replay in arms[customized["source_policy"]]["detector_replays"] if replay["config"]["id"] == customized["source_detector_id"])
        result = evaluate_series(DetectorRule.model_validate(customized["config"]), original["points"], original["max_gap_seconds"])
        result.pop("recent_points")
        self.assertEqual(result, customized["result"])
        self.assertEqual((original["result"]["status"], result["status"]), ("clear", "triggered"))

    def test_inference_endpoint_only_accepts_ipv4_loopback_addresses(self):
        from tools.launch_vllm import loopback_host
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(loopback_host(), "127.0.0.1")
        for value, valid in (("127.0.0.2", True), ("0.0.0.0", False), ("192.168.1.1", False), ("localhost", False), ("::1", False)):
            with self.subTest(value=value), patch.dict("os.environ", {"TRACEKV_LOOPBACK_HOST": value}):
                if valid:
                    self.assertEqual(loopback_host(), value)
                else:
                    with self.assertRaises(ValueError):
                        loopback_host()

    def test_catalog_schema_and_memory_guard_cover_every_cpu_policy(self):
        from fastapi.testclient import TestClient
        from app.main import app
        from contracts.platform import StrategyRequest
        from policy.interface import evaluate as recommend
        root = Path(__file__).resolve().parents[1]
        snapshot = json.loads((root / "contracts/sample_snapshot.json").read_text())
        snapshot["system"]["mem_available_mb"] = 500
        catalog = TestClient(app).get("/api/v1/strategies").json()
        self.assertTrue(set(CPU_POLICIES).issubset({row["id"] for row in catalog["strategies"]}))
        for policy in CPU_POLICIES:
            advice = recommend(StrategyRequest(snapshot=snapshot, current_config={"policy": policy, "cpu_kv_blocks": 72}))
            self.assertEqual(advice["config_patch"]["policy"], "gpu_only")

    def test_comparison_entry_preserves_all_selected_algorithms(self):
        from app.comparisons import validate_request, schedule
        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / "configs/algorithm-comparison.json").read_text())
        with tempfile.TemporaryDirectory() as model:
            config["base_config"]["model_path"] = model
            validated = validate_request(config)
        self.assertEqual({row["policy"] for row in schedule(validated)}, {"gpu_only", *CPU_POLICIES})
        self.assertEqual(len(validated["base_config"]["monitoring_profile"]["detectors"]), 5)


@unittest.skipUnless(importlib.util.find_spec("vllm"), "Native manager tests require the pinned vLLM environment")
class NativeReplacementTests(unittest.TestCase):
    def test_store_waits_for_current_kv_writer_before_each_copy(self):
        from tools.tracekv_offload import TracedTransfer
        from vllm.v1.kv_offload.mediums import CPULoadStoreSpec, GPULoadStoreSpec

        handler = Mock()
        handler.transfer_async.return_value = True
        writers = [object(), object()]
        gpu, cpu = GPULoadStoreSpec([5, 2]), CPULoadStoreSpec([0, 1])
        with tempfile.TemporaryDirectory() as folder, patch(
            "tools.tracekv_offload.torch.cuda.current_stream", side_effect=writers
        ):
            transfer = TracedTransfer(handler, Path(folder) / "transfers.jsonl")
            self.assertTrue(transfer.transfer_async(0, (gpu, cpu)))
            self.assertTrue(transfer.transfer_async(1, (cpu, gpu)))
            self.assertTrue(transfer.transfer_async(2, (gpu, cpu)))
        self.assertEqual(handler.mock_calls, [
            call.d2h_stream.wait_stream(writers[0]),
            call.transfer_async(0, (gpu, cpu)),
            call.transfer_async(1, (cpu, gpu)),
            call.d2h_stream.wait_stream(writers[1]),
            call.transfer_async(2, (gpu, cpu)),
        ])

    def test_duplicate_and_failed_reservations_preserve_cpu_pool(self):
        from tools.tracekv_offload import PolicyOffloadingManager
        from vllm.v1.kv_offload.backends.cpu import CPUBackend
        backend = CPUBackend(block_size=16, num_blocks=2)
        manager = PolicyOffloadingManager(backend, "clock", enable_events=True)
        result = manager.prepare_store([b"A", b"A", b"B"])
        self.assertEqual(result.block_hashes_to_store, [b"A", b"B"])
        manager.complete_store([b"A", b"B"])
        events = list(manager.events)
        before = manager.blocks.copy()
        with patch.object(backend, "get_load_store_spec", side_effect=ValueError("failed")):
            with self.assertRaises(ValueError):
                manager.prepare_store([b"C"])
        self.assertEqual(manager.blocks, before)
        self.assertEqual(list(manager.replacement.entries), list(before))
        self.assertEqual(list(manager.events), events)
        self.assertEqual(backend.get_num_free_blocks(), 0)
        self.assertEqual(manager.prepare_store([b"C"]).block_hashes_evicted, [b"A"])
        manager.complete_store([b"C", b"C"], success=False)
        self.assertEqual(backend.get_num_free_blocks(), 1)

    def test_live_switch_preserves_blocks_and_rejects_busy_manager(self):
        from tools.tracekv_offload import PolicyOffloadingManager
        from vllm.v1.kv_offload.backends.cpu import CPUBackend
        from tools.live_cache import serve_policy, switch
        manager = PolicyOffloadingManager(CPUBackend(block_size=16, num_blocks=2), "lru")
        keys = [b"A", b"B"]
        manager.prepare_store(keys)
        with self.assertRaises(BlockingIOError):
            manager.switch_policy("fifo")
        manager.complete_store(keys)
        original = dict(manager.blocks)
        manager.prepare_load(keys)
        with self.assertRaises(BlockingIOError):
            manager.switch_policy("clock")
        manager.complete_load(keys)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "policy.sock")
            serve_policy(path, manager)
            for policy, algorithm in CPU_POLICIES.items():
                self.assertEqual(switch(path, policy)["algorithm"], algorithm)
                self.assertTrue(all(manager.blocks[k] is original[k] for k in keys))
            ack = switch(path, "cpu_lru")
            self.assertEqual(ack, switch(path, "cpu_lru") | {"previous": ack["previous"]})
        manager.touch([b"A"])
        self.assertEqual(manager.prepare_store([b"C"]).block_hashes_evicted, [b"B"])

    def test_pending_and_loading_blocks_are_protected_and_failed_store_rolls_back(self):
        from tools.tracekv_offload import PolicyOffloadingManager
        from vllm.v1.kv_offload.backends.cpu import CPUBackend
        for algorithm in ("fifo", "lfu", "clock", "sieve", "random"):
            with self.subTest(algorithm=algorithm):
                manager = PolicyOffloadingManager(CPUBackend(block_size=16, num_blocks=2), algorithm)
                manager.prepare_store([b"A", b"B"])
                self.assertIsNone(manager.prepare_store([b"C"]))
                manager.complete_store([b"A", b"B"])
                manager.prepare_load([b"A"])
                result = manager.prepare_store([b"C"])
                self.assertEqual(result.block_hashes_evicted, [b"B"])
                manager.complete_store([b"C"], success=False)
                self.assertEqual(set(manager.blocks), {b"A"})
                self.assertEqual(set(manager.replacement.entries), {b"A"})
                manager.complete_load([b"A"])
                self.assertEqual(manager.replacement.entries[b"A"].frequency, 1)


if __name__ == "__main__":
    unittest.main()
