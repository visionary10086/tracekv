import json
from pathlib import Path
import tempfile
import unittest
from evidence_fixtures import repeated_waits

from policy.block_reuse import summarize
from policy.optimization import propose_multi


class BlockReuseTests(unittest.TestCase):
    def profile(self, rows):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            events = [dict(operation=op, monotonic_ns=t, keys=keys, **(fields[0] if fields else {}))
                      for t, op, keys, *fields in rows]
            path.write_text("\n".join(map(json.dumps, events)))
            return summarize(path, 10, 110, 16)

    def test_hot_set_and_evicted_key_return_are_measured_separately(self):
        keys = list("abcdefghij")
        rows = [(10, "store", keys), (19, "load", keys)]
        rows += [(t, "load", ["a"]) for t in (20, 21, 22, 62, 63, 64, 65, 66, 67)]
        rows += [(70, "reserve", ["a"]), (71, "miss", ["a"]), (72, "miss", ["a"])]
        evidence = self.profile(rows)
        self.assertEqual(evidence["repeatedly_loaded_then_missed"], 1)
        self.assertIn("cpu_lru2", evidence["preferred"])
        self.assertNotIn("cpu_lfu", evidence["preferred"])  # First half is mostly one-time loads.
        rows[2:2] = [(19, "load", ["a"]) for _ in range(12)]
        self.assertEqual(next(iter(self.profile(rows)["preferred"])), "cpu_lfu")

    def test_only_complete_measured_lifetimes_count(self):
        keys = list("abcdefgh")
        evidence = self.profile([(1, "store", ["old"]), (12, "store", keys),
                                 (18, "reserve", keys + ["old"]), (120, "miss", keys)])
        self.assertEqual(evidence["completed_residencies"], 8)
        self.assertEqual(evidence["post_eviction_misses"], 0)
        self.assertEqual(evidence["preferred"], {"cpu_sieve": "evicted_without_load"})
        self.assertEqual(self.profile([])["status"], "insufficient_data")

    def test_recent_reloads_and_manager_cost(self):
        keys = list("abcdefgh")
        rows = [(10, "store", keys), (12, "load", keys), (14, "load", keys)]
        cheap = self.profile(rows + [(30, "reserve", keys)])
        self.assertEqual(list(cheap["preferred"]), ["cpu_lru"])
        costly = self.profile(rows + [(30, "reserve", keys, {"manager_cpu_ns": 3})])
        self.assertEqual(list(costly["preferred"]), ["cpu_clock", "cpu_lru"])

    def test_fifo_for_new_blocks_and_random_as_control(self):
        keys = list("abcdefgh")
        rows = []
        for t, key in enumerate(keys, 11):
            rows.extend([(t, "store", [key]), (t, "load", [key])])
        for t, key in enumerate(keys, 71):
            rows.extend([(t, "reserve", [key]), (t, "store", [key]), (t, "load", [key])])
        self.assertEqual(list(self.profile(rows)["preferred"]), ["cpu_fifo"])
        rows = [(10, "store", keys), (19, "load", keys), (75, "load", keys),
                (80, "reserve", keys)]
        self.assertEqual(list(self.profile(rows)["preferred"]), ["cpu_random"])

    def test_preference_obeys_guards_and_search_space(self):
        config = {"policy": "cpu_lru", "cpu_kv_blocks": 16}
        search = {"policies": ["cpu_fifo", "cpu_lfu"], "tested": set(), "mismatched": set()}
        analysis = {"search": search, "diagnosis": {}, "block_reuse": {"status": "ranked",
                    "preferred": {"cpu_clock": "recent", "cpu_lfu": "stable_frequent_blocks"}},
                    "kv_monitoring": {"next_detection": {"cache_config_patch": {}},
                    "metrics": {"host_available_mb_min": {"value": 5000}},
                    "profile": {"thresholds": {"host_available_mb_for_offload": 4096}}}}
        def choice():
            return propose_multi(config, analysis, [16])
        self.assertEqual(choice()[0]["policy"], "cpu_lfu")
        search["mismatched"].add("cpu_lfu")
        self.assertEqual(choice()[0]["policy"], "cpu_fifo")
        search["tested"].add(("cpu_fifo", 16))
        self.assertEqual(choice(), (None, "candidates_exhausted"))
        analysis["kv_monitoring"]["next_detection"]["cache_config_patch"] = {"policy": "gpu_only"}
        analysis["kv_monitoring"]["metrics"]["host_available_mb_min"]["value"] = None
        self.assertEqual(choice()[0], {"policy": "gpu_only", "cpu_kv_blocks": 0})
        search["live"] = True
        self.assertEqual(choice(), (None, "gpu_only_comparison_requires_restart"))
        analysis["diagnosis"] = repeated_waits()
        self.assertEqual(choice(), (None, "repeat_with_host_contention_controlled"))

    def test_summarize_skips_truncated_lines_and_accepts_zero_start(self):
        keys = list("abcdefgh")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "kv_block_events.jsonl"
            valid_events = [
                {"operation": "store", "monotonic_ns": 0, "keys": keys},
                {"operation": "reserve", "monotonic_ns": 20, "keys": keys},
            ]
            lines = [
                *(json.dumps(ev) for ev in valid_events),
                '{"operation": "load", "monotonic_ns": 30',
                json.dumps({"operation": "load", "monotonic_ns": 40}),
            ]
            path.write_text("\n".join(lines), encoding="utf-8")
            evidence = summarize(path, 0, 100, 16)
        self.assertEqual(evidence["status"], "ranked")
        self.assertEqual(evidence["completed_residencies"], 8)
        self.assertEqual(evidence["preferred"], {"cpu_sieve": "evicted_without_load"})
        self.assertEqual(evidence["corrupt_lines"], 2)
