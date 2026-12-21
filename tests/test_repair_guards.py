"""Regression cases for the December review. Synthetic evidence is not a benchmark."""
from copy import deepcopy
import json
import mmap
from pathlib import Path
import tempfile
import unittest

from app.cross_layer import correlate
from app.provenance import output_stats
from app.timeline import stamp
from engine.histograms import summarize_samples
from policy.gpu import PEAK, read_peak, record_active_peak, reset_peak
from policy.optimization import diagnostic_action, evaluate_pairs
from policy.window_advice import request_reuse
from tools.run_experiment import append_json
from tools.benchmark import load_cases, prompt_groups
from tools.validation_workloads import generate


def pairs():
    base = dict(config=dict(policy="gpu_only", requests=100, concurrency=2),
                identities=dict(git_worktree_dirty=False, git_commit="test"),
                output_count=100, output_digest="identical",
                output_completeness=dict(total=100, successful=100, all_complete=True),
                request_summary=dict(successful_requests=100, failed_requests=0,
                                     client_ttft_ms_p95=100, client_e2e_ms_p95=200,
                                     successful_output_tokens_per_second=100,
                                     successful_requests_per_second=10, slo=dict(configured=False)))
    candidate = deepcopy(base)
    candidate["request_summary"]["client_ttft_ms_p95"] = 80
    candidate["config"].update(policy="cpu_lru", cpu_kv_blocks=72)
    candidate.update(host_available_mb_min=8000, host_memory_floor_mb=1024)
    return [deepcopy(dict(baseline=base, candidate=candidate)) for _ in range(3)]


class GuardTests(unittest.TestCase):
    def test_balanced_throughput_counted_once_and_slo_stays_binding(self):
        trials = pairs()
        for p in trials:
            p["candidate"]["request_summary"].update(client_ttft_ms_p95=102,
                successful_requests_per_second=12, successful_output_tokens_per_second=120)
        self.assertEqual(evaluate_pairs(trials, 5, balanced=True)[0], "accept")
        self.assertEqual(evaluate_pairs(trials, 6, balanced=True)[0], "rollback")
        trials[0]["baseline"]["request_summary"]["slo"] = dict(configured=True)
        self.assertEqual(evaluate_pairs(trials, 5, balanced=True)[1], "candidate_failed_slo")

    def test_balanced_requires_most_scores_positive(self):
        trials = pairs()
        trials.extend(deepcopy(trials[:2]))
        for p in trials[:2]:
            p["candidate"]["request_summary"]["client_ttft_ms_p95"] = 110
        self.assertEqual(evaluate_pairs(trials, 5, balanced=True)[1], "composite_unstable")
        trials[0]["candidate"]["request_summary"].pop("client_e2e_ms_p95")
        self.assertEqual(evaluate_pairs(trials, 5, balanced=True)[1], "performance_evidence_missing")

    def test_group_latency_uses_per_request_tail(self):
        grouped = prompt_groups([dict(prompt_tokens=164, ttft_ms=10, e2e_ms=100),
                                 dict(prompt_tokens=164, ttft_ms=50, e2e_ms=60),
                                 dict(prompt_tokens=806, ttft_ms=400, e2e_ms=410)])
        self.assertEqual(grouped["129–512"]["after_first_ms_p95"], 86)
        self.assertEqual(grouped[">512"]["ttft_ms_sum"], 400)

    def test_control_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            generate(folder)
            generate(folder)
            for mode, count in (("distinct", 100), ("hot", 22), ("shift", 24), ("decode", 4)):
                cases = load_cases(folder / f"verify-{mode}.jsonl")
                self.assertEqual(len(cases), 100)
                self.assertEqual(len({c["messages"][0]["content"][:128] for c in cases}), count)
                for case in cases:
                    self.assertEqual(len(case["expected_output"].split(",")), 80 if mode == "decode" else 1)

    def test_identical_truncated_or_incorrect_text_blocks_formal_acceptance(self):
        for row, code in [
            ({"finish_reason": "length"}, "output_incomplete_or_truncated"),
            ({"finish_reason": None}, "output_incomplete_or_truncated"),
            ({"output_text": " "}, "output_incomplete_or_truncated"),
            ({"expected_match": False}, "incorrect_output"),
        ]:
            trials = pairs()
            records = [dict(success=True, output_text="OK", finish_reason="stop") for _ in range(100)]
            records[-1].update(row)
            for run in trials[-1].values():
                run["output_completeness"] = output_stats(records)
            self.assertEqual(evaluate_pairs(trials, 5)[:2], ("inconclusive", code))

    def test_one_regression_is_not_hidden_by_other_pairs(self):
        for field, value, reason in [
            ("client_e2e_ms_p95", 400, "e2e_regression"),
            ("successful_output_tokens_per_second", 50, "token_throughput_regression"),
            ("successful_requests_per_second", 5, "request_throughput_regression"),
            ("successful_requests_per_second", None, "performance_evidence_missing"),
        ]:
            trials = pairs()
            trials[-1]["candidate"]["request_summary"][field] = value
            self.assertEqual(evaluate_pairs(trials, 5)[1], reason)
        trials = pairs()
        trials[-1]["candidate"]["request_summary"].update(client_e2e_ms_p95=210,
                                                          successful_output_tokens_per_second=95)
        self.assertEqual(evaluate_pairs(trials, 5)[0], "accept")
        trials[0]["candidate"]["config"]["concurrency"] = 1
        self.assertEqual(evaluate_pairs(trials, 5)[1], "load_change_diagnostic_only")

    def test_arbitrary_case_ids_cannot_change_reuse(self):
        rows = [dict(success=True, case_id=str(i % 80), started_at_utc=stamp(1000+i),
                     input_prefix_sha256="shared" if i%8 == 0 else str(i%80)) for i in range(100)]
        expected = request_reuse(rows, 1000, 1100)
        self.assertGreater(expected["repeats"], 20)
        for i, row in enumerate(rows):
            row["case_id"] = str(i)
        self.assertEqual(request_reuse(rows, 1000, 1100), expected)
        for row in rows:
            row.pop("input_prefix_sha256")
            row["case_id"] = "duplicate"
        self.assertEqual(request_reuse(rows, 1000, 1100)["repeats"], 0)

    def test_coarse_histogram_cannot_invent_a_285ms_delay(self):
        delta = dict(count=30, sum=.001551, buckets={"0.3": 30, "+Inf": 30})
        row = dict(name="request_queue_time_seconds", labels={}, delta=delta)
        result = summarize_samples([dict(kv=dict(stage_histograms=[row]))])[0]
        self.assertIsNone(result["p95_estimate_ms"])
        self.assertEqual(result["p95_lower_bound_ms"], 0)
        self.assertAlmostEqual(result["p95_upper_bound_ms"], .7755)

    def test_peak_survives_a_short_spike_and_resets_between_live_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (root / "gpu_peak.bin").open("w+b") as file:
                file.truncate(PEAK.size)
                with mmap.mmap(file.fileno(), PEAK.size) as buf:
                    for free in (53, 13, 53):
                        record_active_peak(buf, 64, free)
                    self.assertEqual(read_peak(root), 51)
                    reset_peak(root)
                    record_active_peak(buf, 64, 53)
                    self.assertEqual(read_peak(root), 11)

    def test_shared_time_bucket_is_not_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            manifest = dict(measurement_started_at_utc=stamp(1), measurement_finished_at_utc=stamp(4),
                            config=dict(sample_interval_ms=1000))
            monitor = dict(profile=dict(thresholds=dict(gpu_pressure_ratio=.9)))
            (out / "sched_summary.json").write_text(json.dumps(dict(start_wall_ns=0, start_monotonic_ns=0)))
            requests, snapshots = [], []
            for i in (1, 2):
                requests.append(dict(request_id=i, success=True, started_at_utc=stamp(i+.1),
                                     ttft_ms=100, finished_at_utc=stamp(i+.6)))
                snapshots.append(dict(timestamp=stamp(i+.15), sources=dict(kv="vllm"), kv=dict(usage_ratio=.9)))
                append_json(out / "sched_events.jsonl", dict(metric="blocked", tid=1, value=40_000_000,
                            timestamp_ns=i*10**9+400_000_000, is_target=True))
            def check():
                return correlate(out, manifest, monitor, requests=requests, samples=snapshots)
            result = check()
            self.assertEqual(result["aligned_windows"], 0)
            cfg = dict(concurrency=2, policy="gpu_only")
            self.assertIsNone(diagnostic_action(cfg, dict(diagnosis=dict(cross_layer=result)))[0])
            for i in (1, 2):
                append_json(out / "sched_events.jsonl", dict(metric="blocked", tid=1, value=40_000_000,
                            timestamp_ns=i*10**9+150_000_000, is_target=True))
            result = check()
            self.assertEqual(result["aligned_windows"], 2)
            for finding in result["findings"]:
                events = finding["evidence"]["kernel"]
                self.assertEqual(len(events), 1)
                self.assertTrue(events[0]["overlap_request_ids"])
            self.assertEqual(diagnostic_action(cfg, dict(diagnosis=dict(cross_layer=result)))[0]["concurrency"], 1)
