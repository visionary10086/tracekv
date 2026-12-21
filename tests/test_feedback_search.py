"""Exercise the actual controller, including real snapshot parsing, without a GPU."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.decisions import build_optimization_report_view, _trend_role
from app.optimization import Controller, Options, control
from app.provenance import read_json
from app.timeline import stamp
from policy.monitoring import evaluate
from tools.run_experiment import append_json, write_json


class FeedbackSearchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = dict(model_path=tmp.name, requests=100, sample_interval_ms=1000,
                        max_tokens=4, max_model_len=512, gpu_kv_blocks=33)
        self.opts = dict(strategy="adaptive_multi", max_rounds=1, max_runs=11,
                         gpu_policies=["gpu_lru", "gpu_clock", "gpu_slru"], policies=[])
        self.min_tokens = 4
        self.bad = set()
        self.host = 7000
        self.pause_at = None
        self.calls = []
        self.formal_slow = False
        self.shift = False
        self.phase_slow_from = None
        self.no_gain = False
        self.slow_gpu = None

    def runner(self, out):
        m = read_json(out / "manifest.json")
        c = m["config"]
        self.calls.append(c)
        gpu, n = c["gpu_policy"], c["requests"]
        m.update(status="completed", git_worktree_dirty=False,
                 measurement_started_at_utc=stamp(1000), measurement_finished_at_utc=stamp(1010))
        for k in ("git_commit", "workload_sha256", "model_weights_digest",
                  "config.json_sha256", "tokenizer_config.json_sha256"):
            m[k] = "fixture"
        write_json(out / "manifest.json", m)
        samples = []
        for i in range(11):
            row = dict(run_id=out.name, timestamp=stamp(1000+i), sources=dict(kv="vllm", system="proc"),
                       kv=dict(usage_ratio=.2, counters=dict(prefix_cache_queries_total=i*200,
                                                             prefix_cache_hits_total=i*100)),
                       system=dict(mem_available_mb=self.host))
            samples.append(row)
            append_json(out / "snapshots.jsonl", row)
        for i in range(n):
            truncated = i == 0 and c["max_tokens"] < self.min_tokens
            append_json(out / "requests.jsonl", dict(run_id=out.name, request_id=i, case_id=str(i),
                started_at_utc=stamp(1000+i/10),
                input_prefix_sha256=str(i//50) if self.shift else str(i), success=True,
                ttft_ms=(100 if gpu == "gpu_lru" else
                         120 if self.phase_slow_from and len(self.calls) >= self.phase_slow_from
                         and gpu == "gpu_slru" and i >= 50 else 80),
                output_text="bad" if gpu in self.bad else "ok", finish_reason="length" if truncated else "stop"))
        ttft = {"gpu_lru": 100, "gpu_clock": 91, "gpu_slru": 75}[gpu]
        if self.no_gain and gpu != "gpu_lru":
            ttft = 100 if gpu == "gpu_clock" else 103
        if self.formal_slow and gpu != "gpu_lru" and n == 100 and self.slow_gpu in (None, gpu):
            ttft = 120
        end = getattr(self, "clock_e2e", 200) if gpu == "gpu_clock" else 200
        write_json(out / "request_summary.json", dict(successful_requests=n, failed_requests=0,
                   client_ttft_ms_p95=ttft, client_e2e_ms_p95=end, successful_requests_per_second=5,
                   successful_output_tokens_per_second=10, slo={"configured": False}))
        write_json(out / "analysis.json", dict(diagnosis={}, kv_monitoring=evaluate(m, samples, [], [], []),
                   gpu_cache=dict(gpu_policy=gpu, evicted_blocks=20)))
        if len(self.calls) == self.pause_at:
            control(self.root, "latest", "pause")

    def task(self, **kwargs):
        opt = Options(**dict(self.opts, **kwargs))
        return read_json(Controller(self.root, self.runner).start(self.cfg, opt))

    def test_no_rule_explores_original_workload_then_fresh_validation(self):
        h = self.task()
        trials = h["screens"][0]["trials"]
        self.assertEqual([t["reason"] for t in trials], ["ACTIVE_SEARCH"] * 2)
        self.assertEqual([t["gain_pct"] for t in trials], [9, 25])
        self.assertEqual(h["best_config"]["gpu_policy"], "gpu_slru")
        self.assertEqual([c["requests"] for c in self.calls], [100]+[30]*4+[100]*6)
        self.assertEqual(len({c["workload_path"] for c in self.calls}), 1)
        self.assertEqual(set(h["best_run_ids"]), {p["candidate"]["run_id"] for p in h["rounds"][0]["pairs"]})
        self.assertNotIn(h["screens"][0]["selected_run_id"], h["best_run_ids"])
        view = build_optimization_report_view(self.root, h["optimization_id"])
        self.assertEqual(view["basic"]["ttft_p95_ms"], 75)
        self.assertEqual(view["retained_run_ids"], h["best_run_ids"])
        # Same setup with one available screen should prioritize the previous winner.
        again = self.task(max_runs=9)
        self.assertEqual(again["screens"][0]["trials"][0]["config"]["gpu_policy"], "gpu_slru")

    def test_pause_mid_screen_reuses_completed_member(self):
        self.pause_at = 2
        h = self.task()
        self.assertEqual(h["status"], "paused")
        resumed = read_json(Controller(self.root, self.runner).resume(h["optimization_id"]))
        self.assertEqual(resumed["rounds"][0]["outcome"], "accept")
        self.assertEqual(len(self.calls), 11)

    def test_turnover_needs_continuous_screen_and_guard_on_each_side(self):
        self.shift = True
        self.clock_e2e = 180
        self.phase_slow_from = 1
        h = self.task()
        group = h["screens"][0]
        self.assertEqual(group["plan"], dict(requests=100, split=50))
        self.assertEqual([c["requests"] for c in self.calls], [100]*11)
        bad = next(t for t in group["trials"] if t["config"]["gpu_policy"] == "gpu_slru")
        self.assertEqual(bad["screening_reason"], "screen_no_gain")
        self.assertAlmostEqual(bad["score_pct"], -20/3)
        self.assertEqual(bad["phase_gains"], [20, -20])
        self.assertEqual(h["best_config"]["gpu_policy"], "gpu_clock")
        view = build_optimization_report_view(self.root, h["optimization_id"])
        self.assertEqual(view["screens"][0]["plan"]["split"], 50)

    def test_phase_regression_can_veto_formal_acceptance(self):
        self.shift = True
        self.phase_slow_from = 6
        h = self.task()
        self.assertEqual(h["rounds"][0]["reason"], "composite_below_threshold")
        self.assertEqual(h["best_config"]["gpu_policy"], "gpu_lru")

    def test_rejects_nonpositive_screens_without_spending_reserved_runs(self):
        self.no_gain = True
        h = self.task()
        self.assertEqual(h["stop_reason"], "screen_no_gain")
        self.assertEqual((len(h["runs"]), h["rounds"]), (5, []))
        self.assertFalse(h["unexecuted_actions"])
        v = build_optimization_report_view(self.root, h["optimization_id"])
        self.assertIn("综合得分", v["basic"]["final_decision"]["label"])

    def test_rollback_does_not_retry_failed_screen_when_budget_is_tight(self):
        self.bad = {"gpu_clock"}
        self.formal_slow = True
        h = self.task(max_rounds=2, max_runs=17)
        self.assertEqual(len(h["rounds"]), 1)
        self.assertEqual(len(h["runs"]), 11)
        self.assertEqual(h["best_config"]["gpu_policy"], "gpu_lru")

    def test_second_place_only_uses_fresh_formal_pairs(self):
        self.slow_gpu = "gpu_slru"
        self.formal_slow = True
        self.clock_e2e = 180
        h = self.task(max_rounds=2, max_runs=17)
        self.assertEqual([r["outcome"] for r in h["rounds"]], ["rollback", "accept"])
        self.assertEqual(len(h["screens"]), 1)
        self.assertEqual(h["best_config"]["gpu_policy"], "gpu_clock")
        r = h["rounds"][1]
        self.assertNotIn(r["selection"]["fallback_run_id"], h["best_run_ids"])
        self.assertEqual(r["pairs"][0]["order"], r["pairs"][1]["order"][::-1])
        self.assertEqual(len(self.calls), 17)

    def test_new_task_accepts_balanced_improvement_with_slower_first_token(self):
        self.formal_slow = True
        self.slow_gpu = "gpu_clock"
        self.clock_e2e = 120
        h = self.task(max_runs=9, gpu_policies=["gpu_lru","gpu_clock"])
        step = h["rounds"][0]
        self.assertEqual(step["paired_ttft_p95_gain_pct"], [-20]*3)
        self.assertEqual(step["reason"], "composite_passed")
        self.assertAlmostEqual(step["median_score_pct"], 20/3)
        self.assertEqual(h["best_config"]["gpu_policy"], "gpu_clock")
        self.assertEqual(h["scoring"], "balanced_v1")

    def test_balanced_threshold_applies_to_whole_score(self):
        h = self.task(max_runs=9, gpu_policies=["gpu_lru","gpu_clock"])
        step = h["rounds"][0]
        self.assertEqual(step["reason"], "composite_below_threshold")
        self.assertAlmostEqual(step["median_score_pct"], 3)
        self.assertEqual(h["best_config"]["gpu_policy"], "gpu_lru")

    def test_balanced_gain_never_bypasses_incorrect_answer(self):
        self.clock_e2e = 10
        self.bad = {"gpu_clock"}
        h = self.task(max_runs=9, gpu_policies=["gpu_lru","gpu_clock"])
        self.assertEqual(h["screens"][0]["trials"][0]["screening_reason"], "output_mismatch")
        self.assertFalse(h["rounds"])

    def test_rejection_cannot_exceed_round_or_run_limits(self):
        self.formal_slow = True
        for limits in (dict(max_rounds=1,max_runs=17),dict(max_rounds=2,max_runs=16)):
            h = self.task(**limits)
            self.assertEqual(len(h["runs"]), 11)
            self.assertEqual(len(h["rounds"]), 1)
            self.assertEqual(h["best_config"]["gpu_policy"], "gpu_lru")

    def test_unsafe_candidates_are_not_promoted(self):
        self.bad = {"gpu_clock", "gpu_slru"}
        h = self.task()
        self.assertEqual(h["stop_reason"], "screen_no_eligible_candidate")
        self.assertEqual(h["rounds"], [])
        self.assertEqual(h["best_config"]["gpu_policy"], "gpu_lru")
        self.assertTrue(all(t["screening_reason"] == "output_mismatch" for t in h["screens"][0]["trials"]))

    def test_screen_success_never_replaces_formal_rollback(self):
        self.formal_slow = True
        h = self.task()
        self.assertEqual(h["rounds"][0]["outcome"], "rollback")
        view = build_optimization_report_view(self.root, h["optimization_id"])
        self.assertEqual(view["basic"]["ttft_p95_ms"], 100)
        self.assertEqual(view["basic"]["gpu_policy"], "gpu_lru")

    def test_low_memory_never_forces_cpu(self):
        self.host = 2000
        h = self.task(gpu_policies=[], policies=["cpu_lru"])
        self.assertFalse(h["rounds"])
        self.assertEqual(len(self.calls), 1)
        self.assertIn("内存", h["last_window"]["skipped"][0]["skip"])

    def test_budget_is_reserved_before_screening(self):
        for limit, used in ((6, 1), (7, 7), (8, 7), (9, 9), (10, 9), (11, 11)):
            with self.subTest(limit=limit):
                h = self.task(max_runs=limit)
                self.assertEqual(len(h["runs"]), used)
                self.assertEqual(len(h["rounds"]), int(limit >= 7))
                if limit < 7:
                    self.assertEqual(h["unexecuted_actions"][0]["missing_runs"], 1)
                    self.assertEqual(build_optimization_report_view(self.root,h["optimization_id"])
                                     ["basic"]["final_decision"]["decision"], "run_incomplete")

    def test_partial_truncation_blocked_by_output_protection_without_mutating_max_tokens(self):
        self.min_tokens = 60
        h = self.task(max_runs=9, auto_token_limit=128)
        self.assertEqual([c["max_tokens"] for c in self.calls], [4])
        self.assertEqual(h["stop_reason"], "output_incomplete_or_truncated")
        self.assertEqual(h["initial"]["config"]["max_tokens"], 4)
        self.assertEqual(h["best_config"]["max_tokens"], 4)
        self.assertEqual(h["rounds"], [])
        self.assertNotIn("discarded_initial", h)
        self.assertNotIn("baseline_retries", h)
        self.assertFalse(any(r["role"] == "initial_rebuilt" for r in h["runs"]))
        diag = next(d for d in h["diagnostics"] if d["kind"] == "output_protection_blocked")
        self.assertFalse(diag["mutated"])
        self.assertEqual(diag["source_run_id"], h["initial"]["run_id"])
        self.assertTrue(diag["recommended_user_actions"])

    def test_truncated_baseline_stops_cleanly_even_with_tight_budget(self):
        self.min_tokens = 60
        h = self.task(max_runs=7)
        self.assertEqual(h["stop_reason"], "output_incomplete_or_truncated")
        self.assertEqual(len(h["runs"]), 1)
        self.assertEqual(h["best_config"]["max_tokens"], 4)
        self.assertNotIn("baseline_retries", h)
        self.assertTrue(any(d["kind"] == "output_protection_blocked" and d["mutated"] is False
                            for d in h["diagnostics"]))

    def test_unfinished_legacy_round_not_a_rejection(self):
        role = _trend_role("opt-f", dict(role="candidate", round=1, run_id="a"),
                           {1:dict(evaluated=False, outcome="rollback", pairs=[dict(candidate=dict(run_id="a"))])})
        self.assertEqual(role["label"], "对照未完成")

    def test_cpu_budgets_all_accounted_for(self):
        h = self.task(gpu_policies=[], policies=["cpu_lru", "cpu_sieve"], budgets=[72, 96], max_runs=6)
        pending = {(u["policy"], u["cpu_kv_blocks"]) for u in h["unexecuted_actions"] if u["kind"] == "cpu_policy"}
        self.assertEqual(pending, {(p,b) for p in ("cpu_lru","cpu_sieve") for b in (72,96)})

    def test_deadline_does_not_report_regression(self):
        def run(out):
            self.runner(out)
            if len(self.calls) == 3:
                controller.started -= 120
        controller = Controller(self.root, run)
        opts = Options(**dict(self.opts, max_runs=7, max_seconds=60))
        path = controller.start(self.cfg, opts)
        h = read_json(path)
        self.assertEqual(h["stop_reason"], "time_budget_reached")
        self.assertFalse(h["rounds"][0]["evaluated"])
        self.assertEqual(h["rounds"][0]["outcome"], "incomplete")
        self.assertEqual(h["best_config"]["gpu_policy"], "gpu_lru")
        self.assertIn("对照未完成", (path.parent/"report.md").read_text())
        self.assertEqual(build_optimization_report_view(self.root, h["optimization_id"])
                         ["basic"]["final_decision"]["decision"], "run_incomplete")
