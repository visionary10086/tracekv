"""Offline regression tests for Stage B adoption fixes (R1-R7) and Stage C API smoke checks."""
import json
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from app.decisions import build_optimization_report_view
from app.main import app
from app.optimization import Controller, Options
from app.provenance import read_json
from app.timeline import stamp
from types import SimpleNamespace

from contracts.cache import GPU_POLICIES
from policy.gpu import GPUFreeQueue, MISS_LIMIT
from policy.optimization import _window_candidate
from policy.monitoring import evaluate as evaluate_monitoring
from policy.replay import replay_candidates
from tools.benchmark import load_cases
from tools.run_experiment import ROOT, append_json, validate_config, write_json


class StageBAdoptionFixesTests(unittest.TestCase):
    def _run_sim(self, *, opts_kwargs, metrics_fn, dirty=False, drift_count=0, batch_invariant=False, requests=100,
                 base_text="deterministic cache answer", drift_text=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cfg = dict(
            model_path=tmp.name,
            workload_path="workloads/kv-hotspot-revisit.jsonl",
            policy="gpu_only",
            gpu_policy="gpu_lru",
            gpu_kv_blocks=33,
            cpu_kv_blocks=0,
            max_model_len=512,
            max_num_seqs=1,
            requests=requests,
            concurrency=1,
            warmup=1,
            max_tokens=64,
            trace_profile="sampling",
            sample_interval_ms=1000,
            batch_invariant=batch_invariant,
            seed=42,
        )

        def runner(out: Path):
            m = read_json(out / "manifest.json")
            c = m["config"]
            gpu, n = c["gpu_policy"], c["requests"]
            m.update(
                status="completed",
                git_worktree_dirty=dirty,
                measurement_started_at_utc=stamp(1000),
                measurement_finished_at_utc=stamp(1020),
                reused_server=True,
                server_startup_seconds=0.0,
                policy_switch_seconds=0.2,
                measurement_seconds=10.0,
                analysis_seconds=0.4,
            )
            for k in ("git_commit", "workload_sha256", "model_weights_digest",
                      "config.json_sha256", "tokenizer_config.json_sha256"):
                m[k] = "fixture"
            write_json(out / "manifest.json", m)
            info = metrics_fn(c)
            samples = []
            for i in range(11):
                row = dict(
                    run_id=out.name,
                    timestamp=stamp(1000 + i * 2),
                    sources=dict(kv="vllm", system="proc"),
                    kv=dict(
                        usage_ratio=0.72,
                        counters=dict(
                            prefix_cache_queries_total=i * 400,
                            prefix_cache_hits_total=int(i * 400 * info.get("hit_ratio", 0.3)),
                        ),
                    ),
                    system=dict(mem_available_mb=8000),
                )
                samples.append(row)
                append_json(out / "snapshots.jsonl", row)
            for i in range(n):
                is_hot = (i % 5 != 0)
                txt = base_text
                if gpu != "gpu_lru" and i < drift_count:
                    txt = drift_text(i) if drift_text else base_text + "."
                append_json(out / "requests.jsonl", dict(
                    run_id=out.name,
                    request_id=i,
                    case_id=f"hot-{i % 2}" if is_hot else f"cold-{i}",
                    started_at_utc=stamp(1000 + i * 0.18),
                    input_prefix_sha256=f"hot-{i % 2}" if is_hot else f"cold-{i}",
                    prompt_tokens=176,
                    completion_tokens=32,
                    success=True,
                    ttft_ms=info["hot_ttft"] if is_hot else info["cold_ttft"],
                    e2e_ms=(info["hot_ttft"] if is_hot else info["cold_ttft"]) + 500.0,
                    output_text=txt,
                    finish_reason="stop",
                ))
            write_json(out / "request_summary.json", dict(
                successful_requests=n,
                failed_requests=0,
                client_ttft_ms_p50=info["ttft_p50"],
                client_ttft_ms_p95=info["ttft_p95"],
                client_e2e_ms_p50=info["e2e_p50"],
                client_e2e_ms_p95=info["e2e_p95"],
                successful_requests_per_second=info["req_s"],
                successful_output_tokens_per_second=info["tok_s"],
                avg_prompt_tokens=176.0,
                avg_completion_tokens=32.0,
                output_completeness_rate=1.0,
                slo={"configured": False},
            ))
            write_json(out / "analysis.json", dict(
                diagnosis={},
                kv_monitoring=evaluate_monitoring(m, samples, [], [], []),
                gpu_cache=dict(gpu_policy=gpu, prefix_block_hits=info["hits"], allocated_blocks=1600, evicted_blocks=info["evictions"]),
            ))

        path = Controller(root, runner=runner).start(cfg, Options(**opts_kwargs))
        h = read_json(path)
        view = build_optimization_report_view(root, h["optimization_id"])
        return h, view

    def test_r1_cold_tail_p95_does_not_block_real_p50_cache_hit_speedup(self):
        # 80% hot requests drop TTFT 40% (300 -> 180ms), 20% cold misses keep P95 near 900ms (-1.1%).
        def metrics_fn(c):
            if c["gpu_policy"] == "gpu_lru":
                return dict(hot_ttft=300, cold_ttft=900, ttft_p50=300, ttft_p95=900,
                            e2e_p50=900, e2e_p95=1500, req_s=1.0, tok_s=40.0, hits=255, evictions=1858, hit_ratio=0.25)
            return dict(hot_ttft=180, cold_ttft=890, ttft_p50=180, ttft_p95=890,
                        e2e_p50=780, e2e_p95=1490, req_s=1.08, tok_s=43.2, hits=395, evictions=1718, hit_ratio=0.55)

        h, view = self._run_sim(
            opts_kwargs=dict(strategy="adaptive_multi", live=True, decision_mode="active_explore",
                             max_rounds=1, max_runs=11, gpu_policies=["gpu_lru", "gpu_lfu", "gpu_slru"], policies=[]),
            metrics_fn=metrics_fn,
        )
        self.assertEqual(h["rounds"][0]["outcome"], "accept")
        self.assertEqual(h["rounds"][0]["reason"], "composite_passed")
        self.assertIn(h["best_config"]["gpu_policy"], ("gpu_lfu", "gpu_slru"))
        self.assertEqual(view["basic"]["final_decision"]["decision"], "adopt_candidate")

    def test_r2_earlier_round_win_is_preserved_after_later_rollback(self):
        # Round 1 adopts gpu_lfu; Round 2 tests gpu_slru (tied -> rollback). Final decision MUST report adoption!
        def metrics_fn(c):
            if c["gpu_policy"] == "gpu_lru":
                return dict(hot_ttft=300, cold_ttft=900, ttft_p50=300, ttft_p95=900,
                            e2e_p50=900, e2e_p95=1500, req_s=1.0, tok_s=40.0, hits=255, evictions=1858, hit_ratio=0.25)
            return dict(hot_ttft=180, cold_ttft=890, ttft_p50=180, ttft_p95=890,
                        e2e_p50=780, e2e_p95=1490, req_s=1.08, tok_s=43.2, hits=395, evictions=1718, hit_ratio=0.55)

        h, view = self._run_sim(
            opts_kwargs=dict(strategy="adaptive_multi", live=True, quick_explore=True, decision_mode="active_explore",
                             max_rounds=2, max_runs=10, gpu_policies=["gpu_lru", "gpu_lfu", "gpu_slru"], policies=[]),
            metrics_fn=metrics_fn,
            requests=24,
        )
        self.assertEqual([r["outcome"] for r in h["rounds"]], ["provisional_accept", "rollback"])
        self.assertEqual(view["basic"]["final_decision"]["decision"], "provisional_adopt")
        self.assertIn("第 1 轮胜出", view["basic"]["final_decision"]["label"])

    def test_r3_allow_dirty_worktree_flag_unblocks_local_demo_while_default_stays_strict(self):
        def metrics_fn(c):
            if c["gpu_policy"] == "gpu_lru":
                return dict(hot_ttft=500, cold_ttft=500, ttft_p50=500, ttft_p95=500,
                            e2e_p50=1000, e2e_p95=1000, req_s=1.0, tok_s=40.0, hits=100, evictions=1500, hit_ratio=0.1)
            return dict(hot_ttft=300, cold_ttft=300, ttft_p50=300, ttft_p95=300,
                        e2e_p50=600, e2e_p95=600, req_s=1.6, tok_s=64.0, hits=480, evictions=1120, hit_ratio=0.7)

        # Default strict mode still blocks dirty worktree
        h_strict, _ = self._run_sim(
            opts_kwargs=dict(strategy="adaptive_multi", live=True, decision_mode="active_explore",
                             max_rounds=1, max_runs=11, gpu_policies=["gpu_lru", "gpu_lfu"], policies=[]),
            metrics_fn=metrics_fn,
            dirty=True,
        )
        self.assertEqual(h_strict["best_config"]["gpu_policy"], "gpu_lru")
        if h_strict["rounds"]:
            self.assertEqual(h_strict["rounds"][0]["outcome"], "inconclusive")
            self.assertEqual(h_strict["rounds"][0]["reason"], "unverified_or_changed_experiment_identity")

        # Explicit allow_dirty_worktree=True allows adoption and records warning
        h_demo, view_demo = self._run_sim(
            opts_kwargs=dict(strategy="adaptive_multi", live=True, decision_mode="active_explore",
                             allow_dirty_worktree=True, max_rounds=1, max_runs=11,
                             gpu_policies=["gpu_lru", "gpu_lfu"], policies=[]),
            metrics_fn=metrics_fn,
            dirty=True,
        )
        self.assertEqual(h_demo["rounds"][0]["outcome"], "accept")
        self.assertEqual(h_demo["best_config"]["gpu_policy"], "gpu_lfu")
        self.assertTrue(h_demo.get("worktree_dirty_warning"))
        self.assertEqual(view_demo["basic"]["final_decision"]["decision"], "adopt_candidate")

    def test_r5_nondeterministic_drift_tolerance_and_strict_batch_invariant(self):
        def metrics_fn(c):
            if c["gpu_policy"] == "gpu_lru":
                return dict(hot_ttft=500, cold_ttft=500, ttft_p50=500, ttft_p95=500,
                            e2e_p50=1000, e2e_p95=1000, req_s=1.0, tok_s=40.0, hits=100, evictions=1500, hit_ratio=0.1)
            return dict(hot_ttft=300, cold_ttft=300, ttft_p50=300, ttft_p95=300,
                        e2e_p50=600, e2e_p95=600, req_s=1.6, tok_s=64.0, hits=480, evictions=1120, hit_ratio=0.7)

        # 1/100 drift (99% consistent) with batch_invariant=False -> accepted with 0.99 consistency rate!
        h_ok, view_ok = self._run_sim(
            opts_kwargs=dict(strategy="adaptive_multi", live=True, decision_mode="active_explore",
                             max_rounds=1, max_runs=11, gpu_policies=["gpu_lru", "gpu_lfu"], policies=[]),
            metrics_fn=metrics_fn,
            drift_count=1,
            batch_invariant=False,
        )
        self.assertEqual(h_ok["rounds"][0]["outcome"], "accept")
        self.assertAlmostEqual(view_ok["basic"]["output_consistency_rate"], 0.99, places=2)

        # Same 1/100 drift when batch_invariant=True -> strictly rejected!
        h_strict, _ = self._run_sim(
            opts_kwargs=dict(strategy="adaptive_multi", live=True, decision_mode="active_explore",
                             max_rounds=1, max_runs=11, gpu_policies=["gpu_lru", "gpu_lfu"], policies=[]),
            metrics_fn=metrics_fn,
            drift_count=1,
            batch_invariant=True,
        )
        self.assertEqual(h_strict["best_config"]["gpu_policy"], "gpu_lru")
        if h_strict["rounds"]:
            self.assertEqual(h_strict["rounds"][0]["outcome"], "inconclusive")
            self.assertEqual(h_strict["rounds"][0]["reason"], "output_mismatch")

        # 36/100 drift (64% is below both consistency thresholds) even with batch_invariant=False -> rejected!
        h_bad, _ = self._run_sim(
            opts_kwargs=dict(strategy="adaptive_multi", live=True, decision_mode="active_explore",
                             max_rounds=1, max_runs=11, gpu_policies=["gpu_lru", "gpu_lfu"], policies=[]),
            metrics_fn=metrics_fn,
            drift_count=36,
            batch_invariant=False,
        )
        self.assertEqual(h_bad["best_config"]["gpu_policy"], "gpu_lru")
        if h_bad["rounds"]:
            self.assertEqual(h_bad["rounds"][0]["outcome"], "inconclusive")
            self.assertEqual(h_bad["rounds"][0]["reason"], "output_mismatch")

    # ---- WP-9: FP16 cache-hit micro drift vs real corruption, rate persistence, nested acks ----
    WP8_BASE = "The GPU cache keeps hot prefix blocks resident, so repeated prompts reuse KV and reply faster."
    WP8_MICRO = "The GPU cache keeps hot prefix blocks resident, so repeated prompts reuse KV and respond faster."
    WP8_GARBAGE = "zq## 0x7f 9a!! ... lorem ipsum unrelated noise ### ~~ 42 ~~"

    @staticmethod
    def _fast_metrics(c):
        if c["gpu_policy"] == "gpu_lru":
            return dict(hot_ttft=300, cold_ttft=900, ttft_p50=300, ttft_p95=900,
                        e2e_p50=900, e2e_p95=1500, req_s=1.0, tok_s=40.0, hits=255, evictions=1858, hit_ratio=0.25)
        return dict(hot_ttft=180, cold_ttft=890, ttft_p50=180, ttft_p95=890,
                    e2e_p50=780, e2e_p95=1490, req_s=1.08, tok_s=43.2, hits=395, evictions=1718, hit_ratio=0.55)

    def _wp8_sim(self, *, drift_text, batch_invariant=False, max_rounds=1, drift_count=6):
        return self._run_sim(
            opts_kwargs=dict(strategy="adaptive_multi", live=True, quick_explore=True, decision_mode="active_explore",
                             max_rounds=max_rounds, max_runs=10,
                             gpu_policies=["gpu_lru", "gpu_lfu", "gpu_slru"], policies=[]),
            metrics_fn=self._fast_metrics,
            requests=48,
            drift_count=drift_count,
            batch_invariant=batch_invariant,
            base_text=self.WP8_BASE,
            drift_text=drift_text,
        )

    def test_wp9_pair_output_similarity_reports_verbatim_and_similarity(self):
        from app.provenance import pair_output_consistency_rate, pair_output_similarity
        with tempfile.TemporaryDirectory() as td:
            base, cand = Path(td) / "a.jsonl", Path(td) / "b.jsonl"
            for i in range(48):
                row = dict(request_id=i, case_id=f"c{i}", success=True, output_text=self.WP8_BASE)
                append_json(base, row)
                append_json(cand, dict(row, output_text=self.WP8_MICRO if i < 6 else self.WP8_BASE))
            sim = pair_output_similarity(base, cand)
            self.assertEqual(sim["compared"], 48)
            self.assertEqual(sim["verbatim_rate"], 0.875)
            self.assertGreaterEqual(sim["mean_similarity"], 0.95)
            self.assertLess(sim["min_similarity"], 1.0)
            self.assertEqual(pair_output_consistency_rate(base, cand), 0.875)

    def test_wp9_pair_outputs_acceptable_thresholds(self):
        from policy.optimization import _pair_outputs_acceptable
        free = dict(config=dict(batch_invariant=False), output_completeness=dict(checked=0))
        base, cand = dict(free, output_digest="ok"), dict(free, output_digest="bad")
        same = dict(free, output_digest="ok")
        self.assertTrue(_pair_outputs_acceptable({}, base, same))
        self.assertTrue(_pair_outputs_acceptable({"output_consistency_rate": 0.96}, base, cand))
        self.assertTrue(_pair_outputs_acceptable(
            {"output_consistency_rate": 0.875, "output_similarity_rate": 0.98}, base, cand))
        for rate, similarity, expected in [
            (0.80, 0.10, True),
            (0.799, 0.76, False),
            (0.65, 0.77, True),
            (0.65, 0.769, False),
            (0.649, 1.0, False),
        ]:
            self.assertEqual(_pair_outputs_acceptable(
                {"output_consistency_rate": rate, "output_similarity_rate": similarity},
                base, cand), expected)
        self.assertFalse(_pair_outputs_acceptable({}, base, cand))
        strict = dict(cand, config=dict(batch_invariant=True))
        self.assertFalse(_pair_outputs_acceptable(
            {"output_consistency_rate": 0.99, "output_similarity_rate": 0.999}, base, strict))
        checked = dict(cand, output_completeness=dict(checked=4))
        self.assertFalse(_pair_outputs_acceptable(
            {"output_consistency_rate": 0.99, "output_similarity_rate": 0.999}, base, checked))

    def test_wp9_wp8_fp16_micro_drift_accepted_and_rate_persisted(self):
        h, _ = self._wp8_sim(drift_text=lambda i: self.WP8_MICRO)
        step = h["rounds"][0]
        self.assertEqual(step["outcome"], "provisional_accept")
        pair = step["pairs"][-1]
        self.assertEqual(pair["output_consistency_rate"], 0.875)
        self.assertGreaterEqual(pair["output_similarity_rate"], 0.95)

    def test_wp9_garbage_drift_rejected_rate_persisted_and_exploration_continues(self):
        h, _ = self._wp8_sim(drift_text=lambda i: self.WP8_GARBAGE, max_rounds=2, drift_count=18)
        self.assertEqual(len(h["rounds"]), 2)  # no StopTask after the first mismatch
        for step in h["rounds"]:
            self.assertEqual((step["outcome"], step["reason"]), ("inconclusive", "output_mismatch"))
            self.assertTrue(step["evaluated"])
            pair = step["pairs"][-1]
            self.assertEqual(pair["output_consistency_rate"], 0.625)
            self.assertLess(pair["output_similarity_rate"], 0.92)
        self.assertEqual({s["candidate_config"]["gpu_policy"] for s in h["rounds"]}, {"gpu_lfu", "gpu_slru"})

    def test_wp9_batch_invariant_micro_drift_strictly_rejected_with_rate_persisted(self):
        h, _ = self._wp8_sim(drift_text=lambda i: self.WP8_MICRO, batch_invariant=True)
        step = h["rounds"][0]
        self.assertEqual((step["outcome"], step["reason"]), ("inconclusive", "output_mismatch"))
        pair = step["pairs"][-1]
        self.assertEqual(pair["output_consistency_rate"], 0.875)
        self.assertNotEqual(pair["output_consistency_rate"], 0.0)

    def test_wp9_report_renders_nested_gpu_applied_ack(self):
        from tools.report import _applied_ack_line
        line = _applied_ack_line({"gpu": {"gpu_policy": "gpu_lru", "version": 3, "pid": 12341}})
        self.assertEqual(line, "- 本轮结束时使用 gpu_lru，策略版本 3，引擎 PID 12341。")
        self.assertNotIn("—", line)
        both = _applied_ack_line({"gpu": {"gpu_policy": "gpu_lru", "version": 3, "pid": 12341},
                                  "cpu": {"algorithm": "cpu_lru", "version": 1, "pid": 12341}})
        self.assertEqual(both, "- 本轮结束时使用 gpu_lru / cpu_lru，策略版本 GPU v3 / CPU v1，引擎 PID 12341。")
        flat = _applied_ack_line({"algorithm": "lru", "version": 4, "pid": 19108})
        self.assertEqual(flat, "- 本轮结束时使用 lru，策略版本 4，引擎 PID 19108。")

    def test_r4_r7_8gb_5070_workloads_fit_512_context_and_differentiate_policies_at_32_blocks(self):
        demo_cfg = validate_config(
            json.loads((ROOT / "configs/qwen3-8b-awq-5070-demo.json").read_text(encoding="utf-8")),
            check_paths=False,
        )
        self.assertEqual(demo_cfg["gpu_kv_blocks"], 33)
        self.assertEqual(demo_cfg["max_model_len"], 512)
        self.assertTrue(demo_cfg["disable_thinking"])

        def replay_at_32(filename):
            rows = load_cases(ROOT / "workloads" / filename)
            with tempfile.TemporaryDirectory() as td:
                for i, r in enumerate(rows):
                    txt = r["messages"][0]["content"]
                    est_tok = int(len(txt.split()) * 1.15) + 16
                    self.assertLessEqual(est_tok + 64, 512, f"{filename} case {r['id']} exceeds 512 ctx")
                    pfx = "\n".join(txt.splitlines()[:-1])
                    append_json(Path(td) / "requests.jsonl", {
                        "request_id": i, "case_id": r["id"], "input_prefix_sha256": str(hash(pfx)),
                        "prompt_tokens": est_tok, "success": True,
                    })
                return replay_candidates(Path(td), gpu_policies=GPU_POLICIES, gpu_capacity=32, incumbent_gpu="gpu_lru")

        rev = {g["policy"]: g["hit_rate"] for g in replay_at_32("kv-hotspot-revisit.jsonl")["gpu_results"]}
        self.assertGreater(rev["gpu_lfu"], rev["gpu_lru"] + 0.15)
        self.assertGreater(rev["gpu_slru"], rev["gpu_lru"] + 0.15)

        seq = {g["policy"]: g["hit_rate"] for g in replay_at_32("kv-seq-scan.jsonl")["gpu_results"]}
        self.assertGreater(seq["gpu_slru"], seq["gpu_lru"] + 0.15)

        shf = {g["policy"]: g["hit_rate"] for g in replay_at_32("kv-hotspot-shift.jsonl")["gpu_results"]}
        self.assertGreater(shf["gpu_lru"], shf["gpu_lfu"] + 0.25)

    @staticmethod
    def _s1_analysis(*, findings=(), tested_gpu=(), window_ranked=()):
        gpu_rows = [
            dict(policy="gpu_lru", hit_rate=0.20, hit_rate_delta_vs_incumbent=0.0, evictions=120),
            dict(policy="gpu_lfu", hit_rate=0.35, hit_rate_delta_vs_incumbent=0.15, evictions=90),
            dict(policy="gpu_slru", hit_rate=0.33, hit_rate_delta_vs_incumbent=0.13, evictions=95),
        ]
        # 72 CPU blocks replay far better than 32 GPU blocks, but needs a restart + PCIe reloads.
        cpu_rows = [
            dict(policy="cpu_lru", hit_rate=0.70, hit_rate_delta_vs_incumbent=0.50, evictions=0),
            dict(policy="cpu_lfu", hit_rate=0.68, hit_rate_delta_vs_incumbent=0.48, evictions=0),
        ]
        return dict(
            search=dict(live=False, decision_mode="active_explore", quick_explore=True,
                        gpu_policies=["gpu_lru", "gpu_lfu", "gpu_slru"], policies=["cpu_lru", "cpu_lfu"],
                        previous_gains={}, telemetry_confidence="ok",
                        tested_gpu={"gpu_lru", *tested_gpu}, tested={("gpu_only", 0)}, mismatched=set()),
            window_advice=dict(run_id="r0", reason="", config_patch={},
                               evidence=dict(ranked=list(window_ranked), samples=5, window_seconds=60, metrics={})),
            kv_monitoring=dict(
                metrics=dict(host_available_mb_min=dict(value=8000)),
                profile=dict(thresholds=dict(host_available_mb_low=1024, host_available_mb_for_offload=2048)),
                findings=list(findings),
            ),
            offline_replay=dict(status="ok", gpu_results=gpu_rows, cpu_results=cpu_rows),
        )

    def test_s1_gpu_only_prioritizes_zero_restart_gpu_policies_over_cpu_replay(self):
        cfg = dict(policy="gpu_only", gpu_policy="gpu_lru", gpu_kv_blocks=33, cpu_kv_blocks=0)
        cand, code = _window_candidate(cfg, self._s1_analysis(), [72])
        self.assertEqual(cand["policy"], "gpu_only")
        self.assertEqual(cand["cpu_kv_blocks"], 0)
        self.assertIn(cand["gpu_policy"], ("gpu_lfu", "gpu_slru"))
        self.assertEqual(code, "REPLAY_PRESCREEN")

        # Next round keeps exhausting the remaining zero-restart GPU candidate first.
        cand, _ = _window_candidate(cfg, self._s1_analysis(tested_gpu={"gpu_lfu"}), [72])
        self.assertEqual((cand["policy"], cand["gpu_policy"]), ("gpu_only", "gpu_slru"))

        # Once GPU policies are exhausted, CPU offload is evaluated as before.
        cand, _ = _window_candidate(cfg, self._s1_analysis(tested_gpu={"gpu_lfu", "gpu_slru"}), [72])
        self.assertEqual((cand["policy"], cand["cpu_kv_blocks"]), ("cpu_lru", 72))

        # Explicit GPU pressure (capacity_pressure / TRIAL_CPU_OFFLOAD) keeps CPU replay ordering.
        pressure = [dict(id="capacity_pressure", status="triggered", next_action="compare_cpu_lru")]
        cand, _ = _window_candidate(cfg, self._s1_analysis(findings=pressure), [72])
        self.assertEqual((cand["policy"], cand["cpu_kv_blocks"]), ("cpu_lru", 72))
        trial = [dict(id="cpu_lru", code="TRIAL_CPU_OFFLOAD", reason="")]
        cand, _ = _window_candidate(cfg, self._s1_analysis(window_ranked=trial), [72])
        self.assertEqual(cand["policy"], "cpu_lru")

    def test_s2_four_consecutive_scan_misses_do_not_wipe_lfu_or_slru(self):
        self.assertEqual(MISS_LIMIT, 8)

        class FreeList(list):
            @property
            def num_free_blocks(self):
                return len(self)

            def get_all_free_blocks(self):
                return list(self)

        for name in ("gpu_lfu", "gpu_slru"):
            with self.subTest(policy=name):
                blocks = FreeList(SimpleNamespace(block_id=i, block_hash=i, ref_cnt=0, is_null=False)
                                  for i in range(4))
                q = GPUFreeQueue(blocks, name, 4, lambda *args: None)
                old = q.index
                self.assertFalse(q.request_finished(32))  # hot reuse observed
                for _ in range(4):  # kv-seq-scan style cold burst
                    self.assertFalse(q.request_finished(0))
                self.assertIs(q.index, old)
                for _ in range(MISS_LIMIT - 1 - 4):
                    self.assertFalse(q.request_finished(0))
                self.assertIs(q.index, old)
                self.assertTrue(q.request_finished(0))  # MISS_LIMIT-th miss at idle boundary
                self.assertIsNot(q.index, old)

    def test_stage_c_web_api_and_static_pages_smoke(self):
        client = TestClient(app)
        for path in ("/monitor", "/experiments", "/report", "/runs", "/api/v1/environment",
                     "/api/v1/strategies", "/api/v1/launch-preset", "/api/v1/reports/trend",
                     "/api/v1/interfaces"):
            resp = client.get(path)
            self.assertEqual(resp.status_code, 200, f"GET {path} failed with {resp.status_code}")


if __name__ == "__main__":
    unittest.main()
