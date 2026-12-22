"""Offline unit tests for Fix-1 core policy & backend architecture fixes:
BUG-B-03, BUG-B-02, BUG-A-12, BUG-A-02, BUG-A-08, BUG-A-01.
"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import integrations
from app.comparisons import Comparisons, load_manual_decisions, summarize_comparison
from app.jobs import Jobs
from app.main import app
from app.optimization import Controller, Options
from app.provenance import read_json
from app.timeline import stamp
from contracts.platform import EbpfBatch
from policy.monitoring import evaluate as evaluate_monitoring
from policy.optimization import evaluate_pairs, evaluate_quick_pair
from tools.run_experiment import _extract_server_error_summary, append_json, write_json


def _make_gpu_pair(
    *,
    reqs=100,
    base_ttft_p50=20.0,
    base_ttft_p95=30.0,
    cand_ttft_p50=19.5,
    cand_ttft_p95=29.25,
    base_e2e_p50=200.0,
    base_e2e_p95=250.0,
    cand_e2e_p50=196.0,
    cand_e2e_p95=245.0,
    base_tok_s=100.0,
    cand_tok_s=103.5,
    base_req_s=2.0,
    cand_req_s=2.07,
    base_hits=516,
    cand_hits=699,
    base_evict=1258,
    cand_evict=1075,
    base_policy="gpu_only",
    cand_policy="gpu_only",
    base_gpu_policy="gpu_lru",
    cand_gpu_policy="gpu_lfu",
    base_gpu_blocks=33,
    cand_gpu_blocks=33,
    repeat=1,
):
    ids = {
        "git_commit": "abc123",
        "git_worktree_dirty": False,
        "model_weights_digest": "w",
        "config.json_sha256": "c",
        "tokenizer_config.json_sha256": "t",
        "workload_sha256": "wl",
    }
    comp = {
        "total": reqs, "successful": reqs, "truncated": 0, "unclosed_think": 0,
        "incomplete": 0, "unknown_finish": 0, "checked": 0, "incorrect": 0,
        "all_complete": True, "all_truncated": False,
    }
    base = {
        "run_id": f"base-{repeat}",
        "identities": dict(ids),
        "config": {
            "requests": reqs, "policy": base_policy, "gpu_policy": base_gpu_policy,
            "gpu_kv_blocks": base_gpu_blocks, "concurrency": 1,
            "model_path": "/m", "workload_path": "/w", "disable_thinking": False,
        },
        "output_digest": "same-digest",
        "output_count": reqs,
        "output_completeness": dict(comp),
        "gpu_cache": {
            "gpu_policy": base_gpu_policy,
            "prefix_block_hits": base_hits,
            "evicted_blocks": base_evict,
        },
        "request_summary": {
            "successful_requests": reqs,
            "failed_requests": 0,
            "client_ttft_ms_p50": base_ttft_p50,
            "client_ttft_ms_p95": base_ttft_p95,
            "client_e2e_ms_p50": base_e2e_p50,
            "client_e2e_ms_p95": base_e2e_p95,
            "successful_output_tokens_per_second": base_tok_s,
            "successful_requests_per_second": base_req_s,
            "slo": {"configured": False},
        },
    }
    cand = {
        "run_id": f"cand-{repeat}",
        "identities": dict(ids),
        "config": {
            "requests": reqs, "policy": cand_policy, "gpu_policy": cand_gpu_policy,
            "gpu_kv_blocks": cand_gpu_blocks, "concurrency": 1,
            "model_path": "/m", "workload_path": "/w", "disable_thinking": False,
        },
        "output_digest": "same-digest",
        "output_count": reqs,
        "output_completeness": dict(comp),
        "gpu_cache": {
            "gpu_policy": cand_gpu_policy,
            "prefix_block_hits": cand_hits,
            "evicted_blocks": cand_evict,
        },
        "request_summary": {
            "successful_requests": reqs,
            "failed_requests": 0,
            "client_ttft_ms_p50": cand_ttft_p50,
            "client_ttft_ms_p95": cand_ttft_p95,
            "client_e2e_ms_p50": cand_e2e_p50,
            "client_e2e_ms_p95": cand_e2e_p95,
            "successful_output_tokens_per_second": cand_tok_s,
            "successful_requests_per_second": cand_req_s,
            "slo": {"configured": False},
        },
    }
    return {"repeat": repeat, "baseline": base, "candidate": cand}


class BugB02CacheHitAdoptionTests(unittest.TestCase):
    def test_quick_pair_adopts_same_capacity_gpu_cache_hit_gain(self):
        # +38.6% prefix_block_hits (233->323), evictions down (621->531), TTFT +2.5%, tok/s +2.0% (<5%)
        pair = _make_gpu_pair(
            reqs=48,
            base_ttft_p50=20.0, cand_ttft_p50=19.5,
            base_ttft_p95=30.0, cand_ttft_p95=29.25,
            base_tok_s=100.0, cand_tok_s=102.0,
            base_hits=233, cand_hits=323,
            base_evict=621, cand_evict=531,
        )
        dec, reason, details = evaluate_quick_pair([pair], threshold=5.0)
        self.assertEqual((dec, reason), ("provisional_accept", "exploration_cache_hit_gain"))
        p0 = details["pairs"][0]
        self.assertAlmostEqual(p0["prefix_hit_gain_pct"], (323 - 233) / 233 * 100.0, places=3)
        self.assertEqual(p0["eviction_reduction"], 90)
        self.assertTrue(p0["cache_hit_pass"])

    def test_quick_pair_rejects_degraded_latency_or_insufficient_cache_gain(self):
        # Real latency regression (-4% TTFT) MUST be rolled back despite +40% hits
        regressed = _make_gpu_pair(
            reqs=48,
            base_ttft_p50=20.0, cand_ttft_p50=20.8,
            base_ttft_p95=30.0, cand_ttft_p95=31.2,
            base_tok_s=100.0, cand_tok_s=102.5,
            base_hits=200, cand_hits=300,
            base_evict=600, cand_evict=500,
        )
        dec, reason, _ = evaluate_quick_pair([regressed], threshold=5.0)
        self.assertEqual((dec, reason), ("rollback", "exploration_gain_below_threshold"))

        # Hit gain < 20% (+15%) MUST be rolled back
        low_hit = _make_gpu_pair(
            reqs=48,
            base_ttft_p50=20.0, cand_ttft_p50=19.5,
            base_ttft_p95=30.0, cand_ttft_p95=29.25,
            base_tok_s=100.0, cand_tok_s=102.0,
            base_hits=200, cand_hits=230,
            base_evict=600, cand_evict=570,
        )
        dec, reason, _ = evaluate_quick_pair([low_hit], threshold=5.0)
        self.assertEqual((dec, reason), ("rollback", "exploration_gain_below_threshold"))

        # No eviction reduction MUST be rolled back
        no_evict_drop = _make_gpu_pair(
            reqs=48,
            base_ttft_p50=20.0, cand_ttft_p50=19.5,
            base_ttft_p95=30.0, cand_ttft_p95=29.25,
            base_tok_s=100.0, cand_tok_s=102.0,
            base_hits=200, cand_hits=300,
            base_evict=600, cand_evict=600,
        )
        dec, reason, _ = evaluate_quick_pair([no_evict_drop], threshold=5.0)
        self.assertEqual((dec, reason), ("rollback", "exploration_gain_below_threshold"))

    def test_formal_balanced_pairs_adopts_cache_hit_gain_and_blocks_regressions(self):
        # 3 pairs: +35.5% hits (516->699), evictions -183, TTFT +2.5%, E2E +2.0%, tok/s +3.5%
        # Composite score ~2.7% (<5% standard threshold), should accept via cache-hit path!
        pairs = [_make_gpu_pair(repeat=i) for i in (1, 2, 3)]
        dec, reason, gains = evaluate_pairs(pairs, threshold=5.0, balanced=True)
        self.assertEqual((dec, reason), ("accept", "composite_passed_with_cache_hit_gain"))
        self.assertEqual(len(gains), 3)

        # Single-pair severe latency regression (-4% TTFT, score < -3%) MUST roll back!
        bad_pairs = [
            _make_gpu_pair(repeat=1),
            _make_gpu_pair(repeat=2),
            _make_gpu_pair(
                repeat=3,
                base_ttft_p50=20.0, cand_ttft_p50=21.2,
                base_ttft_p95=30.0, cand_ttft_p95=31.8,
                base_e2e_p50=200.0, cand_e2e_p50=210.0,
                base_e2e_p95=250.0, cand_e2e_p95=262.0,
                base_tok_s=100.0, cand_tok_s=95.0,
                base_req_s=2.0, cand_req_s=1.9,
            ),
        ]
        dec_bad, reason_bad, _ = evaluate_pairs(bad_pairs, threshold=5.0, balanced=True)
        self.assertEqual(dec_bad, "rollback")
        self.assertEqual(reason_bad, "composite_below_threshold")

        # Negative median score MUST roll back even with +35% hits
        neg_pairs = [
            _make_gpu_pair(
                repeat=i,
                base_ttft_p50=20.0, cand_ttft_p50=20.3,
                base_ttft_p95=30.0, cand_ttft_p95=30.5,
                base_e2e_p50=200.0, cand_e2e_p50=202.0,
                base_e2e_p95=250.0, cand_e2e_p95=253.0,
                base_tok_s=100.0, cand_tok_s=99.0,
                base_req_s=2.0, cand_req_s=1.98,
            )
            for i in (1, 2, 3)
        ]
        dec_neg, _, _ = evaluate_pairs(neg_pairs, threshold=5.0, balanced=True)
        self.assertEqual(dec_neg, "rollback")


class BugB03ReplaySkipScreenAndOutputContractTests(unittest.TestCase):
    def _build_hotspot_runner(self, *, calls, metrics_fn, drift_count=0):
        base_text = "The GPU cache retains hot prefix blocks for fast reuse across repeated prompts."
        drift_text = "The GPU cache retains hot prefix blocks for fast reuse across repeated queries."

        def runner(out: Path):
            m = read_json(out / "manifest.json")
            c = m["config"]
            calls.append((c["gpu_policy"], c["requests"]))
            gpu, n = c["gpu_policy"], c["requests"]
            m.update(
                status="completed",
                git_worktree_dirty=False,
                measurement_started_at_utc=stamp(1000),
                measurement_finished_at_utc=stamp(1020),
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
                txt = drift_text if (gpu != "gpu_lru" and i < drift_count) else base_text
                append_json(out / "requests.jsonl", dict(
                    run_id=out.name,
                    request_id=i,
                    case_id=f"hot-{i % 2}" if is_hot else f"cold-{i}",
                    started_at_utc=stamp(1000 + i * 0.18),
                    input_prefix_sha256=f"hot-{i % 2}" if is_hot else f"cold-{i}",
                    prompt_tokens=176,
                    completion_tokens=32,
                    success=True,
                    ttft_ms=info["ttft_p50"],
                    e2e_ms=info["e2e_p50"],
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
                slo={"configured": False},
            ))
            write_json(out / "analysis.json", dict(
                diagnosis={},
                kv_monitoring=evaluate_monitoring(m, samples, [], [], []),
                gpu_cache=dict(
                    gpu_policy=gpu,
                    prefix_block_hits=info["hits"],
                    allocated_blocks=1600,
                    evicted_blocks=info["evictions"],
                ),
            ))

        return runner

    def test_formal_skips_30req_screen_when_offline_replay_recommends_and_writes_output_acceptable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls = []

            def metrics_fn(c):
                if c["gpu_policy"] == "gpu_lru":
                    return dict(
                        ttft_p50=20.0, ttft_p95=30.0, e2e_p50=200.0, e2e_p95=250.0,
                        req_s=2.0, tok_s=100.0, hits=516, evictions=1258, hit_ratio=0.25,
                    )
                return dict(
                    ttft_p50=19.5, ttft_p95=29.25, e2e_p50=196.0, e2e_p95=245.0,
                    req_s=2.07, tok_s=103.5, hits=699, evictions=1075, hit_ratio=0.55,
                )

            cfg = dict(
                model_path=tmp,
                workload_path="workloads/kv-hotspot-revisit.jsonl",
                policy="gpu_only", gpu_policy="gpu_lru", gpu_kv_blocks=33, cpu_kv_blocks=0,
                max_model_len=512, max_num_seqs=1, requests=100, concurrency=1, warmup=1,
                max_tokens=64, trace_profile="sampling", sample_interval_ms=1000, seed=42,
            )
            opts = Options(
                strategy="adaptive_multi",
                use_offline_replay=True,
                screen_candidates=2,
                decision_mode="active_explore",
                max_rounds=1,
                max_runs=11,
                gpu_policies=["gpu_lru", "gpu_lfu", "gpu_slru"],
                policies=[],
            )
            hist_path = Controller(root, runner=self._build_hotspot_runner(calls=calls, metrics_fn=metrics_fn, drift_count=6)).start(cfg, opts)
            h = read_json(hist_path)

            # 1 initial + 6 formal runs = 7 total (0 screen runs of 30 requests!)
            self.assertEqual(len(calls), 7)
            self.assertTrue(all(n == 100 for _, n in calls))
            self.assertFalse(h.get("screens"))
            step = h["rounds"][0]
            self.assertEqual(step["candidate_reason"], "REPLAY_PRESCREEN")
            self.assertTrue(step["screen_skipped_by_offline_replay"])
            self.assertEqual(step["prescreen_source"], "offline_replay")
            self.assertTrue(step["selection"]["screen_skipped_by_offline_replay"])
            self.assertEqual(step["selection"]["prescreen_source"], "offline_replay")
            # Adopted via cache-hit gain path (BUG-B-02) with FP16 micro-drift tolerated!
            self.assertEqual(step["outcome"], "accept")
            self.assertEqual(step["reason"], "composite_passed_with_cache_hit_gain")
            # Cross-package contract: every pair records output_acceptable=True and gpu_cache_gain
            for pair in step["pairs"]:
                self.assertIs(pair["output_acceptable"], True)
                self.assertGreaterEqual(pair["gpu_cache_gain"]["prefix_hit_gain_pct"], 35.0)
                self.assertEqual(pair["gpu_cache_gain"]["eviction_reduction"], 183)

    def test_online_screen_rescues_high_cache_hit_candidate_with_mild_noise_but_kills_severe_drop(self):
        # When use_offline_replay=False, online _screen() runs.
        # Case 1: +30% hits, evicted down, mild short-sample noise (-6.1% score >= -10%) -> NOT killed!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls = []

            def mild_noise_fn(c):
                if c["gpu_policy"] == "gpu_lru":
                    if c["requests"] == 30:
                        return dict(
                            ttft_p50=20.0, ttft_p95=30.0, e2e_p50=200.0, e2e_p95=250.0,
                            req_s=2.0, tok_s=100.0, hits=170, evictions=400, hit_ratio=0.25,
                        )
                    return dict(
                        ttft_p50=20.0, ttft_p95=30.0, e2e_p50=200.0, e2e_p95=250.0,
                        req_s=2.0, tok_s=100.0, hits=516, evictions=1258, hit_ratio=0.25,
                    )
                if c["requests"] == 30:
                    # Mild short-sample noise: ~-6% across metrics, hits +30% (170->221), evictions down
                    return dict(
                        ttft_p50=21.2, ttft_p95=31.8, e2e_p50=212.0, e2e_p95=265.0,
                        req_s=1.88, tok_s=94.0, hits=221, evictions=349, hit_ratio=0.50,
                    )
                return dict(
                    ttft_p50=19.5, ttft_p95=29.25, e2e_p50=196.0, e2e_p95=245.0,
                    req_s=2.07, tok_s=103.5, hits=699, evictions=1075, hit_ratio=0.55,
                )

            cfg = dict(
                model_path=tmp,
                workload_path="workloads/kv-hotspot-revisit.jsonl",
                policy="gpu_only", gpu_policy="gpu_lru", gpu_kv_blocks=33, cpu_kv_blocks=0,
                max_model_len=512, max_num_seqs=1, requests=100, concurrency=1, warmup=1,
                max_tokens=64, trace_profile="sampling", sample_interval_ms=1000, seed=42,
            )
            opts = Options(
                strategy="adaptive_multi",
                use_offline_replay=False,
                screen_candidates=1,
                decision_mode="active_explore",
                max_rounds=1,
                max_runs=11,
                gpu_policies=["gpu_lru", "gpu_lfu"],
                policies=[],
            )
            hist_path = Controller(root, runner=self._build_hotspot_runner(calls=calls, metrics_fn=mild_noise_fn)).start(cfg, opts)
            h = read_json(hist_path)
            self.assertEqual(len(h["screens"]), 1)
            trial = h["screens"][0]["trials"][0]
            self.assertTrue(trial["eligible"])
            self.assertTrue(trial.get("screen_cache_hit_rescued"))
            self.assertEqual(len(h["rounds"]), 1)
            self.assertEqual(h["rounds"][0]["outcome"], "accept")

        # Case 2: severe degradation (-13.5% score < -10%) -> STILL killed as screen_no_gain!
        with tempfile.TemporaryDirectory() as tmp2:
            root2 = Path(tmp2)
            calls2 = []

            def severe_drop_fn(c):
                if c["gpu_policy"] == "gpu_lru":
                    return dict(
                        ttft_p50=20.0, ttft_p95=30.0, e2e_p50=200.0, e2e_p95=250.0,
                        req_s=2.0, tok_s=100.0, hits=170, evictions=400, hit_ratio=0.25,
                    )
                return dict(
                    ttft_p50=23.0, ttft_p95=34.5, e2e_p50=230.0, e2e_p95=287.5,
                    req_s=1.73, tok_s=86.5, hits=221, evictions=349, hit_ratio=0.50,
                )

            cfg2 = dict(cfg, model_path=tmp2)
            hist_path2 = Controller(root2, runner=self._build_hotspot_runner(calls=calls2, metrics_fn=severe_drop_fn)).start(cfg2, opts)
            h2 = read_json(hist_path2)
            self.assertEqual(h2["stop_reason"], "screen_no_gain")
            self.assertEqual(h2["rounds"], [])


class BugA12AndA08ComparisonTests(unittest.TestCase):
    BASE_TXT = "The KV cache keeps frequently accessed prompt prefixes resident so responses remain stable."
    MICRO_TXT = "The KV cache keeps frequently accessed prompt prefixes resident so replies remain stable."
    GARBAGE_TXT = "### 0xff random corrupted tokens !! @@ unrelated gibberish 999999 ###"

    def _build_comparison_fixture(self, root: Path, *, batch_invariant=False, cand_text=None, drift_count=10):
        comp_id = "cmp-fix1-test"
        comp_dir = root / ".comparisons" / comp_id
        comp_dir.mkdir(parents=True)
        members = []
        base_cfg = {
            "model_path": str(root),
            "backend": "vllm",
            "served_name": "tracekv-model",
            "vllm_version": "0.11.2",
            "workload_path": "workloads/smoke.jsonl",
            "policy": "gpu_only",
            "gpu_policy": "gpu_lru",
            "gpu_kv_blocks": 33,
            "cpu_kv_blocks": 0,
            "requests": 100,
            "warmup": 1,
            "concurrency": 1,
            "max_tokens": 32,
            "max_model_len": 512,
            "max_num_seqs": 1,
            "port": 8000,
            "sample_interval_ms": 1000,
            "timeout": 120,
            "startup_timeout": 600,
            "trace_profile": "sampling",
            "seed": 0,
            "batch_invariant": batch_invariant,
            "ebpf": {"probe_set": "full"},
            "slo_ttft_ms": None,
            "slo_e2e_ms": None,
            "slo_tpot_ms": None,
            "monitoring_profile": {},
        }
        for repeat in (1, 2, 3):
            for policy in ("gpu_only", "cpu_lru"):
                rid = f"run-r{repeat}-{policy}"
                run_dir = root / rid
                run_dir.mkdir()
                cfg = dict(base_cfg, policy=policy, cpu_kv_blocks=72 if policy == "cpu_lru" else 0)
                write_json(run_dir / "manifest.json", {
                    "run_id": rid,
                    "comparison_id": comp_id,
                    "optimization_id": comp_id,
                    "status": "completed",
                    "config": cfg,
                    "workload_sha256": "w1",
                    "config.json_sha256": "c1",
                    "tokenizer_config.json_sha256": "t1",
                    "model_weights_digest": "m1",
                    "model_revision": None,
                    "git_commit": "g1",
                    "git_worktree_dirty": False,
                    "sources": {"sched": {"status": "disabled"}},
                })
                for i in range(100):
                    txt = self.BASE_TXT
                    if policy == "cpu_lru" and cand_text is not None and i < drift_count:
                        txt = cand_text
                    append_json(run_dir / "requests.jsonl", {
                        "run_id": rid,
                        "request_id": i,
                        "case_id": f"c-{i % 4}",
                        "success": True,
                        "output_text": txt,
                        "finish_reason": "stop",
                    })
                e2e = 200.0 if policy == "gpu_only" else 160.0
                ttft = 80.0 if policy == "gpu_only" else 65.0
                tok_s = 40.0 if policy == "gpu_only" else 48.0
                write_json(run_dir / "request_summary.json", {
                    "requests": 100,
                    "successful_requests": 100,
                    "failed_requests": 0,
                    "client_ttft_ms_p95": ttft,
                    "client_e2e_ms_p95": e2e,
                    "client_tpot_estimate_ms_p95": 10.0,
                    "successful_output_tokens_per_second": tok_s,
                    "successful_requests_per_second": 5.0,
                    "slo": {"configured": False},
                })
                members.append({
                    "repeat": repeat, "policy": policy, "trace_profile": "sampling",
                    "status": "completed", "run_id": rid, "gpu_policy": "gpu_lru",
                })
        manifest = {
            "comparison_id": comp_id,
            "optimization_id": comp_id,
            "status": "completed",
            "config": {
                "base_config": base_cfg,
                "policies": ["gpu_only", "cpu_lru"],
                "trace_profiles": ["sampling"],
                "repetitions": 3,
                "cpu_kv_blocks": 72,
                "order_seed": 42,
                "effect_threshold_pct": 5,
            },
            "members": members,
        }
        write_json(comp_dir / "manifest.json", manifest)
        return comp_id, comp_dir

    def test_bug_a12_nondeterministic_similarity_tolerance_and_strict_guards(self):
        # 1) batch_invariant=False + FP16 micro drift (90% verbatim, >95% similarity) -> consistent & improved!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, comp_dir = self._build_comparison_fixture(
                root, batch_invariant=False, cand_text=self.MICRO_TXT, drift_count=10,
            )
            summary = summarize_comparison(comp_dir, root)
            cell = summary["cells"]["cpu_lru/sampling"]
            self.assertIs(cell["output_consistency"], True)
            self.assertEqual(cell["output_consistency_rate"], 0.9)
            self.assertGreaterEqual(cell["output_similarity_rate"], 0.95)
            self.assertEqual(cell["comparison_result"], "observed_improvement")

        # 2) batch_invariant=True + SAME micro drift -> strictly rejected as output_mismatch!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, comp_dir = self._build_comparison_fixture(
                root, batch_invariant=True, cand_text=self.MICRO_TXT, drift_count=10,
            )
            summary = summarize_comparison(comp_dir, root)
            cell = summary["cells"]["cpu_lru/sampling"]
            self.assertIs(cell["output_consistency"], False)
            self.assertEqual(cell["comparison_result"], "output_mismatch")

        # 3) batch_invariant=False + 36% garbage drift -> rejected below both consistency thresholds as output_mismatch!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, comp_dir = self._build_comparison_fixture(
                root, batch_invariant=False, cand_text=self.GARBAGE_TXT, drift_count=36,
            )
            summary = summarize_comparison(comp_dir, root)
            cell = summary["cells"]["cpu_lru/sampling"]
            self.assertIs(cell["output_consistency"], False)
            self.assertLess(cell["output_similarity_rate"], 0.92)
            self.assertEqual(cell["comparison_result"], "output_mismatch")

    def test_bug_a08_manual_decisions_persisted_and_aggregated_into_summary_and_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            comp_id, comp_dir = self._build_comparison_fixture(root, batch_invariant=False, cand_text=None)
            summarize_comparison(comp_dir, root)

            jobs = Jobs(root)
            comps = Comparisons(jobs)
            with patch("app.main.jobs", jobs), patch("app.main.comparisons", comps):
                client = TestClient(app)
                # Record manual rollback decision via PUT API
                resp = client.put(
                    f"/api/v1/comparisons/{comp_id}/decisions/sampling",
                    json={"candidate_policy": "cpu_lru", "outcome": "rollback", "reason": "Manual audit rollback"},
                )
                self.assertEqual(resp.status_code, 200, resp.text)

                # Helper loads decision-sampling.json
                loaded = load_manual_decisions(comp_dir)
                self.assertIn("sampling", loaded)
                self.assertEqual(loaded["sampling"]["outcome"], "rollback")
                self.assertEqual(loaded["sampling"]["reason"], "Manual audit rollback")

                # summary.json & decision_record.json synced immediately
                saved_summary = read_json(comp_dir / "summary.json")
                self.assertEqual(saved_summary["manual_decisions"]["sampling"]["outcome"], "rollback")
                saved_rec = read_json(comp_dir / "decision_record.json")
                self.assertEqual(saved_rec["manual_decisions"]["sampling"]["outcome"], "rollback")

                # GET /api/v1/comparisons/{id} returns manual_decisions at top level and in summary
                got = client.get(f"/api/v1/comparisons/{comp_id}")
                self.assertEqual(got.status_code, 200)
                payload = got.json()
                self.assertEqual(payload["manual_decisions"]["sampling"]["reason"], "Manual audit rollback")
                self.assertEqual(payload["summary"]["manual_decisions"]["sampling"]["outcome"], "rollback")

                # Legacy summary.json without manual_decisions still gets hydrated on GET
                legacy_summary = read_json(comp_dir / "summary.json")
                legacy_summary.pop("manual_decisions", None)
                write_json(comp_dir / "summary.json", legacy_summary)
                got_legacy = client.get(f"/api/v1/comparisons/{comp_id}").json()
                self.assertEqual(got_legacy["manual_decisions"]["sampling"]["outcome"], "rollback")
                self.assertEqual(got_legacy["summary"]["manual_decisions"]["sampling"]["outcome"], "rollback")


class BugA02CompilerPrecheckAndLogExtractionTests(unittest.TestCase):
    def test_environment_exposes_c_compiler_fields_and_launch_endpoints_block_batch_invariant_without_cc(self):
        client = TestClient(app)
        with patch("app.main.shutil.which", return_value="/usr/bin/gcc"):
            env_ok = client.get("/api/v1/environment").json()
            self.assertEqual(env_ok["c_compiler"], "/usr/bin/gcc")
            self.assertIs(env_ok["c_compiler_available"], True)

        with patch("app.main.shutil.which", return_value=None):
            env_missing = client.get("/api/v1/environment").json()
            self.assertIsNone(env_missing["c_compiler"])
            self.assertIs(env_missing["c_compiler_available"], False)

            r_run = client.post("/api/v1/runs", json={"batch_invariant": True})
            self.assertEqual(r_run.status_code, 422)
            self.assertIn("C 编译器", r_run.json()["detail"])
            self.assertIn("batch_invariant", r_run.json()["detail"])

            r_cmp = client.post("/api/v1/comparisons", json={"base_config": {"batch_invariant": True}})
            self.assertEqual(r_cmp.status_code, 422)
            self.assertIn("C 编译器", r_cmp.json()["detail"])

            r_opt = client.post("/api/v1/optimizations", json={"config": {"batch_invariant": True}})
            self.assertEqual(r_opt.status_code, 422)
            self.assertIn("C 编译器", r_opt.json()["detail"])

    def test_extract_server_error_summary_pulls_root_cause_from_server_and_launcher_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "server").mkdir()
            (out / "logs").mkdir()
            (out / "server" / "server.log").write_text(
                "INFO starting vLLM\nTraceback (most recent call last):\n"
                "  File \"triton/runtime/build.py\", line 12\n"
                "RuntimeError: Failed to find C compiler. Please specify via CC environment variable.\n",
                encoding="utf-8",
            )
            summary = _extract_server_error_summary(out)
            self.assertIsNotNone(summary)
            self.assertIn("RuntimeError: Failed to find C compiler", summary)

        with tempfile.TemporaryDirectory() as tmp2:
            out2 = Path(tmp2)
            (out2 / "logs").mkdir()
            (out2 / "logs" / "server-launcher.log").write_text(
                "Loading weights...\n"
                "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n",
                encoding="utf-8",
            )
            summary2 = _extract_server_error_summary(out2)
            self.assertIsNotNone(summary2)
            self.assertIn("CUDA out of memory", summary2)


class BugA01LiveCollectionVerifiedTests(unittest.TestCase):
    def _ingest_packet(self, run_dir: Path, **overrides):
        base = {
            "interface_version": "1.0",
            "run_id": run_dir.name,
            "batch_id": "b1",
            "source": "ebpf_sched",
            "collector_id": "systemd-ebpf",
            "scope": "target_threads",
            "target_tids": [101],
            "clock": {"wall_ns": 1_000_000_000, "monotonic_ns": 100},
            "window_start_ns": 100,
            "window_end_ns": 10_000,
            "status": "ok",
            "dropped_events": 0,
            "synthetic": False,
            "events": [
                {
                    "metric": "wakeup_to_run_latency",
                    "timestamp_ns": 200,
                    "tid": 101,
                    "pid": 101,
                    "value": 5000,
                    "unit": "ns",
                }
            ],
        }
        base.update(overrides)
        integrations.accept(run_dir, "ebpf", EbpfBatch.model_validate(base))

    def test_live_collection_verified_true_only_for_clean_real_batches(self):
        # 1) Clean real non-synthetic batch with event_count>0, dropped_events=0, status="ok" -> True
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-live-ok"
            run_dir.mkdir()
            self._ingest_packet(run_dir)
            s = integrations.summarize(run_dir)["sources"]["ebpf"]
            self.assertTrue(s["live_collection_verified"])

        # 2) dropped_events > 0 -> False
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-dropped"
            run_dir.mkdir()
            self._ingest_packet(run_dir, dropped_events=2)
            self.assertFalse(integrations.summarize(run_dir)["sources"]["ebpf"]["live_collection_verified"])

        # 3) dropped_events is None (unknown loss) -> False
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-unknown-loss"
            run_dir.mkdir()
            self._ingest_packet(run_dir, dropped_events=None)
            self.assertFalse(integrations.summarize(run_dir)["sources"]["ebpf"]["live_collection_verified"])

        # 4) Mixed with a synthetic batch -> False
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-synth-mix"
            run_dir.mkdir()
            self._ingest_packet(run_dir, batch_id="b1", synthetic=False)
            self._ingest_packet(run_dir, batch_id="b2", synthetic=True, window_start_ns=20_000, window_end_ns=30_000,
                                events=[{"metric": "wakeup_to_run_latency", "timestamp_ns": 20_500, "tid": 101, "pid": 101, "value": 5000, "unit": "ns"}])
            self.assertFalse(integrations.summarize(run_dir)["sources"]["ebpf"]["live_collection_verified"])

        # 5) Failed/error batch -> False
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-error"
            run_dir.mkdir()
            self._ingest_packet(run_dir, batch_id="b1", status="unavailable", error="bpftrace failed", events=[])
            self.assertFalse(integrations.summarize(run_dir)["sources"]["ebpf"]["live_collection_verified"])

        # 6) Empty run (no batches) -> False
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-empty"
            run_dir.mkdir()
            self.assertFalse(integrations.summarize(run_dir)["sources"]["ebpf"]["live_collection_verified"])


class VerifyFinalMicroFixesTests(unittest.TestCase):
    def test_bug_b02_formal_cache_hit_gain_accepts_e2e_led_improvement(self):
        # Mirrors real Group 3 (opt-d19750dfe7dd4dc3baf9af90e3cbb5b0):
        # 3/3 GPU hits +36.1%, evictions -14.6%, E2E P95 +2.66%, score +0.71%, TTFT ~0%.
        pairs = [
            _make_gpu_pair(
                repeat=i,
                base_ttft_p50=15.0, cand_ttft_p50=15.0,
                base_ttft_p95=16.5, cand_ttft_p95=16.3,
                base_e2e_p50=280.0, cand_e2e_p50=272.5,
                base_e2e_p95=310.0, cand_e2e_p95=301.8,
                base_tok_s=100.0, cand_tok_s=99.6,
                base_req_s=3.5, cand_req_s=3.49,
                base_hits=502, cand_hits=683,
                base_evict=1257, cand_evict=1074,
            )
            for i in (1, 2, 3)
        ]
        outcome, reason, _ = evaluate_pairs(pairs, 5.0, balanced=True)
        self.assertEqual(outcome, "accept")
        self.assertEqual(reason, "composite_passed_with_cache_hit_gain")

    def test_bug_a06_monitor_overview_includes_completed_comparisons(self):
        from app.monitor_data import overview
        comps = [
            {"comparison_id": "cmp-running", "status": "running", "extra": "keep"},
            {"comparison_id": "cmp-done", "status": "completed", "phase": "finished", "extra": "strip"},
        ]
        ov = overview([], comps, [])
        by_id = {c["comparison_id"]: c for c in ov["comparisons"]}
        self.assertIn("cmp-running", by_id)
        self.assertEqual(by_id["cmp-running"].get("extra"), "keep")
        self.assertIn("cmp-done", by_id)
        self.assertEqual(by_id["cmp-done"]["status"], "completed")
        self.assertNotIn("extra", by_id["cmp-done"])


if __name__ == "__main__":
    unittest.main()
