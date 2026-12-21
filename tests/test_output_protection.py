"""Offline tests for WP-3: model output protection, resident live GPU switching,
offline trace replay prescreening, conservative/active_explore dual modes, and comparison_summary."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from app.optimization import Controller, Options, _assert_inference_params_unchanged
from app.provenance import read_json
from app.timeline import stamp
from policy.monitoring import evaluate as evaluate_monitoring
from tools.optimize import arguments as optimize_cli_arguments
from tools.run_experiment import append_json, validate_config, write_json


def _write_fixture_run(
    out: Path,
    *,
    usage_ratio: float = 0.39,
    samples_count: int = 11,
    host_mb: float = 7000.0,
    prefix_fn=None,
    prompt_tokens: int | None = None,
    ttft_fn=None,
    tok_fn=None,
    output_text_fn=None,
    finish_reason_fn=None,
    evicted_blocks: int = 12,
    reused_server: bool = False,
    skip_snapshots: bool = False,
):
    manifest = read_json(out / "manifest.json")
    cfg = manifest["config"]
    n = cfg["requests"]
    manifest.update(
        status="completed",
        git_worktree_dirty=False,
        measurement_started_at_utc=stamp(1000),
        measurement_finished_at_utc=stamp(1010),
        reused_server=reused_server,
    )
    for k in (
        "git_commit",
        "workload_sha256",
        "model_weights_digest",
        "config.json_sha256",
        "tokenizer_config.json_sha256",
    ):
        manifest[k] = "fixture"
    write_json(out / "manifest.json", manifest)

    samples = []
    if not skip_snapshots:
        for i in range(samples_count):
            # Place snapshots near the end of [1000, 1010] so analyze_window sees contiguous tail samples.
            ts = 1010 - (samples_count - 1 - i)
            row = dict(
                run_id=out.name,
                timestamp=stamp(ts),
                sources=dict(kv="vllm", system="proc"),
                kv=dict(
                    usage_ratio=usage_ratio,
                    counters=dict(
                        prefix_cache_queries_total=i * 200,
                        prefix_cache_hits_total=i * 100,
                    ),
                ),
                system=dict(mem_available_mb=host_mb),
            )
            samples.append(row)
            append_json(out / "snapshots.jsonl", row)

    for i in range(n):
        pfx = prefix_fn(i, cfg) if prefix_fn else f"unique-{i}"
        out_text = output_text_fn(i, cfg) if output_text_fn else "ok"
        finish = finish_reason_fn(i, cfg) if finish_reason_fn else "stop"
        req_row = dict(
            run_id=out.name,
            request_id=i,
            case_id=pfx,
            input_prefix_sha256=pfx,
            started_at_utc=stamp(1000 + i * (9.0 / max(1, n))),
            output_text=out_text,
            finish_reason=finish,
            ttft_ms=float(ttft_fn(cfg)) if ttft_fn else 100.0,
            success=True,
        )
        if prompt_tokens is not None:
            req_row["prompt_tokens"] = prompt_tokens
        append_json(out / "requests.jsonl", req_row)

    ttft = float(ttft_fn(cfg)) if ttft_fn else 100.0
    tok_s = float(tok_fn(cfg)) if tok_fn else 40.0
    write_json(
        out / "request_summary.json",
        dict(
            successful_requests=n,
            failed_requests=0,
            client_ttft_ms_p95=ttft,
            client_e2e_ms_p95=ttft * 2.0,
            successful_requests_per_second=5.0,
            successful_output_tokens_per_second=tok_s,
            slo={"configured": False},
        ),
    )
    write_json(
        out / "analysis.json",
        dict(
            diagnosis={},
            kv_monitoring=evaluate_monitoring(manifest, samples, [], [], []),
            gpu_cache=dict(gpu_policy=cfg["gpu_policy"], evicted_blocks=evicted_blocks),
        ),
    )


class OutputProtectionAndDualModeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base_cfg = dict(
            model_path=tmp.name,
            requests=100,
            sample_interval_ms=1000,
            max_tokens=16,
            max_model_len=512,
            gpu_kv_blocks=33,
            policy="gpu_only",
            gpu_policy="gpu_lru",
        )

    def test_options_defaults_and_cli_flags(self):
        default_opt = Options()
        self.assertEqual(default_opt.auto_token_limit, 0)
        self.assertEqual(default_opt.decision_mode, "active_explore")
        self.assertTrue(default_opt.use_offline_replay)

        derived_cons = Options(explore_candidates=False)
        self.assertEqual(derived_cons.decision_mode, "conservative")

        explicit_cons = Options(decision_mode="conservative")
        self.assertEqual(explicit_cons.decision_mode, "conservative")
        self.assertFalse(explicit_cons.explore_candidates)

        live_multi = Options(strategy="adaptive_multi", live=True)
        self.assertEqual(live_multi.gpu_policies, ["gpu_lru", "gpu_lfu", "gpu_clock", "gpu_slru"])

        live_gpu_only = Options(strategy="adaptive_multi", live=True, gpu_policies=["gpu_lru", "gpu_lfu"])
        self.assertEqual(live_gpu_only.gpu_policies, ["gpu_lru", "gpu_lfu"])
        self.assertEqual(live_gpu_only.policies, [])

        with self.assertRaises(ValueError):
            Options(strategy="adaptive_lru", gpu_policies=["gpu_lfu"])

        parser = argparse.ArgumentParser()
        optimize_cli_arguments(parser)
        parsed = parser.parse_args(["--config", "dummy.json"])
        self.assertEqual(parsed.auto_token_limit, 0)
        self.assertIsNone(parsed.decision_mode)
        self.assertFalse(parsed.no_offline_replay)

        parsed2 = parser.parse_args(["--config", "dummy.json", "--decision-mode", "conservative", "--no-offline-replay"])
        self.assertEqual(parsed2.decision_mode, "conservative")
        self.assertTrue(parsed2.no_offline_replay)

    def test_baseline_truncation_and_unclosed_think_never_mutates_config(self):
        for case_name, text, finish in (
            ("truncated", "partial output", "length"),
            ("unclosed_think", "<think>reasoning never closed", "length"),
        ):
            with self.subTest(case=case_name):
                seen_cfgs = []

                def runner(out: Path):
                    cfg = read_json(out / "manifest.json")["config"]
                    seen_cfgs.append(cfg)
                    _write_fixture_run(
                        out,
                        output_text_fn=lambda i, _c: text if i == 0 else "ok",
                        finish_reason_fn=lambda i, _c: finish if i == 0 else "stop",
                    )

                opts = Options(
                    strategy="adaptive_multi",
                    gpu_policies=["gpu_lru", "gpu_lfu"],
                    policies=[],
                    auto_token_limit=128,
                    max_rounds=2,
                )
                hist_path = Controller(self.root, runner=runner).start(self.base_cfg, opts)
                state = read_json(hist_path)

                self.assertEqual(len(seen_cfgs), 1)
                self.assertEqual(state["stop_reason"], "output_incomplete_or_truncated")
                self.assertEqual(state["rounds"], [])
                self.assertFalse(state["initial"]["config"].get("disable_thinking", False))
                self.assertEqual(state["initial"]["config"]["max_tokens"], 16)
                self.assertFalse(state["best_config"].get("disable_thinking", False))
                self.assertEqual(state["best_config"]["max_tokens"], 16)
                self.assertNotIn("discarded_initial", state)
                self.assertNotIn("baseline_retries", state)
                self.assertFalse(any(r.get("role") == "initial_rebuilt" for r in state["runs"]))

                diag = next(d for d in state["diagnostics"] if d["kind"] == "output_protection_blocked")
                self.assertFalse(diag["mutated"])
                self.assertEqual(diag["source_run_id"], state["initial"]["run_id"])
                self.assertTrue(diag["recommended_user_actions"])
                self.assertIn("max_tokens", diag["note"])

    def test_low_reuse_never_switches_workload_to_pressure_probe(self):
        seen_workloads = []

        def runner(out: Path):
            cfg = read_json(out / "manifest.json")["config"]
            seen_workloads.append(cfg["workload_path"])
            _write_fixture_run(out, usage_ratio=0.25, samples_count=11)

        opts = Options(
            strategy="adaptive_multi",
            decision_mode="conservative",
            gpu_policies=["gpu_lru", "gpu_lfu", "gpu_clock"],
            policies=[],
            screen_candidates=0,
            max_rounds=2,
        )
        hist_path = Controller(self.root, runner=runner).start(self.base_cfg, opts)
        state = read_json(hist_path)

        self.assertEqual(state["rounds"], [])
        self.assertEqual(state["stop_reason"], "no_supported_candidate")
        self.assertEqual(len(seen_workloads), 1)
        self.assertNotIn("kv-reuse-pressure.jsonl", seen_workloads[0])
        self.assertFalse(any(d.get("kind") == "pressure_probe" for d in state["diagnostics"]))

    def test_assert_inference_params_unchanged_blocks_mutations(self):
        base = validate_config(self.base_cfg)
        # Allowed cache/resource changes pass.
        _assert_inference_params_unchanged(base, dict(base, gpu_policy="gpu_lfu", policy="cpu_lru", cpu_kv_blocks=72, concurrency=2))

        mutations = [
            {"model_path": "/other/model"},
            {"workload_path": "workloads/kv-reuse-pressure.jsonl"},
            {"max_tokens": 64},
            {"disable_thinking": True},
            {"seed": 99},
            {"max_model_len": 1024},
            {"served_name": "other-served"},
            {"batch_invariant": True},
            {"temperature": 0.7},
            {"top_p": 0.9},
        ]
        for patch_fields in mutations:
            with self.subTest(patch=patch_fields):
                with self.assertRaisesRegex(ValueError, "Inference parameters are immutable during optimization"):
                    _assert_inference_params_unchanged(base, dict(base, **patch_fields))

        # Verify both _build_round_step() and measure() enforce the guard.
        ctrl = Controller(self.root)
        ctrl.path = self.root / ".optimizations" / "opt-guard" / "history.json"
        ctrl.started = 0.0
        ctrl.previous = 0.0
        ctrl.options = Options(strategy="adaptive_multi", gpu_policies=["gpu_lru", "gpu_lfu"], policies=[])
        ctrl.state = {
            "optimization_id": "opt-guard",
            "best_config": base,
            "initial": {"run_id": "run-0", "config": base},
            "rounds": [],
            "runs": [],
            "elapsed_seconds": 0,
        }
        with self.assertRaisesRegex(ValueError, "Inference parameters are immutable during optimization"):
            ctrl._build_round_step(
                {"run_id": "run-0"}, base, {"max_tokens": 64}, "bad_mutation", False
            )
        with self.assertRaisesRegex(ValueError, "Inference parameters are immutable during optimization"):
            ctrl.measure(dict(base, disable_thinking=True), "candidate", 1, 1)

    def test_live_gpu_only_multi_gpu_policies_screens_compares_and_never_calls_cpu_switch(self):
        calls = []

        def fake_live_measure(out: Path, check):
            cfg = read_json(out / "manifest.json")["config"]
            reused = len(calls) > 0
            calls.append((cfg["policy"], cfg["gpu_policy"], cfg["requests"], reused))
            _write_fixture_run(
                out,
                usage_ratio=0.39,
                samples_count=11,
                ttft_fn=lambda c: {"gpu_lru": 100.0, "gpu_clock": 92.0, "gpu_lfu": 78.0}[c["gpu_policy"]],
                tok_fn=lambda c: {"gpu_lru": 40.0, "gpu_clock": 41.0, "gpu_lfu": 45.0}[c["gpu_policy"]],
                reused_server=reused,
            )
            return {"policy": cfg["policy"], "gpu_policy": cfg["gpu_policy"], "reused": reused}

        with patch("tools.live_cache.LiveSession") as session_cls, \
                patch("tools.live_cache.switch_gpu", return_value={"gpu_policy": "gpu_lfu", "cache_reset": False}) as mock_switch_gpu, \
                patch("tools.live_cache.switch", side_effect=AssertionError("CPU switch must not be called on gpu_only")) as mock_switch_cpu:
            session_cls.return_value.measure.side_effect = fake_live_measure
            session_cls.return_value.gpu_socket = "/tmp/fake-gpu-policy.sock"
            session_cls.return_value.path = "/tmp/fake-cpu-policy.sock"

            opts = Options(
                strategy="adaptive_multi",
                live=True,
                decision_mode="active_explore",
                gpu_policies=["gpu_lru", "gpu_clock", "gpu_lfu"],
                policies=[],
                screen_candidates=2,
                max_rounds=1,
                max_runs=11,
            )
            hist_path = Controller(self.root).start(self.base_cfg, opts)
            state = read_json(hist_path)

            mock_switch_cpu.assert_not_called()
            self.assertGreaterEqual(mock_switch_gpu.call_count, 1)
            mock_switch_gpu.assert_called_with("/tmp/fake-gpu-policy.sock", "gpu_lfu", reset_cache=False)

        # Screening + formal paired trials ran in live=True mode under gpu_only!
        self.assertEqual(len(state["screens"]), 1)
        self.assertEqual(len(state["rounds"]), 1)
        self.assertEqual(state["rounds"][0]["outcome"], "accept")
        self.assertEqual(state["best_config"]["policy"], "gpu_only")
        self.assertEqual(state["best_config"]["gpu_policy"], "gpu_lfu")
        # 1 initial + 4 screen runs (30 reqs each) + 6 formal runs (100 reqs each) = 11 runs, 10 reused
        self.assertEqual(len(calls), 11)
        self.assertEqual(state["comparison_summary"]["reused_server_runs"], 10)
        self.assertEqual(state["comparison_summary"]["evaluated_rounds"], 1)
        self.assertEqual(state["comparison_summary"]["valid_comparisons"], 1)
        self.assertEqual(state["comparison_summary"]["accepted_rounds"], 1)

    def test_active_explore_low_pressure_short_window_explores_gpu_policies_from_gpu_clock(self):
        # Test both: (a) 2 snapshots (<3 -> INSUFFICIENT_DATA), (b) 0 snapshots (WindowUnavailable).
        for mode_label, samples_count, skip_snaps in (("two_samples", 2, False), ("no_snapshots", 0, True)):
            with self.subTest(window_case=mode_label):
                def runner(out: Path):
                    _write_fixture_run(
                        out,
                        usage_ratio=0.39,
                        samples_count=samples_count,
                        skip_snapshots=skip_snaps,
                        host_mb=1500.0,  # Low host memory: must NOT force CPU offload, MUST allow gpu_only GPU policies!
                        ttft_fn=lambda c: {"gpu_clock": 100.0, "gpu_lru": 82.0, "gpu_lfu": 75.0, "gpu_slru": 95.0}[c["gpu_policy"]],
                        tok_fn=lambda c: {"gpu_clock": 40.0, "gpu_lru": 42.0, "gpu_lfu": 44.0, "gpu_slru": 40.0}[c["gpu_policy"]],
                    )

                short_cfg = dict(self.base_cfg, requests=6, policy="gpu_only", gpu_policy="gpu_clock")
                opts = Options(
                    strategy="adaptive_multi",
                    quick_explore=True,
                    decision_mode="active_explore",
                    gpu_policies=["gpu_lru", "gpu_lfu", "gpu_clock", "gpu_slru"],
                    policies=["cpu_lru"],
                    budgets=[72],
                    max_rounds=2,
                )
                hist_path = Controller(self.root, runner=runner).start(short_cfg, opts)
                state = read_json(hist_path)

                self.assertEqual(state["decision_mode"], "active_explore")
                self.assertEqual(len(state["rounds"]), 2)
                tested_gpus = [r["candidate_config"]["gpu_policy"] for r in state["rounds"]]
                self.assertEqual(tested_gpus, ["gpu_lru", "gpu_lfu"])
                # Low host memory guard ensured cpu_lru was never scheduled.
                self.assertTrue(all(r["candidate_config"]["policy"] == "gpu_only" for r in state["rounds"]))
                self.assertEqual(state["provisional_config"]["gpu_policy"], "gpu_lfu")
                self.assertEqual(state["comparison_summary"]["evaluated_rounds"], 2)
                self.assertEqual(state["comparison_summary"]["valid_comparisons"], 2)
                self.assertEqual(state["comparison_summary"]["accepted_rounds"], 2)

    def test_conservative_mode_does_not_blindly_explore_without_rules_or_positive_replay(self):
        def runner(out: Path):
            _write_fixture_run(out, usage_ratio=0.39, samples_count=11)

        short_cfg = dict(self.base_cfg, requests=6, policy="gpu_only", gpu_policy="gpu_clock")
        opts = Options(
            strategy="adaptive_multi",
            quick_explore=True,
            decision_mode="conservative",
            gpu_policies=["gpu_lru", "gpu_lfu", "gpu_clock", "gpu_slru"],
            policies=[],
            max_rounds=2,
        )
        hist_path = Controller(self.root, runner=runner).start(short_cfg, opts)
        state = read_json(hist_path)

        self.assertEqual(state["decision_mode"], "conservative")
        self.assertEqual(state["rounds"], [])
        self.assertEqual(state["stop_reason"], "no_supported_candidate")
        self.assertEqual(state["comparison_summary"]["evaluated_rounds"], 0)
        self.assertEqual(state["comparison_summary"]["valid_comparisons"], 0)

    def test_offline_replay_ranks_candidates_and_populates_history_and_comparison_summary(self):
        # Hotspot + scan pattern at small GPU capacity (gpu_kv_blocks=6 -> capacity=5):
        # 3 hot prefixes warmed up, interleaved with 5 unique scan prefixes so LFU & SLRU strictly beat LRU.
        trace_prefixes = []
        hot = ["H0", "H1", "H2"]
        for _ in range(3):
            trace_prefixes.extend(hot)
        scan_id = 0
        for _ in range(8):
            for _ in range(5):
                trace_prefixes.append(f"S{scan_id}")
                scan_id += 1
            trace_prefixes.extend(hot)

        run_seq = {"n": 0}

        def runner(out: Path):
            run_seq["n"] += 1
            # Round 1 (runs 2 & 3) observes 0 GPU evictions -> rollback(no_gpu_eviction_observed) -> NOT a valid comparison!
            # Round 2 (runs 4 & 5) observes real GPU evictions and passes -> valid comparison!
            evicted = 0 if run_seq["n"] <= 3 else 18
            _write_fixture_run(
                out,
                usage_ratio=0.35,  # Low GPU usage: window rules do NOT trigger; replay must drive selection!
                samples_count=11,
                prefix_fn=lambda i, _c: trace_prefixes[i % len(trace_prefixes)],
                ttft_fn=lambda c: {"gpu_lru": 100.0, "gpu_lfu": 80.0, "gpu_slru": 78.0, "gpu_clock": 98.0}[c["gpu_policy"]],
                tok_fn=lambda c: {"gpu_lru": 40.0, "gpu_lfu": 42.0, "gpu_slru": 45.0, "gpu_clock": 40.0}[c["gpu_policy"]],
                evicted_blocks=evicted,
            )

        cfg = dict(self.base_cfg, requests=len(trace_prefixes), gpu_kv_blocks=6, gpu_policy="gpu_lru")
        opts = Options(
            strategy="adaptive_multi",
            quick_explore=True,
            decision_mode="conservative",  # Even in conservative mode, positive replay delta drives prescreening!
            use_offline_replay=True,
            gpu_policies=["gpu_lru", "gpu_clock", "gpu_slru", "gpu_lfu"],
            policies=[],
            max_rounds=2,
        )
        hist_path = Controller(self.root, runner=runner).start(cfg, opts)
        state = read_json(hist_path)

        # Replay results persisted and deduplicated by source_run_id
        self.assertTrue(state["offline_replays"])
        source_ids = [item["source_run_id"] for item in state["offline_replays"]]
        self.assertEqual(len(source_ids), len(set(source_ids)))
        first_replay = state["offline_replays"][0]
        self.assertEqual(first_replay["status"], "ok")
        self.assertIn("gpu_lfu", first_replay["recommended_gpu"])
        self.assertIn("gpu_slru", first_replay["recommended_gpu"])

        # Candidate order followed replay hit_rate_delta_vs_incumbent (gpu_lfu and gpu_slru before gpu_clock)
        self.assertEqual(len(state["rounds"]), 2)
        r1, r2 = state["rounds"]
        self.assertEqual(r1["candidate_reason"], "REPLAY_PRESCREEN")
        self.assertEqual(r2["candidate_reason"], "REPLAY_PRESCREEN")
        self.assertEqual(r1["reason"], "no_gpu_eviction_observed")
        self.assertEqual(r2["outcome"], "provisional_accept")
        self.assertIn(r1["candidate_config"]["gpu_policy"], ("gpu_lfu", "gpu_slru"))
        self.assertIn(r2["candidate_config"]["gpu_policy"], ("gpu_lfu", "gpu_slru"))
        self.assertNotEqual(r1["candidate_config"]["gpu_policy"], r2["candidate_config"]["gpu_policy"])
        self.assertIn("offline_replay", r1)
        self.assertIn("offline_replay", r1["selection"])

        # comparison_summary distinguishes evaluated_rounds (2) from valid_comparisons (1, excluding no_gpu_eviction_observed)
        summary = state["comparison_summary"]
        self.assertEqual(summary["evaluated_rounds"], 2)
        self.assertEqual(summary["valid_comparisons"], 1)
        self.assertEqual(summary["accepted_rounds"], 1)
        self.assertEqual(summary["rollback_rounds"], 1)
        self.assertEqual(summary["inconclusive_rounds"], 0)
        self.assertEqual(summary["reused_server_runs"], 0)


if __name__ == "__main__":
    unittest.main()
