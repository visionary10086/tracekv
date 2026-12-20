"""Regression tests for bugs fixed in the core hot-path audit."""
import importlib.util
import io
import json
import math
import subprocess
import tempfile
import unittest
from evidence_fixtures import repeated_waits
from pathlib import Path
from unittest import mock


class TestEbpfAndCorrelatorRegressions(unittest.TestCase):
    def _clock(self):
        return {"wall_ns": 1_733_011_200_000_000_000, "monotonic_ns": 10_000_000_000}

    def test_stream_batches_preserves_dropped_events_and_splits_out_of_order(self):
        from app import integrations
        from collector.ebpf_uploader import MAX_EVENTS_PER_BATCH, stream_batches_from_jsonl
        from contracts.platform import EbpfBatch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jsonl = root / "events.jsonl"
            ws = 10_000_000_000
            we = ws + 10_000_000
            lines = []
            # 2000 events spanning two timestamps, followed by an out-of-order event at ws
            for i in range(MAX_EVENTS_PER_BATCH):
                ts = ws + (1000 if i < 1000 else 5000)
                lines.append(json.dumps({"metric": "wakeup_to_run_latency", "timestamp_ns": ts, "tid": 7, "value": 1000}))
            # Out-of-order event <= min timestamp in chunk; must split at chunk_max without overlapping
            lines.append(json.dumps({"metric": "wakeup_to_run_latency", "timestamp_ns": ws + 500, "tid": 7, "value": 1000}))
            # Non-dict and missing-key lines must be skipped safely
            lines.extend(["null", "123", "[]", json.dumps({"metric": "wakeup_to_run_latency"})])
            jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")

            run_dir = root / "run-ooo"
            run_dir.mkdir()
            batches = list(stream_batches_from_jsonl(
                jsonl,
                run_id="run-ooo",
                collector_id="c-ooo",
                scope="target_threads",
                clock=self._clock(),
                window_start_ns=ws,
                window_end_ns=we,
                target_tids=[7],
                dropped_events=3,
            ))
            self.assertEqual(len(batches), 2)
            self.assertLessEqual(batches[0]["window_end_ns"], batches[1]["window_start_ns"])
            for batch in batches:
                integrations.accept(run_dir, "ebpf", EbpfBatch.model_validate(batch))
            summary = integrations.summarize(run_dir)
            self.assertEqual(summary["sources"]["ebpf"]["event_count"], MAX_EVENTS_PER_BATCH + 1)
            self.assertEqual(summary["sources"]["ebpf"]["groups"][0]["dropped_events"], 3)

    def test_integrations_invalidates_window_cache_under_coarse_mtime_and_tolerates_corrupt_file(self):
        from app import integrations
        from contracts.platform import EbpfBatch

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-race"
            run_dir.mkdir()
            ws = 10_000_000_000
            p1 = EbpfBatch(
                run_id="run-race", batch_id="b1", collector_id="c1", clock=self._clock(),
                window_start_ns=ws, window_end_ns=ws + 5000, scope="system",
                dropped_events=0, events=[{"metric": "wakeup_to_run_latency", "timestamp_ns": ws + 10, "tid": 1, "value": 100}],
            )
            integrations.accept(run_dir, "ebpf", p1)
            # Simulate a second process writing a batch within the same coarse directory mtime tick
            folder = run_dir / "telemetry" / "ebpf"
            p2 = EbpfBatch(
                run_id="run-race", batch_id="b2", collector_id="c1", clock=self._clock(),
                window_start_ns=ws + 5000, window_end_ns=ws + 10000, scope="system",
                dropped_events=0, events=[{"metric": "wakeup_to_run_latency", "timestamp_ns": ws + 5010, "tid": 1, "value": 100}],
            )
            fake_stat = folder.stat()
            orig_stat = Path.stat
            def frozen_dir_stat(self, *args, **kwargs):
                return fake_stat if self == folder else orig_stat(self, *args, **kwargs)
            # Force directory stat to appear identical while lock token advances
            with mock.patch.object(Path, "stat", frozen_dir_stat):
                integrations.accept(run_dir, "ebpf", p2)
                # Now clear in-memory window insertion to simulate Process A reading stale index with bumped token
                integrations._index(folder)["windows"].clear()
                integrations._index(folder)["version"] = (
                    fake_stat.st_dev, fake_stat.st_ino, fake_stat.st_mtime_ns, fake_stat.st_ctime_ns, "1"
                )
                p_overlap = EbpfBatch(
                    run_id="run-race", batch_id="b3", collector_id="c1", clock=self._clock(),
                    window_start_ns=ws + 6000, window_end_ns=ws + 9000, scope="system",
                    dropped_events=0, events=[{"metric": "wakeup_to_run_latency", "timestamp_ns": ws + 6010, "tid": 1, "value": 100}],
                )
                with self.assertRaises(FileExistsError):
                    integrations.accept(run_dir, "ebpf", p_overlap)
            # Corrupt 0-byte json must not crash summarize or read_batches
            (folder / "zz_corrupt.json").write_text("", encoding="utf-8")
            self.assertEqual(len(integrations.read_batches(run_dir, "ebpf")), 2)
            summary = integrations.summarize(run_dir)
            self.assertEqual(summary["sources"]["ebpf"]["batch_count"], 2)

    def test_quality_and_managed_edge_cases(self):
        from collector import quality, managed
        from collector.ebpf import protocol

        self.assertFalse(quality.comparable([None]))
        self.assertFalse(quality.comparable(["bad"]))
        with self.assertRaises(ValueError):
            quality.reconcile(mock.MagicMock(), "nonexistent_profile")

        buf = io.BytesIO(
            protocol.status_frame("ATTACHING", session="s1", profile="full")
            + protocol.status_frame("DONE", session="s1", exit_code=0)
        )
        self.assertEqual(list(managed._stream_v2(buf, "full", None)), [])

    def test_correlator_handles_corrupt_summary_nan_gauges_and_null_sections(self):
        from collector.correlator import (
            analyze_kv_pcie_transfers,
            correlate_experiment_data,
            diagnose_system_bottlenecks,
            generate_aligned_snapshots,
        )

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "sched_summary.json").write_text("{corrupt", encoding="utf-8")
            (d / "sched_events.jsonl").write_text("null\n123\n", encoding="utf-8")
            (d / "system_samples.jsonl").write_text(
                json.dumps({"timestamp": "2024-12-01T00:00:00Z", "mem_available_mb": float("nan"), "disk_read_bytes_per_s": -5.0}) + "\n",
                encoding="utf-8",
            )
            (d / "gpu_samples.jsonl").write_text(
                json.dumps({"timestamp": "2024-12-01T00:00:00Z", "memory_used_mb": float("inf")}) + "\n",
                encoding="utf-8",
            )
            (d / "kv_samples.jsonl").write_text(
                json.dumps({"timestamp": "2024-12-01T00:00:00Z", "usage_ratio": 1.5, "running_requests": -1}) + "\n",
                encoding="utf-8",
            )
            snaps = generate_aligned_snapshots(
                "r-nan",
                sched_events_path=d / "sched_events.jsonl",
                sched_summary_path=d / "sched_summary.json",
                gpu_samples_path=d / "gpu_samples.jsonl",
                system_samples_path=d / "system_samples.jsonl",
                kv_samples_path=d / "kv_samples.jsonl",
            )
            self.assertEqual(len(snaps), 1)
            self.assertIsNone(snaps[0]["system"]["mem_available_mb"])
            self.assertIsNone(snaps[0]["gpu"]["memory_used_mb"])
            self.assertIsNone(snaps[0]["kv"]["usage_ratio"])
            self.assertIsNone(snaps[0]["kv"]["running_requests"])

            (d / "sched_summary.json").write_text(json.dumps({"kernel_clock_anchor": None}), encoding="utf-8")
            buckets = correlate_experiment_data(
                sched_events_path=d / "sched_events.jsonl",
                sched_summary_path=d / "sched_summary.json",
            )
            self.assertEqual(buckets, [])

            (d / "kv_transfers.jsonl").write_text(
                json.dumps({"status": "completed", "direction": "gpu_to_cpu", "gpu_blocks": None, "elapsed_ms": 1.0}) + "\n",
                encoding="utf-8",
            )
            pcie = analyze_kv_pcie_transfers(d / "kv_transfers.jsonl", d / "gpu_samples.jsonl")
            self.assertEqual(pcie["total_gpu_blocks"], 0)

            diag = diagnose_system_bottlenecks(
                [{"run_id": "r-nan", "sched": None, "system": None, "gpu": None, "synchronization": None}],
                kv_pcie={"pcie_physical": {"bus_saturation_pct": float("nan")}},
            )
            self.assertEqual(diag["primary_bottleneck"], "INSUFFICIENT_DATA")


class TestMonitorDecisionsAndReportRegressions(unittest.TestCase):
    def test_extract_diagnostic_next_action_matches_real_cross_layer_and_bottleneck_names(self):
        from app.decisions import extract_diagnostic_next_action
        from policy.optimization import diagnostic_action

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            analysis_cross = {"diagnosis": {"cross_layer": {"findings": [{"category": "scheduling_contention"}]}}}
            act = extract_diagnostic_next_action(run_dir, analysis_cross)
            self.assertIsNone(act["decision"])
            self.assertIsNone(act["next_action"])

            analysis_bn = {"diagnosis": {"primary_bottleneck": "FUTEX_LOCK_CONTENTION"}}
            act2 = extract_diagnostic_next_action(run_dir, analysis_bn)
            self.assertIsNone(act2["decision"])
            self.assertIsNone(diagnostic_action({"concurrency": 4, "policy": "gpu_only"}, analysis_cross)[0])
            analysis_cross["diagnosis"] = repeated_waits()

            cand, reason, _ = diagnostic_action({"concurrency": 4, "policy": "gpu_only"}, analysis_cross)
            self.assertEqual(cand["concurrency"], 2)
            self.assertEqual(reason, "compare_cpu_contention_lower_concurrency")

    def test_decisions_and_report_handle_partial_legacy_payloads(self):
        from app.decisions import build_optimization_report_view, build_run_report_view
        from tools.report import comparison_report, render

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run-legacy"
            run.mkdir()
            (run / "manifest.json").write_text(json.dumps({
                "run_id": "run-legacy", "status": "completed", "phase": "finished",
                "config": {"policy": "gpu_only", "trace_profile": "ebpf"},
                "sources": {"system": "proc", "sched": {"status": "ok", "quality": {"status": "degraded"}}},
            }), encoding="utf-8")
            (run / "telemetry_summary.json").write_text(json.dumps({"sources": None}), encoding="utf-8")
            view = build_run_report_view(run)
            self.assertIsNotNone(view)

            opt_dir = root / ".optimizations" / "opt-partial"
            opt_dir.mkdir(parents=True)
            (opt_dir / "history.json").write_text(json.dumps({
                "optimization_id": "opt-partial", "status": "completed",
                "best_config": {"policy": "gpu_only"}, "runs": [],
                "rounds": [{"round": 1, "outcome": "accept", "evaluated": True,
                            "selection": {"selected": {"id": "cpu_lfu"}}}],
            }), encoding="utf-8")
            opt_view = build_optimization_report_view(root, "opt-partial")
            self.assertIsNotNone(opt_view)
            self.assertIn("cpu_lfu", opt_view["loop_stages"]["strategy"]["note"])

            cmp_dir = root / "cmp-null"
            cmp_dir.mkdir()
            comparison_report(
                cmp_dir,
                {"comparison_id": "cmp-null", "status": "completed", "config": {}, "members": []},
                {"cells": {"gpu_only/sampling": {"descriptive_statistics": {"client_e2e_ms_p95": None}}}},
            )
            self.assertTrue((cmp_dir / "report.html").is_file())

            bad_dir = root / "bad-manifest"
            bad_dir.mkdir()
            (bad_dir / "manifest.json").write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                render(bad_dir)

    def test_analyze_handles_zero_interval_bad_timestamps_and_partial_snapshots(self):
        from tools.run_experiment import analyze, stop_server

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run-edge"
            out.mkdir()
            (out / "manifest.json").write_text(json.dumps({
                "run_id": "run-edge", "status": "completed", "phase": "finished",
                "config": {"policy": "gpu_only", "sample_interval_ms": 0, "requests": 1},
                "measurement_started_at_utc": "2024-12-01T00:00:00Z",
                "measurement_finished_at_utc": "2024-12-01T00:00:02Z",
                "measurement_seconds": 2.0,
                "sources": {},
            }), encoding="utf-8")
            (out / "snapshots.jsonl").write_text(
                json.dumps({"timestamp": "not-a-date"}) + "\n"
                + json.dumps({"run_id": "run-edge", "timestamp": "2024-12-01T00:00:01Z"}) + "\n",
                encoding="utf-8",
            )
            (out / "requests.jsonl").write_text(
                json.dumps({"run_id": "run-edge", "request_id": "r1", "success": True,
                            "started_at_utc": "bad-ts", "finished_at_utc": "bad-ts",
                            "ttft_ms": 10.0, "e2e_ms": 20.0, "completion_tokens": 4}) + "\n",
                encoding="utf-8",
            )
            analysis = analyze(out)
            self.assertEqual(analysis["run_id"], "run-edge")

        fake_proc = mock.MagicMock()
        fake_proc.pid = 99999999
        fake_proc.wait.side_effect = subprocess.TimeoutExpired(cmd="vllm", timeout=5)
        with mock.patch("tools.run_experiment.os.killpg", side_effect=ProcessLookupError):
            stop_server(fake_proc)  # must not raise


class TestOptimizerOffloadAndLifecycleRegressions(unittest.TestCase):
    def test_nan_metrics_never_accepted_and_relative_delta_safe(self):
        from app.optimization import _relative_delta
        from policy.optimization import evaluate_pairs, evaluate_quick_pair

        def _snap(ttft, tok, floor=None):
            s = {
                "identities": {"git_worktree_dirty": False, "model": "m"},
                "config": {"policy": "cpu_lru", "gpu_policy": "gpu_lru", "requests": 100,
                           "model_path": "m", "workload_path": "w"},
                "output_digest": "abc", "output_count": 100,
                "output_completeness": {"total":100, "successful":100, "all_complete":True},
                "host_available_mb_min": 8000.0,
                "request_summary": {
                    "successful_requests": 100, "failed_requests": 0,
                    "client_ttft_ms_p95": ttft,
                    "successful_output_tokens_per_second": tok,
                    "slo": {"configured": False},
                },
            }
            if floor is not None:
                s["host_memory_floor_mb"] = floor
            return s

        pairs_nan = [{"baseline": _snap(100.0, 50.0), "candidate": _snap(float("nan"), 60.0)} for _ in range(3)]
        dec, reason, _ = evaluate_pairs(pairs_nan, 5.0)
        self.assertEqual(dec, "inconclusive")
        self.assertEqual(reason, "ttft_unavailable")

        qpairs_nan = [{"repeat": 1, "baseline": _snap(100.0, 50.0, 1024), "candidate": _snap(50.0, float("nan"), 1024)}]
        qdec, qreason, _ = evaluate_quick_pair(qpairs_nan, 5.0)
        self.assertEqual(qdec, "inconclusive")
        self.assertEqual(qreason, "key_metrics_unavailable")

        delta = _relative_delta(
            {"client_ttft_ms_p95": float("nan"), "successful_output_tokens_per_second": float("inf")},
            [{"request_summary": {"client_ttft_ms_p95": 10.0, "successful_output_tokens_per_second": 20.0}}],
        )
        self.assertIsNone(delta["ttft_p95_gain_pct"])
        self.assertIsNone(delta["throughput_gain_pct"])

    def test_controller_compute_remaining_without_initial_and_check_baseline_atomic(self):
        from app.optimization import Controller, Options, StopTask, _terminate_run_proc

        with tempfile.TemporaryDirectory() as tmp:
            ctrl = Controller(Path(tmp))
            ctrl.options = Options(max_rounds=2, budgets=[32], policies=["cpu_lru"])
            ctrl.state = {
                "best_config": {"policy": "gpu_only", "gpu_policy": "gpu_lru", "cpu_kv_blocks": 0, "concurrency": 1},
                "rounds": [],
            }
            rem = ctrl._compute_remaining_candidates()
            self.assertTrue(len(rem) >= 1)

            # _check_baseline_output must not mutate diagnostics/best_config if rebuild is paused
            ctrl.state["initial"] = {
                "run_id": "r0",
                "config": {"policy": "gpu_only", "gpu_policy": "gpu_lru", "cpu_kv_blocks": 0,
                           "model_path": "/m", "workload_path": "workloads/smoke.jsonl",
                           "requests": 1, "max_tokens": 8},
                "output_completeness": {"all_complete": False, "all_truncated": True, "total": 1, "unclosed_think": 1},
            }
            ctrl.state["diagnostics"] = []
            with mock.patch("app.optimization._can_disable_thinking", return_value=True), \
                 mock.patch("app.optimization.validate_config", side_effect=lambda c: c), \
                 mock.patch.object(ctrl, "measure", side_effect=StopTask("paused", "user_paused")):
                with self.assertRaises(StopTask):
                    ctrl._check_baseline_output()
            self.assertEqual(ctrl.state["diagnostics"], [])
            self.assertNotIn("discarded_initial", ctrl.state)
            self.assertFalse(ctrl.state["best_config"].get("disable_thinking"))

            with mock.patch("app.optimization._can_disable_thinking", return_value=True), \
                 mock.patch("app.optimization.validate_config", side_effect=lambda c: c), \
                 mock.patch.object(ctrl, "measure", return_value=dict(ctrl.state["initial"], run_id="r1")), \
                 mock.patch.object(ctrl, "save"):
                with self.assertRaises(StopTask):
                    ctrl._check_baseline_output()
            self.assertEqual(ctrl.state["initial"]["run_id"], "r0")
            self.assertFalse(ctrl.state["best_config"].get("disable_thinking"))

            # _terminate_run_proc must still kill proc even if manifest.json is non-dict JSON
            bad_out = Path(tmp) / "bad-run"
            bad_out.mkdir()
            (bad_out / "manifest.json").write_text("null", encoding="utf-8")
            fake_proc = mock.MagicMock()
            fake_proc.pid = None
            fake_proc.poll.return_value = None
            _terminate_run_proc(fake_proc, bad_out, timeout=0.0)
            fake_proc.kill.assert_called_once()

    def test_runtime_window_advice_and_live_cache_corrupt_json_guards(self):
        from app.runtime import alive
        from app.window_advice import analyze_window
        from policy.window_advice import request_reuse
        from tools.live_cache import _kill_recorded_server

        self.assertFalse(alive("not-a-dict"))
        self.assertFalse(alive(123))

        reuse = request_reuse([{"success": True, "case_id": "c1"}, {"success": True, "case_id": "c2", "started_at_utc": "bad"}], 0, 10)
        self.assertEqual(reuse["requests"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run-bad"
            run.mkdir()
            (run / "manifest.json").write_text("null", encoding="utf-8")
            self.assertFalse(_kill_recorded_server(run))

            jobs = mock.MagicMock()
            jobs.resolve.return_value = run
            req = mock.MagicMock(run_id="run-bad", window_seconds=10, candidate_cpu_kv_blocks=32)
            with self.assertRaises(ValueError):
                analyze_window(jobs, None, req)

    @unittest.skipUnless(importlib.util.find_spec("vllm"), "Native manager tests require the pinned vLLM environment")
    def test_offload_manager_rollback_without_deepcopy_for_clock_sieve_random(self):
        from tools.tracekv_offload import PolicyOffloadingManager
        from vllm.v1.kv_offload.backends.cpu import CPUBackend

        for algo in ("clock", "sieve", "random"):
            backend = CPUBackend(block_size=16, num_blocks=3)
            mgr = PolicyOffloadingManager(backend, algo, enable_events=True, seed=42)
            mgr.prepare_store([b"A", b"B", b"C"])
            mgr.complete_store([b"A", b"B", b"C"])
            mgr.prepare_load([b"A", b"B"])
            mgr.complete_load([b"A", b"B"])
            hand_before = mgr.replacement.hand
            visited_before = {k: e.visited for k, e in mgr.replacement.entries.items()}
            rng_before = mgr.replacement.rng.getstate()
            with mock.patch.object(backend, "get_load_store_spec", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    mgr.prepare_store([b"D"])
            self.assertEqual(mgr.replacement.hand, hand_before)
            self.assertEqual({k: e.visited for k, e in mgr.replacement.entries.items()}, visited_before)
            self.assertEqual(mgr.replacement.rng.getstate(), rng_before)
            self.assertEqual(mgr.lookup([b"A", b"B"]), 2)


if __name__ == "__main__":
    unittest.main()
