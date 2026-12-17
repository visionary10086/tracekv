import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import report as report_mod
from tools import run_experiment


def _minimal_manifest(run_id="run-test", *, trace_profile="sampling", sample_interval_ms=1000):
    return {
        "run_id": run_id,
        "status": "completed",
        "config": {
            "policy": "gpu_only",
            "gpu_policy": "gpu_lru",
            "requests": 1,
            "gpu_kv_blocks": 64,
            "cpu_kv_blocks": 0,
            "sample_interval_ms": sample_interval_ms,
            "trace_profile": trace_profile,
        },
        "measurement_started_at_utc": "2026-12-14T00:00:00Z",
        "measurement_finished_at_utc": "2026-12-14T00:00:01Z",
        "measurement_seconds": 1.0,
        "sources": {"system": "proc", "gpu": "nvidia-smi", "kv": "vllm"},
    }


def _minimal_snapshot(ts="2026-12-14T00:00:00.500000Z"):
    return {
        "schema_version": "0.1",
        "timestamp": ts,
        "window_ms": 1000,
        "system": {
            "mem_available_mb": 8192.0,
            "disk_read_p95_ms": 1.2,
            "disk_read_bytes_per_s": 0.0,
        },
        "gpu": {"memory_used_mb": 1024.0},
        "kv": {"usage_ratio": 0.2, "prefix_hit_ratio": 0.5, "running_requests": 1},
        "sources": {"system": "proc", "gpu": "nvidia-smi", "kv": "vllm"},
    }


def _minimal_request(req_id="req-1"):
    return {
        "request_id": req_id,
        "success": True,
        "status_code": 200,
        "started_at_utc": "2026-12-14T00:00:00.100000Z",
        "finished_at_utc": "2026-12-14T00:00:00.800000Z",
        "ttft_ms": 25.0,
        "e2e_ms": 120.0,
        "completion_tokens": 16,
    }


class TestBatch4AnalysisAndReportResilience(unittest.TestCase):
    def test_p1_15_truncated_jsonl_tolerance_in_analyze(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run-truncated-jsonl"
            out.mkdir()
            (out / "manifest.json").write_text(json.dumps(_minimal_manifest(out.name)), encoding="utf-8")
            (out / "requests.jsonl").write_text(
                json.dumps(_minimal_request()) + '\n{"request_id": "req-cut", "ok": tru\n',
                encoding="utf-8",
            )
            (out / "snapshots.jsonl").write_text(
                json.dumps(_minimal_snapshot()) + '\n{"timestamp": "2026-12-14T00:00:00.9Z"\n',
                encoding="utf-8",
            )

            analysis = run_experiment.analyze(out)

            self.assertEqual(analysis["summary"]["requests"], 1)
            self.assertTrue((out / "summary.json").is_file())
            self.assertTrue((out / "report.md").is_file())
            self.assertTrue((out / "report.html").is_file())
            joined_limits = "\n".join(analysis["limitations"])
            self.assertIn("requests.jsonl", joined_limits)
            self.assertIn("snapshots.jsonl", joined_limits)

    def test_p1_16_incomplete_analysis_and_failed_request_ttft_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run-incomplete"
            out.mkdir()
            manifest = {"run_id": out.name, "status": "failed", "config": {"policy": "gpu_only"}}
            analysis = {
                "summary": {"requests": 2, "successful_requests": 0},
                "diagnosis": {
                    "cross_layer": {
                        "status": "observed",
                        "missing": [],
                        "aligned_windows": 1,
                        "findings": [
                            {
                                "window_start_utc": "2026-12-14T00:00:00Z",
                                "window_end_utc": "2026-12-14T00:00:01Z",
                                "evidence": {
                                    "kernel": [{"tid": 42, "metric": "wakeup_to_run_latency", "value_ms": 12.34}],
                                    "cache": [{"metric": "usage_ratio"}],
                                    "requests": [
                                        {"request_id": "req-fail", "ttft_ms": None},
                                        {"request_id": "req-ok", "ttft_ms": 18.5},
                                    ],
                                },
                            }
                        ],
                    }
                },
            }

            report_mod.run_report(out, manifest, analysis)

            md = (out / "report.md").read_text(encoding="utf-8")
            self.assertIn("req-fail (—)", md)
            self.assertIn("req-ok (18.5 ms)", md)
            self.assertTrue((out / "report.html").is_file())

    def test_p1_16_optimization_legacy_record_and_publish_edge_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            state = {
                "optimization_id": "opt-legacy",
                "status": "completed",
                "best_config": {"policy": "gpu_only", "gpu_kv_blocks": 64, "cpu_kv_blocks": 0},
                "minimum_ttft_gain_pct": 5.0,
                "rounds": [
                    {
                        "round": 1,
                        "source_run_id": "run-0",
                        "candidate_reason": "compare_gpu_eviction_at_fixed_capacity",
                        "baseline_config": {"policy": "gpu_only"},
                        "candidate_config": {"policy": "gpu_only"},
                        "config_diff": {},
                        "outcome": "rejected",
                        "pairs": [],
                    }
                ],
                "runs": [],
            }
            report_mod.optimization_report(folder, state)
            self.assertIn("gpu_lru → gpu_lru", (folder / "report.md").read_text(encoding="utf-8"))

            empty_dir = folder / "empty-publish"
            empty_dir.mkdir()
            report_mod.publish(
                empty_dir,
                [],
                [("bool", True), ("nan", math.nan), ("inf", math.inf), ("neg", -1.0), ("ok", 12.5)],
            )
            html = (empty_dir / "report.html").read_text(encoding="utf-8")
            self.assertIn("<title>TraceKV 报告</title>", html)
            self.assertIn("12.50", html)
            self.assertNotIn("bool", html)
            self.assertNotIn("nan", html)
            self.assertNotIn("inf", html)

    def test_p1_17_multi_ebpf_subwindow_merge_and_no_in_place_sample_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run-ebpf-merge"
            out.mkdir()
            (out / "manifest.json").write_text(
                json.dumps(_minimal_manifest(out.name, trace_profile="ebpf", sample_interval_ms=1000)),
                encoding="utf-8",
            )
            (out / "requests.jsonl").write_text(json.dumps(_minimal_request()) + "\n", encoding="utf-8")
            orig_snapshot = _minimal_snapshot("2026-12-14T00:00:00.500000Z")
            (out / "snapshots.jsonl").write_text(json.dumps(orig_snapshot) + "\n", encoding="utf-8")
            (out / "sched_events.jsonl").write_text("", encoding="utf-8")
            (out / "sched_summary.json").write_text("{}", encoding="utf-8")

            sub_windows = [
                {
                    "window_start_utc": "2026-12-14T00:00:00.000000Z",
                    "window_end_utc": "2026-12-14T00:00:00.500000Z",
                    "sched": {
                        "scope": "target_threads",
                        "event_count": 10,
                        "p50_us": 50.0,
                        "p95_us": 120.0,
                        "p99_us": 300.0,
                        "runwait_p99_us": 450.0,
                        "on_cpu_p99_us": 1000.0,
                        "system_baseline": {"event_count": 100, "p99_us": 600.0},
                    },
                    "memory_stalls": {
                        "minor_page_faults": 3,
                        "major_page_faults": 1,
                        "user_page_faults": 2,
                        "kernel_page_faults": 1,
                        "direct_reclaim_stall_ms": 18.5,
                        "compaction_stall_ms": 4.0,
                    },
                    "synchronization": {
                        "blocked_count": 5,
                        "blocked_stall_ms": 22.0,
                        "blocked_p95_ms": 9.0,
                        "blocked_p99_us": 11000.0,
                        "idle_wait_count": 2,
                        "idle_wait_ms": 500.0,
                    },
                    "system": {
                        "direct_reclaim_stall_ms": 18.5,
                        "compaction_stall_ms": 4.0,
                        "page_faults": {"minor": 3, "major": 1, "user": 2, "kernel": 1},
                    },
                    "sources": {"sched": "ebpf_sched"},
                },
                {
                    "window_start_utc": "2026-12-14T00:00:00.500000Z",
                    "window_end_utc": "2026-12-14T00:00:01.000000Z",
                    "sched": {
                        "scope": "target_threads",
                        "event_count": 7,
                        "p50_us": 60.0,
                        "p95_us": 90.0,
                        "p99_us": 180.0,
                        "runwait_p99_us": 200.0,
                        "on_cpu_p99_us": 1200.0,
                        "system_baseline": {"event_count": 40, "p99_us": 250.0},
                    },
                    "memory_stalls": {
                        "minor_page_faults": 4,
                        "major_page_faults": 2,
                        "user_page_faults": 1,
                        "kernel_page_faults": 0,
                        "direct_reclaim_stall_ms": 5.0,
                        "compaction_stall_ms": 7.5,
                    },
                    "synchronization": {
                        "blocked_count": 3,
                        "blocked_stall_ms": 11.0,
                        "blocked_p95_ms": 12.0,
                        "blocked_p99_us": 8000.0,
                        "idle_wait_count": 4,
                        "idle_wait_ms": 600.0,
                    },
                    "system": {
                        "direct_reclaim_stall_ms": 5.0,
                        "compaction_stall_ms": 7.5,
                        "page_faults": {"minor": 4, "major": 2, "user": 1, "kernel": 0},
                    },
                    "sources": {"sched": "ebpf_sched"},
                },
            ]

            captured_samples = []
            real_load_jsonl = run_experiment.load_jsonl

            def spy_load_jsonl(path, **kwargs):
                rows = real_load_jsonl(path, **kwargs)
                if Path(path).name == "snapshots.jsonl":
                    captured_samples.extend(rows)
                return rows

            with patch.object(run_experiment, "generate_aligned_snapshots", return_value=sub_windows), \
                 patch.object(run_experiment, "load_jsonl", side_effect=spy_load_jsonl):
                run_experiment.analyze(out)

            # Original in-memory sample must not be mutated by eBPF merge.
            self.assertEqual(len(captured_samples), 1)
            self.assertNotIn("direct_reclaim_stall_ms", captured_samples[0]["system"])
            self.assertNotIn("page_faults", captured_samples[0]["system"])
            self.assertNotIn("sched", captured_samples[0]["sources"])

            aligned = [
                json.loads(line)
                for line in (out / "aligned_snapshots.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(aligned), 1)
            row = aligned[0]
            self.assertEqual(row["sched"]["event_count"], 17)
            self.assertEqual(row["sched"]["p99_us"], 300.0)
            self.assertEqual(row["sched"]["runwait_p99_us"], 450.0)
            self.assertEqual(row["sched"]["on_cpu_p99_us"], 1200.0)
            self.assertEqual(row["sched"]["system_baseline"]["event_count"], 140)
            self.assertEqual(row["sched"]["system_baseline"]["p99_us"], 600.0)
            self.assertEqual(row["memory_stalls"]["minor_page_faults"], 7)
            self.assertEqual(row["memory_stalls"]["major_page_faults"], 3)
            self.assertEqual(row["memory_stalls"]["user_page_faults"], 3)
            self.assertEqual(row["memory_stalls"]["kernel_page_faults"], 1)
            self.assertEqual(row["memory_stalls"]["direct_reclaim_stall_ms"], 18.5)
            self.assertEqual(row["memory_stalls"]["compaction_stall_ms"], 7.5)
            self.assertEqual(row["synchronization"]["blocked_count"], 8)
            self.assertEqual(row["synchronization"]["idle_wait_count"], 6)
            self.assertEqual(row["synchronization"]["blocked_stall_ms"], 22.0)
            self.assertEqual(row["synchronization"]["blocked_p95_ms"], 12.0)
            self.assertEqual(row["synchronization"]["blocked_p99_us"], 11000.0)
            self.assertEqual(row["system"]["direct_reclaim_stall_ms"], 18.5)
            self.assertEqual(row["system"]["compaction_stall_ms"], 7.5)
            self.assertEqual(row["system"]["page_faults"], {"minor": 7, "major": 3, "user": 3, "kernel": 1})

    def test_execute_analyze_exception_persists_failed_finished_manifest(self):
        from app.runtime import port_busy

        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            test_port = 18981
            cfg = run_experiment.validate_config(
                {
                    "model_path": str(model_dir),
                    "workload_path": str(root / "workloads/smoke.jsonl"),
                    "policy": "gpu_only",
                    "gpu_kv_blocks": 64,
                    "cpu_kv_blocks": 0,
                    "requests": 1,
                    "port": test_port,
                    "trace_profile": "off",
                }
            )
            out, _ = run_experiment.create_run(cfg, tmp_path / "results")
            # Trigger early exit before server launch so execute() enters finally -> analyzing.
            (out / "cancel.flag").touch()

            observed_during_analyze = {}

            def exploding_analyze(run_dir, monitoring_profile=None, *, manifest=None):
                disk = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
                observed_during_analyze["disk_status"] = disk.get("status")
                observed_during_analyze["disk_phase"] = disk.get("phase")
                observed_during_analyze["disk_finished_at"] = disk.get("finished_at_utc")
                observed_during_analyze["passed_phase"] = (manifest or {}).get("phase")
                raise RuntimeError("injected analyze crash")

            with patch.object(run_experiment, "analyze", side_effect=exploding_analyze):
                rc = run_experiment.execute(out, cfg)

            self.assertEqual(rc, 2)
            self.assertEqual(observed_during_analyze["disk_status"], "running")
            self.assertEqual(observed_during_analyze["disk_phase"], "analyzing")
            self.assertIsNone(observed_during_analyze["disk_finished_at"])
            self.assertEqual(observed_during_analyze["passed_phase"], "finished")

            final_manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(final_manifest["status"], "failed")
            self.assertEqual(final_manifest["phase"], "finished")
            self.assertTrue(final_manifest.get("finished_at_utc"))
            self.assertIn("Analysis failed: injected analyze crash", final_manifest.get("error", ""))
            self.assertFalse(port_busy(test_port))
            self.assertFalse(port_busy("managed-gpu"))


if __name__ == "__main__":
    unittest.main()
