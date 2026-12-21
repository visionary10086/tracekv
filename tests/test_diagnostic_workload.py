"""Tests for 1-shot diagnostic resampling and pressure workload candidate selection."""
from pathlib import Path
import tempfile
import unittest

from app.provenance import read_json
from app.timeline import stamp
from policy.monitoring import evaluate
from tools.optimize import optimize
from tools.run_experiment import ROOT, append_json, write_json


class DiagnosticWorkloadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = dict(model_path=tmp.name, requests=10, sample_interval_ms=1000, gpu_kv_blocks=33)

    def _write_run(self, out: Path, *, samples_n: int, reuse: bool, ttft: float, tok_s: float):
        manifest = read_json(out / "manifest.json")
        cfg = manifest["config"]
        manifest.update(
            status="completed", git_worktree_dirty=False,
            measurement_started_at_utc=stamp(1000), measurement_finished_at_utc=stamp(1010),
        )
        for key in ("git_commit", "workload_sha256", "model_weights_digest",
                    "config.json_sha256", "tokenizer_config.json_sha256"):
            manifest[key] = "fixture"
        write_json(out / "manifest.json", manifest)
        samples = []
        for i in range(samples_n):
            row = dict(
                run_id=out.name, timestamp=stamp(1000 + i),
                sources=dict(kv="vllm", system="proc"),
                kv=dict(usage_ratio=0.92 if reuse else 0.10, counters=dict(
                    prefix_cache_queries_total=(i * 200) if reuse else 0,
                    prefix_cache_hits_total=(i * 10) if reuse else 0,
                )),
                system=dict(mem_available_mb=7000),
            )
            samples.append(row)
            append_json(out / "snapshots.jsonl", row)
        for i in range(cfg["requests"]):
            case = ("hot" if i % 2 == 0 else f"c-{i}") if reuse else f"unique-{i}"
            append_json(out / "requests.jsonl", dict(
                run_id=out.name, request_id=i, case_id=case,
                input_prefix_sha256=case,
                started_at_utc=stamp(1000 + i * 0.5),
                output_text="ok", finish_reason="stop", success=True,
            ))
        write_json(out / "request_summary.json", dict(
            successful_requests=cfg["requests"], failed_requests=0,
            client_ttft_ms_p95=ttft, successful_output_tokens_per_second=tok_s,
            successful_requests_per_second=2.0, slo={"configured": False},
        ))
        write_json(out / "analysis.json", dict(
            diagnosis={}, kv_monitoring=evaluate(manifest, samples, [], [], []),
            gpu_cache=dict(gpu_policy=cfg["gpu_policy"], evicted_blocks=8 if reuse else 0),
        ))

    def test_sampling_gap_triggers_single_resample_and_enters_round(self):
        calls = {"n": 0}

        def runner(out: Path):
            calls["n"] += 1
            cfg = read_json(out / "manifest.json")["config"]
            # First run has sampling gap (3 samples); resample & subsequent runs have 11 continuous samples.
            samples_n = 3 if calls["n"] == 1 else 11
            ttft = 900.0 if cfg["policy"] == "cpu_lru" else 1000.0
            self._write_run(out, samples_n=samples_n, reuse=True, ttft=ttft, tok_s=40.0)

        state = read_json(optimize(
            self.base, self.root, runner=runner,
            strategy="adaptive_multi", quick_explore=True, decision_mode="conservative",
            max_rounds=1, window_seconds=8,
            gpu_policies=["gpu_lfu"], policies=["cpu_lru"], budgets=[72],
        ))
        self.assertEqual(len(state["rounds"]), 1)
        self.assertEqual([d["kind"] for d in state["diagnostics"]], ["resample_window"])
        self.assertEqual(state["rounds"][0]["outcome"], "provisional_accept")

    def test_missing_reuse_never_triggers_pressure_probe_and_explores_original_workload(self):
        pressure_file = str((ROOT / "workloads" / "kv-reuse-pressure.jsonl").resolve())
        seen_workloads = []

        def runner(out: Path):
            cfg = read_json(out / "manifest.json")["config"]
            seen_workloads.append(str(Path(cfg["workload_path"]).resolve()))
            ttft = 900.0 if cfg["policy"] == "cpu_lru" else 1000.0
            self._write_run(out, samples_n=11, reuse=False, ttft=ttft, tok_s=40.0)

        state = read_json(optimize(
            self.base, self.root, runner=runner,
            strategy="adaptive_multi", quick_explore=True, decision_mode="active_explore",
            max_rounds=1, window_seconds=8,
            gpu_policies=["gpu_lfu"], policies=["cpu_lru"], budgets=[72],
        ))
        self.assertFalse(any(d.get("kind") == "pressure_probe" for d in state["diagnostics"]))
        self.assertTrue(all(wl != pressure_file for wl in seen_workloads))
        self.assertEqual(len(state["rounds"]), 1)
        step = state["rounds"][0]
        self.assertEqual(step["candidate_config"]["workload_path"], step["baseline_config"]["workload_path"])
        self.assertIsNone(step.get("diagnostic_probe_run_id"))

    def test_persistent_gap_stops_after_at_most_one_supplement(self):
        calls = {"n": 0}

        def runner(out: Path):
            calls["n"] += 1
            self._write_run(out, samples_n=3, reuse=True, ttft=1000.0, tok_s=40.0)

        state = read_json(optimize(
            self.base, self.root, runner=runner,
            strategy="adaptive_multi", quick_explore=True, decision_mode="conservative",
            max_rounds=2, window_seconds=8,
            gpu_policies=["gpu_lfu"], policies=["cpu_lru"], budgets=[72],
        ))
        self.assertEqual(state["rounds"], [])
        self.assertEqual(state["stop_reason"], "insufficient_window_evidence")
        self.assertEqual(len(state["diagnostics"]), 1)
        self.assertEqual(calls["n"], 2)  # initial + 1 resample only


if __name__ == "__main__":
    unittest.main()
