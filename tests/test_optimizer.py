"""Exercise the complete adaptive loop with deterministic experiment artifacts."""
import hashlib
import io
import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import tempfile
import unittest
from evidence_fixtures import repeated_waits
from unittest.mock import patch

from fastapi.testclient import TestClient
from app.main import app
from app.jobs import Jobs
from app.optimization import Controller, Options, control
from policy.optimization import monitors, propose, register_monitor, register_strategy, strategies
from tools.cli import main

from app.provenance import read_json
from tools.optimize import optimize
from tools.report import render
from tools.run_experiment import append_json, write_json


class OptimizerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = {"model_path": temp.name, "requests": 100}

    def fixture(self, out):
        (out / "report.html").write_text("<html>fixture</html>", encoding="utf-8")
        manifest = read_json(out / "manifest.json")
        blocks = manifest["config"]["cpu_kv_blocks"]
        manifest.update(status="completed", git_worktree_dirty=False)
        manifest.update({k: "fixture" for k in ("git_commit", "workload_sha256", "model_weights_digest",
                                                "config.json_sha256", "tokenizer_config.json_sha256")})
        write_json(out / "manifest.json", manifest)
        for i in range(manifest["config"]["requests"]):
            append_json(out / "requests.jsonl", {"request_id": i, "case_id": "c", "success": True, "output_text": "ok", "finish_reason": "stop"})
        summary = {"client_e2e_ms_p95": 200, "successful_requests_per_second": 5, "successful_output_tokens_per_second": 10,
                   "client_ttft_ms_p95": {0: 100, 72: 70, 96: 90}[blocks], "failed_requests": 0,
                   "successful_requests": manifest["config"]["requests"], "slo": {"configured": False}}
        write_json(out / "request_summary.json", summary)
        patch = {} if blocks else {"policy": "cpu_lru", "cpu_kv_blocks": 72}
        write_json(out / "analysis.json", {"diagnosis": {"cross_layer": {"findings": []}},
                   "kv_monitoring": {"metrics": {"host_available_mb_min": {"value": 5000}},
                   "profile": {"thresholds": {"host_available_mb_for_offload": 4096, "host_available_mb_low": 1024}},
                   "next_detection": {"cache_config_patch": patch, "triggered_rules": ["cache_churn"] if blocks else []}}})

    def test_feedback_changes_budget_then_rolls_back_to_best(self):
        path = optimize(self.config, self.root, runner=self.fixture)
        result = read_json(path)
        report = render(path.parent).read_text(encoding="utf-8")
        self.assertIn("各轮首 token P95", report)
        self.assertIn("rollback", report)
        self.assertIn(result["runs"][0]["run_id"] + "/report.html", report)
        self.assertEqual([r["outcome"] for r in result["rounds"]], ["accept", "rollback"])
        self.assertEqual(result["best_config"]["cpu_kv_blocks"], 72)
        from app.decisions import build_optimization_report_view
        view = build_optimization_report_view(self.root, result["optimization_id"])
        self.assertEqual(view["basic"]["ttft_p95_ms"], 70)
        self.assertEqual(view["retained_run_ids"], result["best_run_ids"])
        self.assertEqual(len(result["runs"]), 13)
        step = result["rounds"][1]
        self.assertIn(step["source_run_id"], [p["candidate"]["run_id"] for p in result["rounds"][0]["pairs"]])
        self.assertEqual(step["config_diff"], {"cpu_kv_blocks": {"baseline": 72, "candidate": 96}})
        for pair in step["pairs"]:
            for role in ("baseline", "candidate"):
                run = pair[role]
                folder = self.root / run["run_id"]
                self.assertEqual(hashlib.sha256((folder / "requests.jsonl").read_bytes()).hexdigest(),
                                 run["artifacts"]["requests.jsonl"]["sha256"])
                self.assertEqual(read_json(folder / "manifest.json")["optimization_id"], result["optimization_id"])

    def test_multi_search_keeps_incumbent_and_skips_mismatched_policy(self):
        def run(out):
            self.fixture(out)
            manifest = read_json(out / "manifest.json")
            if manifest["config"]["policy"] == "cpu_lru":
                output = out / "requests.jsonl"
                output.write_text(output.read_text().replace('"output_text": "ok"', '"output_text": "changed"'))

        path = optimize(self.config, self.root, runner=run, strategy="adaptive_multi",
                        policies=["cpu_lru", "cpu_fifo"], budgets=[72], max_rounds=2)
        state = read_json(path)
        self.assertEqual([r["candidate_config"]["policy"] for r in state["rounds"]], ["cpu_lru", "cpu_fifo"])
        self.assertEqual(state["rounds"][0]["reason"], "output_mismatch")
        self.assertEqual(state["rounds"][1]["baseline_config"]["policy"], "gpu_only")
        self.assertEqual(state["best_config"]["policy"], "cpu_fifo")

    def test_monitor_schedules_gpu_only_then_next_cpu_policy_after_rollback(self):
        def run(out):
            self.fixture(out)
            analysis = read_json(out / "analysis.json")
            analysis["kv_monitoring"]["next_detection"]["cache_config_patch"] = {"policy": "gpu_only"}
            write_json(out / "analysis.json", analysis)

        path = optimize(dict(self.config, policy="cpu_lru", cpu_kv_blocks=72), self.root, runner=run,
                        strategy="adaptive_multi", policies=["cpu_sieve"], budgets=[72], max_rounds=2)
        state = read_json(path)
        self.assertEqual([(r["candidate_config"]["policy"], r["candidate_config"]["cpu_kv_blocks"])
                          for r in state["rounds"]], [("gpu_only", 0), ("cpu_sieve", 72)])
        self.assertEqual(state["rounds"][0]["outcome"], "rollback")
        self.assertTrue(state["rounds"][0]["evaluated"])
        self.assertEqual(state["best_config"]["policy"], "cpu_lru")
        self.assertEqual(len(state["runs"]), 13)

    def test_failure_preserves_previous_configuration_and_run_id(self):
        def fail(out):
            if read_json(out / "manifest.json")["config"]["cpu_kv_blocks"]:
                raise RuntimeError("worker failed")
            self.fixture(out)
        with self.assertRaisesRegex(RuntimeError, "worker failed"):
            optimize(self.config, self.root, runner=fail)
        state = read_json(next(self.root.glob(".optimizations/*/history.json")))
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["rounds"][0]["outcome"], "incomplete")
        self.assertFalse(state["rounds"][0]["evaluated"])
        self.assertEqual(state["best_config"]["cpu_kv_blocks"], 0)
        self.assertTrue((self.root / state["runs"][-1]["run_id"] / "manifest.json").is_file())

    def test_small_experiment_does_not_promote_configuration(self):
        path = optimize(dict(self.config, requests=3), self.root, runner=self.fixture)
        state = read_json(path)
        self.assertEqual(state["rounds"], [])
        self.assertEqual(state["stop_reason"], "insufficient_successful_requests")
        self.assertEqual(len(state["runs"]), 1)
        self.assertEqual(state["best_config"]["policy"], "gpu_only")

    def test_pause_resume_keeps_completed_roles_and_blocks_concurrent_start(self):
        calls = []
        def run(out):
            calls.append(out.name)
            self.fixture(out)
            if len(calls) == 2:
                with self.assertRaisesRegex(RuntimeError, "owns this queue"):
                    optimize(self.config, self.root, runner=self.fixture)
                control(self.root, "latest", "pause")
        path = optimize(self.config, self.root, max_rounds=1, runner=run)
        paused = read_json(path)
        self.assertEqual(paused["status"], "paused")
        first = paused["rounds"][0]["pairs"][0]
        Controller(self.root, run).resume(path.parent.name)
        final = read_json(path)
        self.assertEqual(final["status"], "completed")
        self.assertEqual(len(calls), 7)
        self.assertEqual(final["rounds"][0]["pairs"][0]["order"], first["order"])
        self.assertEqual(final["rounds"][0]["pairs"][0][first["order"][0]]["run_id"], calls[1])
        with self.assertRaises(RuntimeError):
            Controller(self.root, run).resume(path.parent.name)

    def test_resume_rejects_unregistered_extensions_without_changing_checkpoint(self):
        def pause(out):
            self.fixture(out)
            control(self.root, "latest", "pause")

        path = optimize(self.config, self.root, runner=pause)
        for options in ({"strategy": "missing"}, {"monitors": ["missing"]}):
            state = read_json(path)
            state["options"] = Options().model_dump() | options
            write_json(path, state)
            with self.assertRaisesRegex(ValueError, "Unknown strategy or monitoring algorithm"):
                Controller(self.root, self.fixture).resume(path.parent.name)
            self.assertEqual(read_json(path), state)

    def test_live_pause_resume_reopens_session_and_keeps_capacity(self):
        calls = []

        def measure(out, check):
            self.fixture(out)
            cfg = read_json(out / "manifest.json")["config"]
            calls.append((cfg["policy"], cfg["cpu_kv_blocks"]))
            if len(calls) == 2:
                control(self.root, "latest", "pause")
            return {"policy": cfg["policy"]}

        config = dict(self.config, policy="cpu_lru", cpu_kv_blocks=72)
        with patch("tools.live_cache.LiveSession") as session, patch("tools.live_cache.switch", return_value={}) as switch:
            session.return_value.measure.side_effect = measure
            path = Controller(self.root).start(config, Options(live=True, strategy="adaptive_multi",
                                                              policies=["cpu_lfu"], max_rounds=1))
            self.assertEqual(read_json(path)["status"], "paused")
            session.return_value.close.assert_called_once()
            Controller(self.root).resume(path.parent.name)
            self.assertEqual(read_json(path)["status"], "completed")
            self.assertEqual(session.call_count, 2)
            self.assertEqual(session.return_value.close.call_count, 2)
            switch.assert_called_once_with(session.return_value.path, "cpu_lru")
        self.assertEqual(len(calls), 7)
        self.assertEqual(set(calls), {("cpu_lru", 72), ("cpu_lfu", 72)})

    def test_checkpoint_detects_changed_requests(self):
        def pause(out):
            self.fixture(out)
            control(self.root, "latest", "pause")
        path = optimize(self.config, self.root, runner=pause)
        run_id = read_json(path)["initial"]["run_id"]
        append_json(self.root / run_id / "requests.jsonl", {"success": False})
        with self.assertRaisesRegex(ValueError, "evidence changed"):
            Controller(self.root, self.fixture).resume(path.parent.name)

    def test_damaged_history_does_not_hide_other_tasks(self):
        path = optimize(self.config, self.root, runner=self.fixture, max_runs=1)
        damaged = path.parent.parent / "opt-partial"
        damaged.mkdir()
        (damaged / "history.json").write_text("{", encoding="utf-8")
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["optimize", "--results-dir", str(self.root), "--list"]), 0)
        self.assertIn("unreadable", output.getvalue())
        self.assertIn(path.parent.name, output.getvalue())

    def test_cli_and_api_share_history_and_cancel(self):
        jobs = Jobs(self.root)
        with patch("app.main.jobs", jobs), patch.dict(os.environ, {"TRACEKV_RESULTS_DIR": str(self.root)}):
            client = TestClient(app)
            def pause(out):
                self.fixture(out)
                self.assertEqual(client.post("/api/v1/optimizations/latest/pause").status_code, 202)
            path = optimize(self.config, self.root, runner=pause)
            self.assertEqual(client.get("/api/v1/optimizations/latest").json()["status"], "paused")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["optimize", "--cancel", path.parent.name]), 0)
            self.assertEqual(client.get("/api/v1/optimizations").json()["optimizations"][0]["status"], "cancelled")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["report", "--optimization-id", "latest"]), 0)
            with redirect_stderr(io.StringIO()) as log:
                self.assertEqual(main(["report", "--optimization-id", "opt-gone"]), 2)
                self.assertIn("opt-gone", log.getvalue())
                self.assertNotIn("Traceback", log.getvalue())
            self.assertFalse((self.root / ".optimizations" / "opt-gone").exists())

    def test_strategy_and_monitor_extension_points(self):
        def choose(cfg, analysis, budgets):
            self.assertTrue(analysis["monitor_results"]["sample"]["enabled"])
            return {"policy": "cpu_lru", "cpu_kv_blocks": budgets[0]}, "custom"
        def evaluate(pairs, threshold):
            self.assertTrue(pairs[0]["candidate"]["monitor_results"]["sample"]["enabled"])
            return "stop", "custom_stop", []
        with patch.dict(monitors), patch.dict(strategies):
            register_monitor("sample", lambda analysis: {"enabled": True})
            register_strategy("custom", choose, evaluate)
            path = optimize(self.config, self.root, runner=self.fixture, monitors=["sample"], strategy="custom")
            self.assertEqual(read_json(path)["stop_reason"], "custom_stop")

    def test_unified_cpu_decision_blocks_tuning(self):
        result = propose({}, {"diagnosis": repeated_waits(), "decision_record": {"final_decision": {"decision": "defer_for_cpu_contention"}},
                              "kv_monitoring": {"next_detection": {"cache_config_patch": {}}}}, [72])
        self.assertEqual(result, (None, "repeat_with_host_contention_controlled"))

    def test_interrupted_finalized_member_is_reused(self):
        def crash(out):
            self.fixture(out)
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            optimize(self.config, self.root, runner=crash, max_runs=1)
        path = Controller(self.root, self.fixture).resume("latest")
        state = read_json(path)
        self.assertEqual(state["stop_reason"], "experiment_budget_reached")
        self.assertEqual(len(state["runs"]), 1)

    def test_missing_member_report_and_explicit_missing_history(self):
        path = optimize(self.config, self.root, runner=self.fixture, max_runs=1)
        run_id = read_json(path)["initial"]["run_id"]
        (self.root / run_id / "report.html").unlink()
        html = render(path).read_text(encoding="utf-8")
        self.assertIn("缺少单次运行报告", html)
        self.assertNotIn(run_id + "/report.html", html)
        with self.assertRaisesRegex(FileNotFoundError, "结果目录不存在"):
            render(self.root / "removed" / "history.json")
        with self.assertRaisesRegex(FileNotFoundError, "缺少优化记录"):
            render(self.root / "history.json")

    def test_web_launch_and_cli_status_use_same_checkpoint(self):
        from app import main as api
        import threading
        release = threading.Event()
        started = threading.Event()
        def worker(controller, out):
            started.set()
            release.wait(timeout=5)
            self.fixture(out)
        jobs = Jobs(self.root)
        with patch("app.main.jobs", jobs), patch("app.main.active_optimizer", None), \
                patch.object(jobs, "models", return_value=[str(self.root)]), patch.object(Controller, "_launch", worker):
            client = TestClient(app)
            body = {"config": self.config, "options": {"max_runs": 1}}
            response = client.post("/api/v1/optimizations", json=body)
            self.assertEqual(response.status_code, 202, response.text)
            task = response.json()["optimization_id"]
            try:
                self.assertTrue(started.wait(timeout=3))
                with redirect_stdout(io.StringIO()) as log:
                    self.assertEqual(main(["optimize", "--results-dir", str(self.root), "--status", task]), 0)
                self.assertIn(task, log.getvalue())
                self.assertEqual(client.post(f"/api/v1/optimizations/{task}/pause").status_code, 202)
            finally:
                release.set()
                api.active_optimizer.thread.join(timeout=5)
            self.assertEqual(client.get(f"/api/v1/optimizations/{task}").json()["status"], "paused")
            self.assertEqual(client.post(f"/api/v1/optimizations/{task}/resume").status_code, 202)
            api.active_optimizer.thread.join(timeout=5)
            self.assertEqual(client.get(f"/api/v1/optimizations/{task}").json()["stop_reason"], "experiment_budget_reached")

    def test_degraded_ebpf_explores_candidates_without_auto_accept(self):
        cfg = dict(self.config, trace_profile="ebpf")
        def degraded_runner(out):
            self.fixture(out)
            meta = read_json(out / "manifest.json")
            meta["sources"]["sched"] = {
                "status": "ok", "event_count": 50, "probe_set": "light",
                "access_mode": "systemd", "protocol_version": 2, "probe_digest": "abc",
                "quality": {"status": "degraded", "issues": ["scheduler.loss"]},
            }
            write_json(out / "manifest.json", meta)
            # Make candidate much faster so evaluate_pairs would normally accept
            if meta["config"]["policy"] != "gpu_only":
                rs = read_json(out / "request_summary.json")
                rs["client_ttft_ms_p95"] = 10.0
                write_json(out / "request_summary.json", rs)
        path = Controller(self.root, degraded_runner).start(
            cfg, Options(strategy="adaptive_multi", max_rounds=2, repetitions=3, budgets=[72],
                         policies=["cpu_lru", "cpu_lfu"], gpu_policies=[]),
        )
        history = read_json(path)
        self.assertEqual(len(history["rounds"]), 2)
        self.assertEqual(history["best_config"]["policy"], "gpu_only")
        for step in history["rounds"]:
            self.assertEqual(step["telemetry_confidence"], "degraded")
            self.assertEqual(step["outcome"], "inconclusive")
            self.assertEqual(step["reason"], "ebpf_quality_degraded_exploration_only")
            self.assertTrue(len(step["paired_ttft_p95_gain_pct"]) == 3)

    def test_explore_candidates_continues_on_non_critical_warning(self):
        from policy.optimization import propose_multi
        cfg = {"policy": "gpu_only", "gpu_policy": "gpu_lru", "cpu_kv_blocks": 0}
        analysis = {
            "search": {"live": False, "policies": [], "gpu_policies": ["gpu_lru", "gpu_lfu"],
                       "tested_gpu": {"gpu_lru"}, "tested": set(), "mismatched": set(),
                       "explore_candidates": True},
            "diagnosis": dict(repeated_waits(), severity="WARNING"),
            "decision_record": {"final_decision": {"decision": "defer_for_cpu_contention"}},
            "kv_monitoring": {"next_detection": {"cache_config_patch": {}},
                              "metrics": {"host_available_mb_min": {"value": 8000}},
                              "profile": {"thresholds": {"host_available_mb_for_offload": 4096}}},
        }
        cand, reason = propose_multi(cfg, analysis, [72])
        self.assertEqual(cand["gpu_policy"], "gpu_lfu")
        self.assertIn("with_diagnostic_caveat", reason)
        analysis["diagnosis"]["severity"] = "CRITICAL"
        self.assertEqual(propose_multi(cfg, analysis, [72]), (None, "repeat_with_host_contention_controlled"))

    def test_budget_interrupted_round_not_reported_as_regression(self):
        from app.decisions import build_optimization_report_view
        # Insufficient budget must not start a partial round.
        path = Controller(self.root, self.fixture).start(
            self.config, Options(max_rounds=2, repetitions=3, max_runs=2, budgets=[72])
        )
        history = read_json(path)
        self.assertEqual(history["status"], "completed")
        self.assertEqual(history["stop_reason"], "experiment_budget_reached")
        self.assertEqual(history["rounds"], [])
        self.assertEqual(len(history["runs"]), 1)
        self.assertEqual(history["unexecuted_actions"][0]["missing_runs"], 5)
        view = build_optimization_report_view(self.root, path.parent.name)
        self.assertEqual(view["basic"]["final_decision"]["decision"], "run_incomplete")
        self.assertEqual(view["loop_stages"]["evaluate"]["status"], "warning")
        self.assertEqual([u["cpu_kv_blocks"] for u in history["unexecuted_actions"]
                          if u["kind"] == "cpu_policy"], [72])

        # 2) Legacy/persisted history without `evaluated` key and experiment_budget_reached must not report regression.
        legacy_id = "opt-legacy-budget-stop"
        legacy_dir = self.root / ".optimizations" / legacy_id
        legacy_dir.mkdir(parents=True, exist_ok=True)
        write_json(legacy_dir / "history.json", {
            "schema_version": 2,
            "optimization_id": legacy_id,
            "status": "completed",
            "stop_reason": "experiment_budget_reached",
            "best_config": self.config,
            "options": {"strategy": "adaptive_lru", "max_rounds": 2},
            "runs": [],
            "rounds": [
                {
                    "round": 1,
                    "outcome": "rollback",
                    "pairs": [{"repeat": 1, "order": ["baseline", "candidate"]}],
                }
            ],
        })
        legacy_view = build_optimization_report_view(self.root, legacy_id)
        self.assertEqual(legacy_view["basic"]["final_decision"]["decision"], "run_incomplete")
        self.assertNotEqual(legacy_view["basic"]["final_decision"]["decision"], "reject_candidate")
