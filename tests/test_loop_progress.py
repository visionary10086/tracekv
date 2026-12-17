"""Unit tests for fine-grained numeric progress across single, comparison, and optimization modes."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.comparisons import Comparisons
from app.decisions import comparison_progress, optimization_progress, run_progress
from app.jobs import Jobs
from app.main import app
from app.runtime import identity
from tools.run_experiment import write_json


class LoopProgressFormulaTests(unittest.TestCase):
    def test_run_progress_monotonic_and_boundaries(self):
        self.assertEqual(run_progress({})["pct"], 0.0)
        self.assertEqual(run_progress({"status": "completed"})["pct"], 100.0)
        self.assertEqual(run_progress({"status": "failed"})["pct"], 100.0)

        sequence = [
            ({"status": "running", "phase": "queued", "config": {"requests": 100}}, "platform"),
            ({"status": "running", "phase": "starting_server", "config": {"requests": 100}}, "scheduler"),
            ({"status": "running", "phase": "warmup", "config": {"requests": 100}}, "vllm_exp"),
            ({"status": "running", "phase": "attaching", "config": {"requests": 100}}, "collect"),
            ({"status": "running", "phase": "measuring", "recorded_requests": 0, "config": {"requests": 100}}, "collect"),
            ({"status": "running", "phase": "measuring", "recorded_requests": 50, "config": {"requests": 100}}, "collect"),
            ({"status": "running", "phase": "measuring", "recorded_requests": 100, "config": {"requests": 100}}, "collect"),
            ({"status": "running", "phase": "stopping", "recorded_requests": 100, "config": {"requests": 100}}, "diagnose"),
            ({"status": "running", "phase": "analyzing", "recorded_requests": 100, "config": {"requests": 100}}, "evaluate"),
            ({"status": "running", "phase": "finished", "recorded_requests": 100, "config": {"requests": 100}}, "evaluate"),
        ]
        prev = -1.0
        for manifest, expected_node in sequence:
            res = run_progress(manifest)
            self.assertEqual(res["active_node"], expected_node)
            self.assertGreaterEqual(res["pct"], prev)
            self.assertLess(res["pct"], 100.0)
            prev = res["pct"]

        mid = run_progress({"status": "running", "phase": "measuring", "recorded_requests": 50, "config": {"requests": 100}})
        self.assertEqual(mid["pct"], 56.0)
        capped = run_progress({"status": "running", "phase": "measuring", "recorded_requests": 150, "config": {"requests": 100}})
        self.assertEqual(capped["pct"], 90.0)

    def test_comparison_progress_monotonic_and_cap_96(self):
        members_0 = [
            {"run_id": "r1", "status": "running"},
            {"run_id": "r2", "status": "pending"},
        ]
        p1 = comparison_progress(
            {"status": "running", "members": members_0},
            {"r1": {"status": "running", "phase": "measuring", "recorded_requests": 0, "config": {"requests": 10}}},
        )
        p2 = comparison_progress(
            {"status": "running", "members": members_0},
            {"r1": {"status": "running", "phase": "measuring", "recorded_requests": 5, "config": {"requests": 10}}},
        )
        p3 = comparison_progress(
            {"status": "running", "members": [{"run_id": "r1", "status": "completed"}, {"run_id": "r2", "status": "running"}]},
            {"r2": {"status": "running", "phase": "stopping", "recorded_requests": 10, "config": {"requests": 10}}},
        )
        p4 = comparison_progress(
            {"status": "running", "members": [{"run_id": "r1", "status": "completed"}, {"run_id": "r2", "status": "completed"}]},
            {},
        )
        p5 = comparison_progress({"status": "completed", "members": members_0}, {})

        self.assertLess(p1["pct"], p2["pct"])
        self.assertLess(p2["pct"], p3["pct"])
        self.assertLessEqual(p3["pct"], 96.0)
        self.assertLessEqual(p4["pct"], 96.0)
        self.assertEqual(p3["active_node"], "compare_exp")
        self.assertEqual(p4["active_node"], "eval_api")
        self.assertEqual(p5["pct"], 100.0)

    def test_optimization_progress_baseline_rounds_and_terminal(self):
        base_state = {"status": "running", "options": {"max_rounds": 2}, "rounds": [], "runs": []}
        s0 = optimization_progress(
            base_state,
            {"status": "running", "phase": "measuring", "recorded_requests": 20, "config": {"requests": 100}},
        )
        self.assertEqual(s0["active_node"], "collect")
        self.assertGreater(s0["pct"], 0.0)
        self.assertLess(s0["pct"], 32.0)

        r1_state = {
            "status": "running",
            "options": {"max_rounds": 2},
            "initial": {"run_id": "init-1"},
            "rounds": [{
                "round": 1,
                "outcome": "running",
                "pairs": [{"repeat": 1, "order": ["baseline", "candidate"], "baseline": {"run_id": "r1-b"}}],
            }],
            "runs": [],
        }
        s1 = optimization_progress(
            r1_state,
            {"status": "running", "phase": "measuring", "recorded_requests": 50, "config": {"requests": 100}},
        )
        r1_eval = {
            **r1_state,
            "rounds": [{
                "round": 1,
                "outcome": "accept",
                "evaluated": True,
                "pairs": [{"repeat": 1, "order": ["baseline", "candidate"], "baseline": {"run_id": "r1-b"}, "candidate": {"run_id": "r1-c"}}],
            }],
        }
        s2 = optimization_progress(r1_eval, None)
        s_done = optimization_progress({**r1_eval, "status": "completed"}, None)

        self.assertLess(s0["pct"], s1["pct"])
        self.assertLess(s1["pct"], s2["pct"])
        self.assertLessEqual(s2["pct"], 96.0)
        self.assertEqual(s2["active_node"], "strategy")
        self.assertEqual(s_done["pct"], 100.0)


class LoopProgressApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.jobs = Jobs(self.root)
        self.comparisons = Comparisons(self.jobs)
        self.p_jobs = patch("app.main.jobs", self.jobs)
        self.p_cmp = patch("app.main.comparisons", self.comparisons)
        self.p_jobs.start()
        self.p_cmp.start()
        self.addCleanup(self.p_jobs.stop)
        self.addCleanup(self.p_cmp.stop)
        self.client = TestClient(app)

    def test_report_view_and_sse_expose_progress_pct(self):
        # 1. Running single run
        run_dir = self.root / "20261214T110000Z-gpu-only-live"
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json(run_dir / "manifest.json", {
            "run_id": run_dir.name,
            "status": "running",
            "phase": "measuring",
            "recorded_requests": 25,
            "config": {"policy": "gpu_only", "gpu_policy": "gpu_lru", "trace_profile": "sampling", "requests": 100},
            "sources": {},
        })
        run_rv = self.client.get(f"/api/v1/runs/{run_dir.name}/report-view")
        self.assertEqual(run_rv.status_code, 200)
        run_data = run_rv.json()
        self.assertIn("progress_pct", run_data)
        self.assertEqual(run_data["progress_pct"], 39.0)
        self.assertEqual(run_data["progress"]["active_node"], "collect")

        # 2. Running comparison
        cmp_dir = self.root / ".comparisons" / "cmp-prog-1"
        cmp_dir.mkdir(parents=True, exist_ok=True)
        write_json(cmp_dir / "manifest.json", {
            "comparison_id": "cmp-prog-1",
            "status": "running",
            "config": {"policies": ["gpu_only", "cpu_lru"], "trace_profiles": ["sampling"], "base_config": {"gpu_policy": "gpu_lru"}},
            "members": [
                {"repeat": 1, "policy": "gpu_only", "trace_profile": "sampling", "status": "completed", "run_id": "done-1"},
                {"repeat": 1, "policy": "cpu_lru", "trace_profile": "sampling", "status": "running", "run_id": run_dir.name},
            ],
        })
        cmp_rv = self.client.get("/api/v1/comparisons/cmp-prog-1/report-view")
        self.assertEqual(cmp_rv.status_code, 200)
        cmp_data = cmp_rv.json()
        self.assertIn("progress_pct", cmp_data)
        self.assertGreater(cmp_data["progress_pct"], 48.0)
        self.assertLess(cmp_data["progress_pct"], 96.0)

        # 3. Optimization report-view
        opt_file = self.root / ".optimizations" / "opt-prog-1" / "history.json"
        opt_file.parent.mkdir(parents=True, exist_ok=True)
        write_json(opt_file, {
            "schema_version": 2,
            "optimization_id": "opt-prog-1",
            "status": "running",
            "controller_identity": identity(),
            "options": {"max_rounds": 3, "strategy": "adaptive_multi"},
            "best_config": {"policy": "gpu_only", "gpu_policy": "gpu_lru", "trace_profile": "sampling"},
            "initial": {"run_id": "init-1"},
            "rounds": [{
                "round": 1,
                "outcome": "running",
                "pairs": [{"repeat": 1, "order": ["baseline", "candidate"], "baseline": {"run_id": "done-1"}}],
            }],
            "runs": [{"run_id": run_dir.name, "status": "running"}],
        })
        opt_rv = self.client.get("/api/v1/optimizations/opt-prog-1/report-view")
        self.assertEqual(opt_rv.status_code, 200)
        opt_data = opt_rv.json()
        self.assertIn("progress_pct", opt_data)
        self.assertGreater(opt_data["progress_pct"], 24.0)
        self.assertLess(opt_data["progress_pct"], 96.0)
        self.assertEqual(opt_data["round_progress"]["completed_slots"], 1)
        self.assertEqual(opt_data["round_progress"]["total_slots"], 2)

        # 4. SSE heartbeat exposes additive progress fields
        sse = self.client.get("/api/v1/events/stream?interval_ms=300&max_events=1")
        self.assertEqual(sse.status_code, 200)
        line = next(l for l in sse.text.splitlines() if l.startswith("data: "))
        payload = json.loads(line[6:])
        for field in ("progress_pct", "progress_mode", "active_node", "recorded_requests", "planned_requests", "round", "max_rounds"):
            self.assertIn(field, payload)


if __name__ == "__main__":
    unittest.main()
