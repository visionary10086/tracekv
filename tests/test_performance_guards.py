"""Compatibility and regression checks for the monitoring and inference fast paths."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from app import integrations
from app.decisions import _comparability_group
from app.jobs import Jobs
from app.main import app
from app.monitor import Monitor
from app.monitor_data import recent_snapshots, compact_samples
from contracts.platform import EbpfBatch
from tools.benchmark import load_cases, request_one
from tools.kv_capacity import check_capacity
from tools.run_experiment import validate_config


class PerformanceGuards(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "run-1"
        self.run.mkdir()
        self.jobs = Jobs(self.root)
        override = patch("app.main.jobs", self.jobs)
        override.start()
        self.addCleanup(override.stop)
        self.client = TestClient(app)

    def packet(self, name, start, wall=1000):
        return EbpfBatch(run_id=self.run.name, batch_id=name, collector_id="managed",
                         clock={"wall_ns": wall, "monotonic_ns": 100},
                         scope="target_threads", target_tids=[42], window_start_ns=start,
                         window_end_ns=start+10, dropped_events=0,
                         events=[dict(metric="blocked", timestamp_ns=start+1, tid=42,
                                      value=100, unit="ns")])

    def test_batch_index_checks_both_neighbours_and_restarts(self):
        def add(name, start, wall=1000):
            return integrations.accept(self.run, "ebpf", self.packet(name, start, wall))
        with patch.object(integrations, "_iter_receipts", wraps=integrations._iter_receipts) as scan:
            for i in reversed(range(40)):
                add(f"b{i}", 100 + i*20)
            self.assertEqual(scan.call_count, 1)
            self.assertTrue(add("b0", 100)["duplicate"])
            add("gap", 110)
            for start in (99, 109, 111, 129):
                with self.assertRaises(FileExistsError):
                    add(f"conflict{start}", start)
            # Same absolute interval, different monotonic anchor.
            with self.assertRaises(FileExistsError):
                add("clock", 200, 900)
            integrations._index.cache_clear()
            with self.assertRaises(FileExistsError):
                add("persisted", 110)
            self.assertEqual(scan.call_count, 2)
        summary = integrations.summarize(self.run)["sources"]["ebpf"]
        self.assertEqual((summary["event_count"], summary["batch_count"]), (41, 41))
        self.assertEqual(summary["groups"][0]["dropped_events"], 0)
        self.assertEqual(summary["groups"][0]["metrics"]["blocked"]["total_duration_ns"], 4100)

    def test_index_never_reserves_failed_write(self):
        packet = self.packet("failed", 100)
        with patch.object(Path, "replace", side_effect=OSError("write failure")):
            with self.assertRaises(OSError):
                integrations.accept(self.run, "ebpf", packet)
        self.assertFalse(integrations.accept(self.run, "ebpf", packet)["duplicate"])

    def test_incremental_history_partial_record_and_replacement(self):
        path = self.run / "snapshots.jsonl"
        def line(i):
            return json.dumps({"timestamp": i, "kv":{"usage_ratio": 0, "labels":"x"*800}}) + "\n"
        path.write_text("".join(line(i) for i in range(300)) + '{"timestamp":')
        rows = recent_snapshots(path)
        self.assertEqual((len(rows), rows[0]["timestamp"], rows[-1]["timestamp"]), (180, 120, 299))
        with path.open("a") as f:
            f.write('300}\ninvalid\n')
        with patch("app.monitor_data.json.loads", wraps=json.loads) as parse:
            self.assertEqual(recent_snapshots(path)[-1]["timestamp"], 300)
            self.assertEqual(recent_snapshots(path)[-1]["timestamp"], 300)
            self.assertEqual(parse.call_count, 2)
        path.write_text(line(301))
        self.assertEqual([r["timestamp"] for r in recent_snapshots(path)], [301])
        replacement = path.with_suffix(".next")
        replacement.write_text(line(302))
        replacement.replace(path)
        self.assertEqual([r["timestamp"] for r in recent_snapshots(path)], [302])
        points = compact_samples(rows)
        self.assertEqual(len(points), 80)
        self.assertEqual(points[0]["kv"]["usage_ratio"], 0)
        self.assertNotIn("labels", points[0]["kv"])
        self.assertEqual(points[-1], rows[-1])
        self.assertIn("labels", rows[-2]["kv"])

    def test_dashboard_does_not_leak_full_manifests_or_reuse_stale_status(self):
        path = self.run / "manifest.json"
        cfg = dict(policy="gpu_only", sample_interval_ms=250, requests=100, monitoring_profile={"extra":"x"*5000})
        path.write_text(json.dumps(dict(run_id=self.run.name, status="completed", config=cfg)))
        first = self.client.get("/api/v1/monitor/overview").json()["runs"][0]
        self.assertEqual(first["status"], "completed")
        self.assertNotIn("monitoring_profile", first["config"])
        path.write_text(json.dumps(dict(run_id=self.run.name, status="failed", config=cfg)))
        self.assertEqual(self.jobs.list()[0]["status"], "failed")
        records = [dict(timestamp=i, kv={"usage_ratio":.5}) for i in range(200)]
        (self.run / "snapshots.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
        url = "/api/v1/runs/run-1/history"
        self.assertEqual(len(self.client.get(url).json()["samples"]), 180)
        self.assertEqual(len(self.client.get(url+"?compact=true").json()["samples"]), 80)
        stream = self.client.get("/api/v1/events/stream?dashboard=true&max_events=1")
        self.assertEqual(json.loads(stream.text.split("data: ")[1])["overview"]["runs"][0]["status"], "failed")

    def test_snapshot_and_heartbeat_need_only_one_sample(self):
        monitor = Monitor()
        with patch("app.main.monitor", monitor), patch.object(monitor, "get_history", side_effect=AssertionError):
            self.assertEqual(self.client.get("/api/v1/snapshot").status_code, 503)
            monitor.history.extend([{"timestamp": 1}, {"timestamp": 2}])
            self.assertEqual(self.client.get("/api/v1/snapshot").json(), {"timestamp": 2})
            stream = self.client.get("/api/v1/events/stream?max_events=1")
            event = json.loads(stream.text.split("data: ")[1])
            self.assertEqual((event["sample_count"], event["latest_sample"]), (2, {"timestamp": 2}))

    def test_direct_answer_workload_preserves_request_order_and_prefixes(self):
        def prefixes(name):
            cases = load_cases(Path(__file__).resolve().parents[1] / "workloads" / name)
            return [(c["id"], c["messages"][-1]["content"].rsplit("\n", 1)[0]) for c in cases]
        self.assertEqual(prefixes("kv-reuse-pressure.jsonl"), prefixes("kv-reuse-strict.jsonl"))

    def test_disabling_thinking_is_opt_in_and_part_of_comparability(self):
        base = validate_config({}, check_paths=False)
        self.assertNotIn("disable_thinking", base)
        with self.assertRaises(ValueError):
            validate_config({"disable_thinking": "false"}, check_paths=False)
        self.assertNotEqual(_comparability_group(base)[0], _comparability_group(dict(base,disable_thinking=True))[0])
        for disable in (False, True):
            with patch("urllib.request.urlopen", return_value=io.BytesIO(b"")) as post:
                request_one("http://localhost", "fixture", {"id":"a", "messages":[]},
                            0, 64, 2, disable_thinking=disable)
                cfg = json.loads(post.call_args.args[0].data)
                expected = {"enable_thinking":False} if disable else None
                self.assertEqual(cfg.get("chat_template_kwargs"), expected)

    def test_capacity_preflight_is_nonblocking_for_parallel_pressure(self):
        (self.run/"config.json").write_text('{"model_type":"qwen3"}')
        (self.run/"tokenizer_config.json").write_text("{}")
        cfg = dict(model_path=str(self.run),requests=100,concurrency=4,max_num_seqs=4,
                   gpu_kv_blocks=129,max_model_len=2048,max_tokens=512)
        with patch.object(self.jobs, "models", return_value=[str(self.run)]), patch(
                "tools.kv_capacity._longest", return_value=((353, "revisit"), [])) as longest:
            reply = self.client.post("/api/v1/kv-capacity", json=cfg)
            self.assertEqual(reply.status_code, 200, reply.text)
            self.assertEqual(reply.json()["estimated_blocks"], 221)
            self.assertIn("不超过 2", reply.json()["warning"])
            cfg.update(max_tokens=64,disable_thinking=True)
            self.assertFalse(check_capacity(validate_config(cfg))["warning"])
            self.assertIs(longest.call_args.args[-1], True)
            self.assertIsNone(self.jobs.reservation)
            cfg["workload_path"] = str(self.root / "outside.jsonl")
            self.assertEqual(self.client.post("/api/v1/kv-capacity", json=cfg).status_code, 422)
