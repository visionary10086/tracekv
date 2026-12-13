import json
from pathlib import Path
import tempfile
import unittest

from app.integrations import accept
from contracts.platform import EbpfBatch
from tools.run_experiment import analyze, append_json, write_json


class CrossLayerTests(unittest.TestCase):
    def test_calibrated_target_events_join_only_matching_window(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "run-test"
            out.mkdir()
            manifest = {"run_id": out.name, "status": "completed", "measurement_seconds": 3,
                        "measurement_started_at_utc": "1970-01-01T00:00:01Z",
                        "measurement_finished_at_utc": "1970-01-01T00:00:04Z",
                        "config": {"policy": "gpu_only", "requests": 1, "sample_interval_ms": 1000}}
            write_json(out / "manifest.json", manifest)
            append_json(out / "snapshots.jsonl", {"timestamp": "1970-01-01T00:00:01.1Z", "window_ms": 1000,
                        "gpu": {}, "system": {}, "kv": {"usage_ratio": .96, "prefix_hit_ratio": None},
                        "sources": {"kv": "vllm"}})
            packet = EbpfBatch(run_id=out.name, batch_id="one", collector_id="external",
                               clock={"monotonic_ns": 100, "wall_ns": 1000000000},
                               scope="target_threads", target_tids=[42], window_start_ns=100, window_end_ns=3000000010,
                               events=[{"metric": "runnable_wait", "timestamp_ns": ns, "tid": 42, "value": 12000000}
                                       for ns in (101, 2000000000)])
            for batch, changes in [("host", {"scope": "system"}), ("fixture", {"synthetic": True})]:
                accept(out, "ebpf", packet.model_copy(update=dict(changes, batch_id=batch)))
            self.assertEqual(analyze(out)["diagnosis"]["cross_layer"]["findings"], [])
            accept(out, "ebpf", packet)
            result = analyze(out)["diagnosis"]["cross_layer"]
            self.assertEqual(result["status"], "co_observed")
            self.assertEqual(len(result["findings"]), 1)
            kernel = result["findings"][0]["evidence"]["kernel"]
            self.assertEqual([(x["batch_id"], x["value_ms"]) for x in kernel], [("one", 12)])
            self.assertIn("ttft", result["missing"])
            self.assertEqual(result["aligned_windows"], 0)
            self.assertEqual(json.loads((out / "diagnosis_record.json").read_text())["cross_layer"], result)
            append_json(out / "requests.jsonl", {"request_id": 7, "success": True, "ttft_ms": 50,
                        "started_at_utc": "1970-01-01T00:00:01Z", "finished_at_utc": "1970-01-01T00:00:01.2Z"})
            from app.cross_layer import correlate
            aligned = correlate(out, manifest, {"profile": {"thresholds": {"gpu_pressure_ratio": .9}}})
            self.assertEqual(aligned["aligned_windows"], 1)
            self.assertEqual(aligned["findings"][0]["evidence"]["requests"], [{"request_id": 7, "ttft_ms": 50}])

    def test_managed_batch_and_its_raw_file_count_once(self):
        from app.timeline import build

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_json(out / "manifest.json", {"status": "completed", "phase": "finished"})
            write_json(out / "sched_summary.json", {"start_wall_ns": 1000, "start_monotonic_ns": 100})
            event = {"metric": "runnable_wait", "timestamp_ns": 120, "tid": 42, "value": 10}
            append_json(out / "sched_events.jsonl", dict(event, is_target=True))
            self.assertEqual(build(out)["total_events"], 1)
            accept(out, "ebpf", EbpfBatch(run_id=out.name, collector_id="managed-full-telemetry-v1",
                   batch_id="managed-000000", clock={"wall_ns": 1000, "monotonic_ns": 100},
                   target_tids=[42], scope="target_threads", window_start_ns=100, window_end_ns=200,
                   events=[event]))
            events = build(out)["events"]
            self.assertEqual([row["data"]["batch_id"] for row in events], ["managed-000000"])
