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
            self.assertEqual(json.loads((out / "diagnosis_record.json").read_text())["cross_layer"], result)
