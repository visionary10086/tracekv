import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.decisions import build_optimization_report_view, optimization_progress
from app.main import app
from tools.kv_capacity import check_capacity


class DemoTests(unittest.TestCase):
    def test_self_contained_case(self):
        page = TestClient(app).get("/demo")
        self.assertEqual(page.status_code, 200)
        self.assertNotIn("<script src=", page.text)
        self.assertNotIn("fetch(", page.text)
        data = json.loads(page.text.split('<script type="application/json" id="data">')[1].split("</script>")[0])
        self.assertEqual(data["windows"]["gpu_only"]["first"], "cpu_lru")
        self.assertEqual(data["outcome"], "rollback")
        self.assertEqual(len(data["pairs"]), 3)
        for pair in data["pairs"]:
            a, b = pair["a"], pair["b"]
            self.assertAlmostEqual(pair["gain"], (a[1] - b[1]) / a[1] * 100)
            self.assertLess(pair["gain"], 0)
            self.assertGreater(b[3], a[3])
            self.assertEqual(pair["matched"], 100)

    def test_check_workload_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            (model / "config.json").write_text('{"model_type":"qwen2"}')
            (model / "tokenizer_config.json").write_text("{}")
            cfg = dict(model_path=tmp, workload_path=tmp, requests=100, warmup=1, max_tokens=4,
                       max_model_len=512, gpu_kv_blocks=33)
            with patch("tools.kv_capacity._longest", return_value=((374, "pressure-2"), [])):
                check_capacity(cfg)
                with self.assertRaisesRegex(ValueError, "至少 57 块"):
                    check_capacity(dict(cfg, max_tokens=512, gpu_kv_blocks=12))
                with self.assertRaisesRegex(ValueError, "至少 378"):
                    check_capacity(dict(cfg, max_model_len=377))
            (model / "config.json").write_text(json.dumps(dict(
                model_type="qwen3", hidden_size=4096, num_hidden_layers=36, torch_dtype="float16",
                quantization_config=dict(quant_method="awq", bits=4))))
            with self.assertRaisesRegex(ValueError, "129 块"):
                check_capacity(dict(cfg, gpu_kv_blocks=64, max_model_len=2048))

    def test_no_round_and_cancelled(self):
        for status in ("cancelled", "paused", "interrupted", "failed"):
            self.assertEqual(optimization_progress({"status": status})["pct"], 0)
            partial = optimization_progress({"status": status, "rounds": [
                {"evaluated": False, "pairs": [{"order": ["baseline", "candidate"], "baseline": {}}]}]})
            self.assertLess(partial["pct"], 100)
            self.assertEqual(partial["round_fraction"], .5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".optimizations/opt-demo/history.json"
            path.parent.mkdir(parents=True)
            for status, stop, expected in [("completed", "time_budget_reached", "证据不足，尚未完成对照"),
                                           ("cancelled", "user_cancelled", "未执行对照 · 已取消")]:
                path.write_text(json.dumps(dict(status=status, optimization_id="opt-demo", rounds=[], runs=[],
                                                best_config={}, options={"threshold": 7}, stop_reason=stop)))
                report = build_optimization_report_view(Path(tmp), "opt-demo")
                self.assertEqual(report["round_progress"]["minimum_ttft_gain_pct"], 7)
                self.assertEqual(report["basic"]["final_decision"]["label"], expected)
