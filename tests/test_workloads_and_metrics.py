import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tools.benchmark import load_cases, request_one, summarize
from tools.validation_workloads import (
    REPRESENTATIVE_WORKLOAD_SPECS,
    validate_workload,
    workload_category,
)


WORKLOADS_DIR = Path(__file__).resolve().parents[1] / "workloads"


class WorkloadsAndMetricsTests(unittest.TestCase):
    def test_five_new_workloads_load_and_validate(self):
        expected_files = {
            "gen-normal-chat.jsonl": ("normal_generation", 24),
            "gen-multiturn.jsonl": ("multiturn", 24),
            "kv-hotspot-revisit.jsonl": ("hotspot_revisit", 40),
            "kv-seq-scan.jsonl": ("sequential_scan", 40),
            "kv-hotspot-shift.jsonl": ("hotspot_shift", 40),
        }
        self.assertEqual(set(REPRESENTATIVE_WORKLOAD_SPECS.keys()), set(expected_files.keys()))

        for filename, (expected_cat, min_count) in expected_files.items():
            path = WORKLOADS_DIR / filename
            self.assertTrue(path.is_file(), f"Missing workload file: {path}")
            cases = load_cases(path)
            self.assertGreaterEqual(len(cases), min_count)
            ids = [c["id"] for c in cases]
            self.assertEqual(len(ids), len(set(ids)), f"Duplicate IDs in {filename}")
            for case in cases:
                self.assertTrue(case["messages"])
                for msg in case["messages"]:
                    self.assertIn(msg["role"], ("system", "user", "assistant"))
                    self.assertIsInstance(msg["content"], str)
                    self.assertTrue(msg["content"].strip())

            meta = validate_workload(path)
            self.assertEqual(meta["category"], expected_cat)
            self.assertEqual(meta["case_count"], len(cases))

        # gen-normal-chat.jsonl must not contain "Reply with exactly OK"
        normal_text = (WORKLOADS_DIR / "gen-normal-chat.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("Reply with exactly OK", normal_text)

        # gen-multiturn.jsonl must include shared system prompts and growing assistant history
        mt_cases = load_cases(WORKLOADS_DIR / "gen-multiturn.jsonl")
        self.assertTrue(all(c["messages"][0]["role"] == "system" for c in mt_cases))
        self.assertTrue(any(
            any(m["role"] == "assistant" for m in c["messages"]) and len(c["messages"]) >= 5
            for c in mt_cases
        ))

    def test_workload_category_classification(self):
        self.assertEqual(workload_category(WORKLOADS_DIR / "kv-handbook-wide.jsonl"), "short_probe")
        self.assertEqual(workload_category(WORKLOADS_DIR / "gen-normal-chat.jsonl"), "normal_generation")
        self.assertEqual(workload_category(WORKLOADS_DIR / "gen-multiturn.jsonl"), "multiturn")
        self.assertEqual(workload_category(WORKLOADS_DIR / "kv-hotspot-revisit.jsonl"), "hotspot_revisit")
        self.assertEqual(workload_category(WORKLOADS_DIR / "kv-seq-scan.jsonl"), "sequential_scan")
        self.assertEqual(workload_category(WORKLOADS_DIR / "kv-hotspot-shift.jsonl"), "hotspot_shift")
        self.assertEqual(workload_category(Path("custom-unknown.jsonl")), "general")

    def test_summarize_new_metrics_normal_and_short_probe(self):
        normal_records = [
            {
                "success": True,
                "ttft_ms": 40.0,
                "e2e_ms": 320.0,
                "prompt_tokens": 120,
                "completion_tokens": 60,
                "finish_reason": "stop",
                "output_text": "KV Cache stores previous key and value projections.",
                "client_tpot_estimate_ms": 4.5,
                "inter_content_chunk_gaps_ms": [4.0, 5.0],
            },
            {
                "success": True,
                "ttft_ms": 50.0,
                "e2e_ms": 350.0,
                "prompt_tokens": 180,
                "completion_tokens": 80,
                "finish_reason": "stop",
                "output_text": "<think>reasoning</think>Complete answer here.",
                "client_tpot_estimate_ms": 4.0,
                "inter_content_chunk_gaps_ms": [3.5, 4.5],
            },
            {
                "success": True,
                "ttft_ms": 55.0,
                "e2e_ms": 400.0,
                "prompt_tokens": 150,
                "completion_tokens": 40,
                "finish_reason": "stop",
                "output_text": "<think>truncated reasoning without closing tag",
                "client_tpot_estimate_ms": 5.0,
                "inter_content_chunk_gaps_ms": [5.0],
            },
            {
                "success": True,
                "ttft_ms": 45.0,
                "e2e_ms": 500.0,
                "prompt_tokens": 150,
                "completion_tokens": 64,
                "finish_reason": "length",
                "output_text": "Cut off due to max tokens",
                "client_tpot_estimate_ms": 6.0,
                "inter_content_chunk_gaps_ms": [6.0],
            },
        ]
        summary = summarize(normal_records, 2.0)
        self.assertAlmostEqual(summary["avg_prompt_tokens"], 150.0)
        self.assertAlmostEqual(summary["avg_completion_tokens"], 61.0)
        self.assertAlmostEqual(summary["output_completeness_rate"], 0.5)
        self.assertFalse(summary["is_short_probe_like"])

        short_records = [
            {
                "success": True,
                "ttft_ms": 30.0,
                "e2e_ms": 35.0,
                "prompt_tokens": 300,
                "completion_tokens": 2,
                "finish_reason": "stop",
                "output_text": "OK",
            },
            {
                "success": True,
                "ttft_ms": 32.0,
                "e2e_ms": 38.0,
                "prompt_tokens": 320,
                "completion_tokens": 2,
                "finish_reason": "stop",
                "output_text": "OK",
            },
        ]
        short_summary = summarize(short_records, 1.0)
        self.assertAlmostEqual(short_summary["avg_prompt_tokens"], 310.0)
        self.assertAlmostEqual(short_summary["avg_completion_tokens"], 2.0)
        self.assertAlmostEqual(short_summary["output_completeness_rate"], 1.0)
        self.assertTrue(short_summary["is_short_probe_like"])

    def test_summarize_empty_and_malformed_records(self):
        empty = summarize([], 0.0)
        self.assertIsNone(empty["avg_prompt_tokens"])
        self.assertIsNone(empty["avg_completion_tokens"])
        self.assertIsNone(empty["output_completeness_rate"])
        self.assertIsNone(empty["is_short_probe_like"])

        failed_only = [
            {"success": False, "e2e_ms": 100.0, "error": "timeout"},
            {"success": True, "ttft_ms": None, "e2e_ms": 120.0, "prompt_tokens": None,
             "completion_tokens": None, "finish_reason": "stop", "output_text": "   "},
        ]
        partial = summarize(failed_only, 1.0)
        self.assertIsNone(partial["avg_prompt_tokens"])
        self.assertIsNone(partial["avg_completion_tokens"])
        self.assertAlmostEqual(partial["output_completeness_rate"], 0.0)
        self.assertIsNone(partial["is_short_probe_like"])

    def test_request_one_sampling_params_passthrough(self):
        captured_payloads = []

        class FakeResponse(io.BytesIO):
            def __enter__(self):
                return self
            def __exit__(self, *args):
                self.close()

        sse_body = (
            'data: {"choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":10,"completion_tokens":5}}\n\n'
            'data: [DONE]\n\n'
        ).encode("utf-8")

        def fake_urlopen(req, timeout=None):
            captured_payloads.append(json.loads(req.data.decode("utf-8")))
            return FakeResponse(sse_body)

        item = {"id": "p1", "messages": [{"role": "user", "content": "Hi"}]}
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            r_default = request_one("http://127.0.0.1:8000", "m", item, 0, 32, 10)
            r_custom = request_one(
                "http://127.0.0.1:8000", "m", item, 1, 32, 10, temperature=0.7, top_p=0.9
            )

        self.assertTrue(r_default["success"])
        self.assertTrue(r_custom["success"])
        self.assertEqual(captured_payloads[0]["temperature"], 0)
        self.assertNotIn("top_p", captured_payloads[0])
        self.assertEqual(captured_payloads[1]["temperature"], 0.7)
        self.assertEqual(captured_payloads[1]["top_p"], 0.9)


if __name__ == "__main__":
    unittest.main()
