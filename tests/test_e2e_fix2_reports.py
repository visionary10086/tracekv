"""Offline unit tests for Fix-2: decision views, workload probe detection, and report rendering."""
import json
from pathlib import Path
import tempfile
import unittest

from app.decisions import (
    build_comparison_decision_record,
    build_comparison_report_view,
    build_optimization_report_view,
    build_run_decision_record,
    build_run_report_view,
    load_comparison_decision_record,
    write_decision_record,
)
from tools.report import comparison_report, optimization_report, run_report
from tools.run_experiment import validate_config, write_json
from tools.validation_workloads import workload_category

ROOT = Path(__file__).resolve().parents[1]


class Fix2DecisionAndReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def _make_run(
        self,
        run_id: str,
        *,
        workload_path: str | None = None,
        max_tokens: int = 128,
        slo: dict | None = None,
        avg_comp: float = 48.0,
        completeness_rate: float = 1.0,
        is_short_probe_like: bool = False,
        summary_extra: dict | None = None,
    ) -> Path:
        out = self.root / run_id
        out.mkdir(parents=True, exist_ok=True)
        cfg = validate_config({
            "model_path": str(self.root),
            "workload_path": workload_path or str(ROOT / "workloads/gen-normal-chat.jsonl"),
            "policy": "gpu_only",
            "gpu_policy": "gpu_lru",
            "gpu_kv_blocks": 64,
            "cpu_kv_blocks": 0,
            "requests": 12,
            "concurrency": 2,
            "max_tokens": max_tokens,
            "sample_interval_ms": 1000,
        }, check_paths=False)
        write_json(out / "manifest.json", {
            "schema_version": 1,
            "run_id": run_id,
            "status": "completed",
            "phase": "finished",
            "created_at_utc": "2026-12-21T13:00:00Z",
            "finished_at_utc": "2026-12-21T13:01:00Z",
            "config": cfg,
            "recorded_requests": 12,
            "sources": {"system": {"status": "ok"}, "gpu": {"status": "ok"}, "kv": {"status": "ok"}},
        })
        summary = {
            "requests": 12,
            "successful_requests": 12,
            "failed_requests": 0,
            "client_ttft_ms_p50": 18.123456789,
            "client_ttft_ms_p95": 233.5432198765432,
            "client_e2e_ms_p50": 95.987654321,
            "client_e2e_ms_p95": 312.61894955015305,
            "client_tpot_estimate_ms_p50": 6.23456,
            "client_tpot_estimate_ms_p95": 8.56789,
            "successful_output_tokens_per_second": 62.54321987654,
            "successful_requests_per_second": 2.5123456,
            "avg_prompt_tokens": 128.0,
            "avg_completion_tokens": avg_comp,
            "output_completeness_rate": completeness_rate,
            "is_short_probe_like": is_short_probe_like,
            "output_completeness": {"total": 12, "successful": 12, "incomplete": 0 if completeness_rate == 1.0 else 12, "all_complete": completeness_rate == 1.0},
            "slo": slo or {"configured": False, "passed": 0, "violation": 0, "unknown": 0, "planned_requests": 12, "goodput_requests_per_second": None},
        }
        if summary_extra:
            summary.update(summary_extra)
        write_json(out / "request_summary.json", summary)
        return out

    # --- BUG-A-11 & BUG-A-04 ---
    def test_single_run_observed_and_slo_violation_semantics(self):
        # 1. Ordinary single run -> single_run_observed
        r_ok = self._make_run("run-normal-ok")
        manifest = json.loads((r_ok / "manifest.json").read_text(encoding="utf-8"))
        summary = json.loads((r_ok / "request_summary.json").read_text(encoding="utf-8"))
        rec = build_run_decision_record(r_ok, manifest, summary)
        fd = rec["final_decision"]
        self.assertEqual(fd["decision"], "single_run_observed")
        self.assertEqual(fd["label"], "单次观测完成（未进行策略对照）")
        self.assertEqual(fd["next_action"], "observe")
        self.assertIn("不包含策略对照", fd["summary"])

        view_ok = build_run_report_view(r_ok)
        self.assertEqual(view_ok["basic"]["final_decision"]["decision"], "single_run_observed")
        self.assertEqual(view_ok["loop_stages"]["evaluate"]["status"], "keep")

        # 2. 12/12 SLO violated (passed == 0) -> single_run_slo_violation + critical issue
        r_slo_all = self._make_run(
            "run-slo-all-fail",
            slo={"configured": True, "passed": 0, "violation": 12, "unknown": 0, "planned_requests": 12, "goodput_requests_per_second": 0.0},
        )
        m_all = json.loads((r_slo_all / "manifest.json").read_text(encoding="utf-8"))
        s_all = json.loads((r_slo_all / "request_summary.json").read_text(encoding="utf-8"))
        rec_all = build_run_decision_record(r_slo_all, m_all, s_all)
        self.assertEqual(rec_all["final_decision"]["decision"], "single_run_slo_violation")
        self.assertEqual(rec_all["final_decision"]["label"], "SLO 越限，需调整配置")
        self.assertEqual(rec_all["final_decision"]["next_action"], "tune_for_slo")
        self.assertIn("12 / 12", rec_all["final_decision"]["summary"])
        self.assertIn("达标 0 条", rec_all["final_decision"]["summary"])

        view_all = build_run_report_view(r_slo_all)
        slo_issues = [i for i in view_all["issues"] if i["source"] == "slo"]
        self.assertEqual(len(slo_issues), 1)
        self.assertEqual(slo_issues[0]["severity"], "critical")
        self.assertEqual(view_all["loop_stages"]["evaluate"]["status"], "regression")

        # 3. >= 50% SLO violated -> critical; < 50% -> warning
        r_slo_half = self._make_run(
            "run-slo-half",
            slo={"configured": True, "passed": 6, "violation": 6, "unknown": 0, "planned_requests": 12, "goodput_requests_per_second": 1.0},
        )
        view_half = build_run_report_view(r_slo_half)
        self.assertEqual([i for i in view_half["issues"] if i["source"] == "slo"][0]["severity"], "critical")

        r_slo_minor = self._make_run(
            "run-slo-minor",
            slo={"configured": True, "passed": 10, "violation": 2, "unknown": 0, "planned_requests": 12, "goodput_requests_per_second": 2.0},
        )
        view_minor = build_run_report_view(r_slo_minor)
        self.assertEqual([i for i in view_minor["issues"] if i["source"] == "slo"][0]["severity"], "warning")
        self.assertEqual(view_minor["basic"]["final_decision"]["decision"], "single_run_slo_violation")

    # --- BUG-B-09 ---
    def test_optimization_output_protection_populates_issues(self):
        def write_opt(task_id: str, extra: dict):
            folder = self.root / ".optimizations" / task_id
            folder.mkdir(parents=True, exist_ok=True)
            write_json(folder / "history.json", {
                "schema_version": 2,
                "optimization_id": task_id,
                "status": "completed",
                "max_rounds": 1,
                "options": {"max_rounds": 1, "repetitions": 1, "budgets": [72], "threshold": 5},
                "best_config": {
                    "policy": "gpu_only", "gpu_policy": "gpu_lru", "gpu_kv_blocks": 64,
                    "cpu_kv_blocks": 0, "trace_profile": "sampling", "max_tokens": 32,
                    "workload_path": str(ROOT / "workloads/smoke.jsonl"),
                },
                "rounds": [],
                "runs": [],
                **extra,
            })

        # Blocked with 0% completeness -> critical issue
        write_opt("opt-prot-crit", {
            "stop_reason": "output_incomplete_or_truncated",
            "diagnostics": [{"kind": "output_protection_blocked", "source_run_id": "r1", "mutated": False}],
            "initial": {
                "run_id": "r1",
                "config": {
                    "policy": "gpu_only", "gpu_policy": "gpu_lru", "gpu_kv_blocks": 64,
                    "cpu_kv_blocks": 0, "trace_profile": "sampling", "max_tokens": 32,
                    "workload_path": str(ROOT / "workloads/smoke.jsonl"),
                },
                "request_summary": {"avg_completion_tokens": 32.0, "output_completeness_rate": 0.0, "is_short_probe_like": False},
            },
        })
        v_crit = build_optimization_report_view(self.root, "opt-prot-crit")
        self.assertEqual(len(v_crit["issues"]), 1)
        iss = v_crit["issues"][0]
        self.assertEqual(iss["severity"], "critical")
        self.assertEqual(iss["source"], "output_protection")
        self.assertEqual(iss["title"], "模型输出保护已拦截（输出不完整或被截断）")
        self.assertIn("0.0%", iss["detail"])
        self.assertIn("max_tokens", iss["detail"])
        self.assertIn("未自动改写", iss["detail"])

        # Stop reason with 75% completeness -> warning issue
        write_opt("opt-prot-warn", {
            "stop_reason": "output_incomplete_or_truncated",
            "diagnostics": [],
            "initial": {
                "run_id": "r2",
                "config": {
                    "policy": "gpu_only", "gpu_policy": "gpu_lru", "gpu_kv_blocks": 64,
                    "cpu_kv_blocks": 0, "trace_profile": "sampling", "max_tokens": 64,
                    "workload_path": str(ROOT / "workloads/gen-normal-chat.jsonl"),
                },
                "request_summary": {"avg_completion_tokens": 50.0, "output_completeness_rate": 0.75},
            },
        })
        v_warn = build_optimization_report_view(self.root, "opt-prot-warn")
        self.assertEqual(len(v_warn["issues"]), 1)
        self.assertEqual(v_warn["issues"][0]["severity"], "warning")
        self.assertEqual(v_warn["issues"][0]["source"], "output_protection")

        # Clean optimization -> empty issues
        write_opt("opt-clean", {"stop_reason": "candidates_exhausted", "diagnostics": []})
        v_clean = build_optimization_report_view(self.root, "opt-clean")
        self.assertEqual(v_clean["issues"], [])

    # --- BUG-B-06 ---
    def test_smoke_workload_classification_and_short_probe_detection(self):
        self.assertEqual(workload_category(ROOT / "workloads/smoke.jsonl"), "short_probe")
        self.assertEqual(workload_category(Path("my-smoke-check.jsonl")), "short_probe")
        self.assertEqual(workload_category(ROOT / "workloads/gen-normal-chat.jsonl"), "normal_generation")
        self.assertEqual(workload_category(ROOT / "workloads/gen-multiturn.jsonl"), "multiturn")

        # Run report view on smoke.jsonl with avg_comp=32 and saved is_short_probe_like=False
        r_smoke = self._make_run(
            "run-smoke",
            workload_path=str(ROOT / "workloads/smoke.jsonl"),
            max_tokens=32,
            avg_comp=32.0,
            completeness_rate=0.0,
            is_short_probe_like=False,
        )
        v_smoke = build_run_report_view(r_smoke)
        self.assertEqual(v_smoke["basic"]["workload_category"], "short_probe")
        self.assertIs(v_smoke["basic"]["is_short_probe_like"], True)

        # Custom general workload with max_tokens=32 and completeness=0.0 -> short_probe_like=True
        r_trunc = self._make_run(
            "run-custom-trunc",
            workload_path=str(self.root / "custom-prompts.jsonl"),
            max_tokens=32,
            avg_comp=32.0,
            completeness_rate=0.0,
            is_short_probe_like=False,
        )
        v_trunc = build_run_report_view(r_trunc)
        self.assertEqual(v_trunc["basic"]["workload_category"], "general")
        self.assertIs(v_trunc["basic"]["is_short_probe_like"], True)

        # Optimization report view on smoke.jsonl -> short_probe_like=True
        opt_dir = self.root / ".optimizations" / "opt-smoke"
        opt_dir.mkdir(parents=True, exist_ok=True)
        write_json(opt_dir / "history.json", {
            "schema_version": 2,
            "optimization_id": "opt-smoke",
            "status": "completed",
            "max_rounds": 1,
            "options": {"max_rounds": 1, "repetitions": 1, "budgets": [72], "threshold": 5},
            "best_config": {
                "policy": "gpu_only", "gpu_policy": "gpu_lru", "gpu_kv_blocks": 64,
                "cpu_kv_blocks": 0, "trace_profile": "sampling", "max_tokens": 32,
                "workload_path": str(ROOT / "workloads/smoke.jsonl"),
            },
            "initial": {
                "run_id": "run-smoke",
                "config": {
                    "policy": "gpu_only", "gpu_policy": "gpu_lru", "gpu_kv_blocks": 64,
                    "cpu_kv_blocks": 0, "trace_profile": "sampling", "max_tokens": 32,
                    "workload_path": str(ROOT / "workloads/smoke.jsonl"),
                },
                "request_summary": {"avg_completion_tokens": 32.0, "output_completeness_rate": 0.0, "is_short_probe_like": False},
            },
            "rounds": [],
            "runs": [],
            "stop_reason": "output_incomplete_or_truncated",
        })
        v_opt_smoke = build_optimization_report_view(self.root, "opt-smoke")
        self.assertEqual(v_opt_smoke["basic"]["workload_category"], "short_probe")
        self.assertIs(v_opt_smoke["basic"]["is_short_probe_like"], True)

    # --- BUG-A-09 & BUG-B-08 ---
    def test_reports_clean_floats_none_overhead_table_and_output_similarity(self):
        # 1. Single run report
        r = self._make_run("run-fmt")
        manifest = json.loads((r / "manifest.json").read_text(encoding="utf-8"))
        summary = json.loads((r / "request_summary.json").read_text(encoding="utf-8"))
        monitoring = {
            "findings": [
                {
                    "id": "offload_cost",
                    "name": "CPU 回读成本偏高",
                    "status": "insufficient_data",
                    "applicable": False,
                    "conditions": [{"metric": "reload_ms_p95", "value": None, "observations": 0, "op": "ge", "threshold": 50.0}],
                },
                {
                    "id": "cache_churn",
                    "name": "CPU 缓存淘汰与低复用",
                    "status": "insufficient_data",
                    "applicable": False,
                    "conditions": [
                        {"metric": "cpu_occupancy_peak", "value": None, "observations": 0, "op": "ge", "threshold": 0.85},
                        {"metric": "prefix_hit_ratio", "value": 0.3333333333333333, "observations": 5, "op": "le", "threshold": 0.5},
                    ],
                },
            ],
            "next_detection": {"checks": []},
            "limitations": [],
            "papers": {},
        }
        run_report(r, manifest, {"summary": summary, "slo": summary["slo"], "kv_monitoring": monitoring, "diagnosis": {}})
        run_md = (r / "report.md").read_text(encoding="utf-8")
        run_html = (r / "report.html").read_text(encoding="utf-8")
        for text in (run_md, run_html):
            self.assertNotIn("None", text)
            self.assertNotIn("312.61894955015305", text)
            self.assertNotIn("233.5432198765432", text)
            self.assertIn("312.62", text)
            self.assertIn("233.54", text)
            self.assertIn("reload_ms_p95=—", text)
            self.assertIn("cpu_occupancy_peak=—", text)
            self.assertIn("prefix_hit_ratio=0.33", text)

        # 2. Optimization report
        opt_dir = self.root / ".optimizations" / "opt-fmt"
        opt_dir.mkdir(parents=True, exist_ok=True)
        opt_state = {
            "optimization_id": "opt-fmt",
            "status": "completed",
            "stop_reason": "candidates_exhausted",
            "options": {"max_runs": 10},
            "best_config": {
                "policy": "gpu_only", "gpu_policy": "gpu_lru", "gpu_kv_blocks": 33, "cpu_kv_blocks": 0,
                "workload_path": str(ROOT / "workloads/kv-hotspot-revisit.jsonl"),
            },
            "runs": [],
            "rounds": [{
                "round": 1,
                "evaluated": True,
                "outcome": "accept",
                "reason": "paired_ttft_gain_above_threshold",
                "pairs": [
                    {
                        "repeat": 1,
                        "output_acceptable": True,
                        "output_consistency_rate": 0.91,
                        "output_similarity_rate": 0.976,
                        "baseline": {
                            "run_id": "r-b1", "output_digest": "aaa", "config": {"concurrency": 1, "gpu_policy": "gpu_lru"},
                            "request_summary": {
                                "client_ttft_ms_p95": 24.123456789,
                                "client_e2e_ms_p95": 300.61894955015305,
                                "successful_output_tokens_per_second": 55.123456,
                                "successful_requests_per_second": 3.456789,
                                "slo": {"goodput_requests_per_second": None},
                            },
                        },
                        "candidate": {
                            "run_id": "r-c1", "output_digest": "bbb", "config": {"concurrency": 1, "gpu_policy": "gpu_lfu"},
                            "request_summary": {
                                "client_ttft_ms_p95": 20.123456789,
                                "client_e2e_ms_p95": 290.98765432109876,
                                "successful_output_tokens_per_second": 57.654321,
                                "successful_requests_per_second": 3.654321,
                                "slo": {"goodput_requests_per_second": None},
                            },
                        },
                    },
                    {
                        "repeat": 2,
                        "output_consistency_rate": 0.85,
                        "output_similarity_rate": 0.95,
                        "baseline": {
                            "run_id": "r-b2", "output_digest": "ccc", "config": {"concurrency": 1, "gpu_policy": "gpu_lru"},
                            "request_summary": {"client_ttft_ms_p95": 24.0, "client_e2e_ms_p95": 301.0},
                        },
                        "candidate": {
                            "run_id": "r-c2", "output_digest": "ddd", "config": {"concurrency": 1, "gpu_policy": "gpu_lfu"},
                            "request_summary": {"client_ttft_ms_p95": 21.0, "client_e2e_ms_p95": 295.0},
                        },
                    },
                ],
            }],
        }
        optimization_report(opt_dir, opt_state)
        opt_md = (opt_dir / "report.md").read_text(encoding="utf-8")
        opt_html = (opt_dir / "report.html").read_text(encoding="utf-8")
        for text in (opt_md, opt_html):
            self.assertNotIn("None", text)
            self.assertNotIn("300.61894955015305", text)
            self.assertNotIn("290.98765432109876", text)
            self.assertIn("300.62", text)
            self.assertIn("290.99", text)
            self.assertIn("是 (相似度 97.6%)", text)
            self.assertIn("是 (相似度 95.0%)", text)

    # --- BUG-A-08 & BUG-A-09 (comparison) ---
    def test_comparison_manual_decisions_passthrough_and_markdown_table(self):
        comp_dir = self.root / ".comparisons" / "cmp-test-1"
        comp_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "comparison_id": "cmp-test-1",
            "status": "completed",
            "created_at_utc": "2026-12-21T13:10:00Z",
            "finished_at_utc": "2026-12-21T13:20:00Z",
            "config": {
                "policies": ["gpu_only", "cpu_lru"],
                "trace_profiles": ["off", "sampling"],
                "repetitions": 2,
                "cpu_kv_blocks": 72,
                "effect_threshold_pct": 5,
                "base_config": {"gpu_policy": "gpu_lru", "gpu_kv_blocks": 64, "requests": 12},
            },
            "members": [
                {"repeat": 1, "policy": "gpu_only", "trace_profile": "off", "status": "completed", "run_id": "r1"},
                {"repeat": 1, "policy": "gpu_only", "trace_profile": "sampling", "status": "completed", "run_id": "r2"},
            ],
        }
        summary = {
            "comparison_id": "cmp-test-1",
            "status": "completed",
            "cells": {
                "gpu_only/off": {
                    "policy": "gpu_only", "trace_profile": "off", "completed": 2, "failed_or_interrupted": 0,
                    "successful_requests": 24, "comparison_result": "baseline", "slo_goodput_mean": None,
                    "descriptive_statistics": {
                        "client_ttft_ms_p95": {"mean": 31.85946967541895},
                        "client_e2e_ms_p95": {"mean": 210.12345678901234},
                        "client_tpot_estimate_ms_p95": {"mean": 5.6789123456789},
                    },
                },
                "gpu_only/sampling": {
                    "policy": "gpu_only", "trace_profile": "sampling", "completed": 2, "failed_or_interrupted": 0,
                    "successful_requests": 24, "comparison_result": "baseline", "slo_goodput_mean": None,
                    "descriptive_statistics": {
                        "client_ttft_ms_p95": {"mean": 32.11111111111111},
                        "client_e2e_ms_p95": {"mean": 215.98765432109876},
                        "client_tpot_estimate_ms_p95": {"mean": 5.7777777777777},
                    },
                },
            },
            "instrumentation_comparisons": [{
                "policy": "gpu_only",
                "profile": "sampling",
                "e2e_p95_relative_change_pct": 2.790834234234,
                "completed_rounds": 2,
                "baseline_rounds": 2,
            }],
            "identity_checks": {},
            "evaluation_rule": {"minimum_completed_rounds": 3, "minimum_successful_requests_per_round": 100},
            "limitations": [],
        }
        write_json(comp_dir / "manifest.json", manifest)
        write_json(comp_dir / "summary.json", summary)

        # Write decision-sampling.json on disk (fallback scan path)
        manual_dec = {
            "schema_version": 1,
            "decision_id": "cmp-test-1/sampling",
            "comparison_id": "cmp-test-1",
            "trace_profile": "sampling",
            "recorded_at_utc": "2026-12-21T13:25:00Z",
            "origin": "manual",
            "outcome": "rollback",
            "reason": "样本波动较大，手动回退",
            "candidate_policy": "cpu_lru",
        }
        write_json(comp_dir / "decision-sampling.json", manual_dec)

        rec = build_comparison_decision_record(manifest, summary, folder=comp_dir)
        self.assertIn("sampling", rec["manual_decisions"])
        self.assertEqual(rec["manual_decisions"]["sampling"]["outcome"], "rollback")

        # write_decision_record + load_comparison_decision_record preserve manual_decisions
        write_decision_record(comp_dir, rec)
        loaded = load_comparison_decision_record(comp_dir)
        self.assertIn("sampling", loaded["manual_decisions"])
        self.assertEqual(loaded["manual_decisions"]["sampling"]["reason"], "样本波动较大，手动回退")

        # build_comparison_report_view exposes manual_decisions at top level
        view = build_comparison_report_view(comp_dir, self.root)
        self.assertIn("sampling", view["manual_decisions"])
        self.assertEqual(view["manual_decisions"]["sampling"]["outcome"], "rollback")

        # comparison_report renders overhead table + manual decisions table without raw JSON or None
        comparison_report(comp_dir, manifest, summary)
        md = (comp_dir / "report.md").read_text(encoding="utf-8")
        html = (comp_dir / "report.html").read_text(encoding="utf-8")
        for text in (md, html):
            self.assertNotIn("None", text)
            self.assertNotIn("31.85946967541895", text)
            self.assertNotIn('"e2e_p95_relative_change_pct"', text)
            self.assertIn("31.86", text)
            self.assertIn("210.12", text)
            self.assertIn("215.99", text)
            self.assertIn("+2.79%", text)
            self.assertIn("人工决策记录", text)
            self.assertIn("rollback", text)
            self.assertIn("样本波动较大，手动回退", text)
            self.assertIn("2026-12-21T13:25:00Z", text)


if __name__ == "__main__":
    unittest.main()
