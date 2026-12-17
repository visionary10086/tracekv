"""Security boundary, lifecycle recovery, and comparison degradation tests."""
import fcntl
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from collector.ebpf import ebpf_service
from collector.ebpf.probe_registry import PROFILES, select_probes, tracepoints


class EbpfSecurityAndLifecycleTests(unittest.TestCase):
    def test_unregistered_probe_set_rejected(self):
        src = (Path(__file__).resolve().parents[1] / "collector/ebpf/telemetry_full.bt").read_text(encoding="utf-8")
        for bad in ("custom", "all", "../evil", ""):
            with self.assertRaises(ValueError):
                tracepoints(bad)
            with self.assertRaises(ValueError):
                select_probes(src, bad)
            with self.assertRaises(ValueError):
                ebpf_service.program(src, 1000, 1234, bad)
        # All registered profiles must compile-select cleanly
        for prof in PROFILES:
            out = ebpf_service.program(src, 1000, 1234, prof)
            self.assertIn("#define TRACEKV_SESSION 1234", out)
            self.assertNotIn("offsetof(struct pid, numbers)", out)

    def test_non_vllm_child_target_rejected(self):
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"], start_new_session=True)
        try:
            with self.assertRaises(PermissionError) as ctx:
                ebpf_service.verify_child(proc.pid, os.getpid(), os.getuid())
            self.assertIn("TraceKV vLLM launcher", str(ctx.exception))
        finally:
            proc.terminate()
            proc.wait(timeout=5)

    def test_concurrent_collect_returns_busy_when_locked(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_probe = Path(tmp) / "telemetry_full.bt"
            fake_probe.write_text("BEGIN { exit(); }\n", encoding="utf-8")
            with fake_probe.open("rb") as holder:
                fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
                c1, c2 = socket.socketpair()
                r_fd, w_fd = os.pipe()
                try:
                    with patch.object(ebpf_service, "PROBE", fake_probe):
                        with self.assertRaises(RuntimeError) as ctx:
                            ebpf_service.collect(c1, r_fd, "BEGIN { exit(); }", profile="light")
                    self.assertEqual(str(ctx.exception), "BUSY")
                finally:
                    c1.close()
                    c2.close()
                    os.close(r_fd)
                    os.close(w_fd)

    def test_relay_detects_client_disconnect_and_target_exit(self):
        # 1. Client disconnect raises CLIENT_DISCONNECTED
        c1, c2 = socket.socketpair()
        t_r, t_w = os.pipe()
        p_r, p_w = os.pipe()
        try:
            c2.close()
            fake_proc = MagicMock()
            fake_proc.stdout = os.fdopen(p_r, "rb", buffering=0)
            with self.assertRaises(ConnectionError) as ctx:
                ebpf_service.relay(c1, t_r, fake_proc, "sess-disc")
            self.assertEqual(str(ctx.exception), "CLIENT_DISCONNECTED")
            fake_proc.stdout.close()
        finally:
            c1.close()
            os.close(t_r)
            os.close(t_w)
            os.close(p_w)

        # 2. Target exit (target_fd becomes readable) raises TARGET_EXITED
        c1, c2 = socket.socketpair()
        t_r, t_w = os.pipe()
        p_r, p_w = os.pipe()
        try:
            os.close(t_w)  # EOF makes t_r immediately readable, simulating pidfd exit
            fake_proc = MagicMock()
            fake_proc.stdout = os.fdopen(p_r, "rb", buffering=0)
            with self.assertRaises(RuntimeError) as ctx:
                ebpf_service.relay(c1, t_r, fake_proc, "sess-exit")
            self.assertEqual(str(ctx.exception), "TARGET_EXITED")
            fake_proc.stdout.close()
        finally:
            c1.close()
            c2.close()
            os.close(t_r)
            os.close(p_w)

    def test_comparison_telemetry_degraded_decision_wording(self):
        from app.decisions import build_comparison_decision_record
        manifest = {
            "comparison_id": "cmp-deg",
            "status": "completed",
            "config": {
                "base_config": {"policy": "gpu_only", "gpu_kv_blocks": 64, "requests": 100},
                "policies": ["gpu_only", "cpu_lru"],
                "trace_profiles": ["ebpf"],
                "repetitions": 3,
                "cpu_kv_blocks": 72,
                "effect_threshold_pct": 5,
            },
        }
        summary = {
            "cells": {
                "gpu_only/ebpf": {
                    "policy": "gpu_only", "trace_profile": "ebpf", "completed": 3,
                    "failed_or_interrupted": 0, "successful_requests": 300, "comparison_result": "baseline",
                    "descriptive_statistics": {"client_e2e_ms_p95": {"mean": 230.0}},
                },
                "cpu_lru/ebpf": {
                    "policy": "cpu_lru", "trace_profile": "ebpf", "completed": 3,
                    "failed_or_interrupted": 0, "successful_requests": 300,
                    "output_consistency": True, "comparison_result": "telemetry_degraded",
                    "comparison_reason": "ebpf_quality_or_profile_mismatch",
                    "e2e_p95_improvement_pct": -11.5,
                    "descriptive_statistics": {"client_e2e_ms_p95": {"mean": 256.5}},
                },
            },
            "identity_checks": {"git_commit": {"consistent": True}},
            "evaluation_rule": {"minimum_completed_rounds": 3, "minimum_successful_requests_per_round": 100, "effect_threshold_pct": 5},
        }
        rec = build_comparison_decision_record(manifest, summary)
        self.assertEqual(rec["final_decision"]["decision"], "telemetry_degraded")
        self.assertIn("eBPF", rec["final_decision"]["label"])
        self.assertNotIn("样本量", rec["final_decision"]["label"])


if __name__ == "__main__":
    unittest.main()
