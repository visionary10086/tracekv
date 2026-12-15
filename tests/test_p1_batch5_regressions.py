"""Targeted regression tests for Batch 5: P1-2, P1-4, P1-7, P1-10, and WSL2 install.sh kheaders."""
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app import integrations
from app import main as api
from app.jobs import Jobs
from app.optimization import Controller
from collector.ebpf_uploader import (
    MAX_EVENTS_PER_BATCH,
    build_ebpf_batch,
    iter_jsonl_events,
    split_into_batches,
    stream_batches_from_jsonl,
)
from contracts.platform import EbpfBatch
from policy.monitoring import evaluate as evaluate_monitoring
from tools.run_experiment import write_json

ROOT = Path(__file__).resolve().parents[1]


class TestP1_2EbpfUploaderEndToEnd(unittest.TestCase):
    """P1-2: ebpf_uploader -> EbpfBatch -> integrations.accept contract conformance."""

    def _clock(self):
        return {"wall_ns": 1_796_342_400_000_000_000, "monotonic_ns": 10_000_000_000}

    def test_jsonl_extra_fields_stripped_and_half_open_window_enforced(self):
        records = [
            {
                "metric": "direct_reclaim",
                "timestamp_ns": 10_000_100_000,
                "value": 250_000,
                "tid": 42,
                "cpu": 1,
                "comm": "python3",
                "nr_reclaimed": 32,
                "is_target": True,
            },
            {
                "metric": "blocked",
                "timestamp_ns": 10_000_200_000,
                "value": 500_000,
                "tid": 42,
                "ret": -110,
                "is_target": True,
            },
            # Exactly equal to window_end_ns -> must be excluded by half-open [start, end)
            {
                "metric": "on_cpu",
                "timestamp_ns": 10_001_000_000,
                "value": 100_000,
                "tid": 42,
                "is_target": True,
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            jsonl = Path(tmp) / "events.jsonl"
            jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

            events = list(iter_jsonl_events(jsonl))
            self.assertEqual(len(events), 3)
            for ev in events:
                self.assertNotIn("nr_reclaimed", ev)
                self.assertNotIn("is_target", ev)
            self.assertEqual(events[1]["ret"], -110)

            # build_ebpf_batch rejects timestamp_ns == window_end_ns (half-open)
            with self.assertRaises(ValueError):
                build_ebpf_batch(
                    run_id="run-p1-2",
                    collector_id="collector-p1-2",
                    scope="target_threads",
                    clock=self._clock(),
                    window_start_ns=10_000_000_000,
                    window_end_ns=10_001_000_000,
                    events=[records[2]],
                    target_tids=[42],
                )

            batches = list(
                stream_batches_from_jsonl(
                    jsonl,
                    run_id="run-p1-2",
                    collector_id="collector-p1-2",
                    scope="target_threads",
                    clock=self._clock(),
                    window_start_ns=10_000_000_000,
                    window_end_ns=10_001_000_000,
                    target_tids=[42],
                )
            )
            self.assertEqual(len(batches), 1)
            self.assertEqual(len(batches[0]["events"]), 2)

            run_dir = Path(tmp) / "run-p1-2"
            run_dir.mkdir()
            packet = EbpfBatch.model_validate(batches[0])
            receipt = integrations.accept(run_dir, "ebpf", packet)
            self.assertEqual(receipt["event_count"], 2)
            self.assertFalse(receipt["duplicate"])

    def test_split_and_stream_multi_batch_end_to_end_accept_without_409(self):
        # 2005 events with tied timestamps around the 2000 boundary
        base_ts = 10_000_000_000
        events = []
        for i in range(MAX_EVENTS_PER_BATCH + 5):
            # Tie events 1997..2002 on the exact same timestamp to test boundary splitting
            ts = base_ts + (1997 if 1997 <= i <= 2002 else i) * 1000
            events.append({
                "metric": "wakeup_to_run_latency",
                "timestamp_ns": ts,
                "value": 15_000,
                "tid": 77,
                "comm": "vllm",
                "is_target": True,
                "nr_reclaimed": 0,
            })
        window_start = base_ts
        window_end = base_ts + (MAX_EVENTS_PER_BATCH + 10) * 1000

        with tempfile.TemporaryDirectory() as tmp:
            # 1. split_into_batches -> EbpfBatch -> integrations.accept
            split_run = Path(tmp) / "run-split"
            split_run.mkdir()
            batches = split_into_batches(
                run_id="run-split",
                collector_id="sched-split",
                scope="target_threads",
                clock=self._clock(),
                window_start_ns=window_start,
                window_end_ns=window_end,
                events=events,
                target_tids=[77],
                dropped_events=3,
            )
            self.assertEqual(len(batches), 2)
            self.assertLessEqual(batches[0]["window_end_ns"], batches[1]["window_start_ns"])
            accepted = 0
            for batch in batches:
                packet = EbpfBatch.model_validate(batch)
                receipt = integrations.accept(split_run, "ebpf", packet)
                self.assertFalse(receipt["duplicate"])
                accepted += receipt["event_count"]
            self.assertEqual(accepted, len(events))

            # 2. stream_batches_from_jsonl -> EbpfBatch -> integrations.accept
            jsonl = Path(tmp) / "many.jsonl"
            jsonl.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
            stream_run = Path(tmp) / "run-stream"
            stream_run.mkdir()
            stream_batches = list(
                stream_batches_from_jsonl(
                    jsonl,
                    run_id="run-stream",
                    collector_id="sched-stream",
                    scope="target_threads",
                    clock=self._clock(),
                    window_start_ns=window_start,
                    window_end_ns=window_end,
                    target_tids=[77],
                    dropped_events=1,
                )
            )
            self.assertEqual(len(stream_batches), 2)
            self.assertLessEqual(stream_batches[0]["window_end_ns"], stream_batches[1]["window_start_ns"])
            stream_accepted = 0
            for batch in stream_batches:
                packet = EbpfBatch.model_validate(batch)
                receipt = integrations.accept(stream_run, "ebpf", packet)
                self.assertFalse(receipt["duplicate"])
                stream_accepted += receipt["event_count"]
            self.assertEqual(stream_accepted, len(events))


class TestP1_4StandaloneBtScripts(unittest.TestCase):
    """P1-4: standalone .bt scripts must not hardcode dropping python/python3."""

    def test_standalone_bt_scripts_do_not_block_python(self):
        for rel in (
            "collector/ebpf/sched_latency.bt",
            "collector/ebpf/cpu_runtime.bt",
            "collector/ebpf/mem_reclaim.bt",
        ):
            text = (ROOT / rel).read_text(encoding="utf-8")
            self.assertNotRegex(text, r'comm\s*==\s*"python3?"', f"{rel} still blocks python/python3")
            self.assertIn("EXCLUDE_TGID", text, f"{rel} should support EXCLUDE_TGID self-filtering")
            self.assertIn('"bpftrace"', text, f"{rel} should still exclude bpftrace itself")


class TestP1_7MonitoringZeroTransferObservations(unittest.TestCase):
    """P1-7: observed zero reload_jobs / store_jobs must satisfy min_observations=1."""

    def _manifest(self):
        return {
            "run_id": "p1-7-test",
            "status": "completed",
            "measurement_seconds": 10,
            "measurement_started_at_utc": "2026-12-04T00:00:00Z",
            "measurement_finished_at_utc": "2026-12-04T00:00:10Z",
            "clock_anchor": {"wall_ns": 1_796_342_400_000_000_000, "monotonic_ns": 0},
            "config": {
                "policy": "cpu_lru",
                "cpu_kv_blocks": 72,
                "gpu_kv_blocks": 64,
                "requests": 10,
                "sample_interval_ms": 1000,
                "trace_profile": "sampling",
            },
        }

    def test_zero_reload_jobs_triggers_le_zero_custom_rule_when_transfers_observed(self):
        transfers = [
            {
                "job_id": 1,
                "submitted_ns": 1_000_000_000,
                "direction": "gpu_to_cpu",
                "elapsed_ms": 4.2,
                "status": "completed",
            }
        ]
        profile = {
            "enabled": [],
            "custom_rules": [
                {
                    "id": "no_reload",
                    "name": "零回读检测",
                    "conditions": [
                        {"metric": "reload_jobs", "op": "le", "threshold": 0, "min_observations": 1}
                    ],
                },
                {
                    "id": "no_store",
                    "name": "零换出检测",
                    "conditions": [
                        {"metric": "store_jobs", "op": "le", "threshold": 0, "min_observations": 1}
                    ],
                },
            ],
        }
        result = evaluate_monitoring(self._manifest(), [], transfers, [], [], profile)
        self.assertEqual(result["metrics"]["reload_jobs"]["value"], 0)
        self.assertEqual(result["metrics"]["reload_jobs"]["observations"], 1)
        finding = next(item for item in result["findings"] if item["id"] == "no_reload")
        self.assertEqual(finding["status"], "triggered")
        store_finding = next(item for item in result["findings"] if item["id"] == "no_store")
        self.assertEqual(store_finding["status"], "clear")

        # Symmetric case: only cpu_to_gpu observed -> store_jobs == 0 triggers no_store
        reload_only = [dict(transfers[0], direction="cpu_to_gpu")]
        result2 = evaluate_monitoring(self._manifest(), [], reload_only, [], [], profile)
        self.assertEqual(result2["metrics"]["store_jobs"]["value"], 0)
        self.assertEqual(result2["metrics"]["store_jobs"]["observations"], 1)
        self.assertEqual(next(i for i in result2["findings"] if i["id"] == "no_store")["status"], "triggered")

        # Absent transfer observations must still remain insufficient_data
        empty_result = evaluate_monitoring(self._manifest(), [], [], [], [], profile)
        self.assertIsNone(empty_result["metrics"]["reload_jobs"]["value"])
        self.assertEqual(empty_result["metrics"]["reload_jobs"]["observations"], 0)
        empty_finding = next(item for item in empty_result["findings"] if item["id"] == "no_reload")
        self.assertEqual(empty_finding["status"], "insufficient_data")


class TestP1_10OptimizationReservationAndMonitorPause(unittest.TestCase):
    """P1-10: web optimization must hold jobs.reservation and pause Monitor on any port."""

    def _seed_completed_run(self, out: Path):
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        manifest.update(
            status="completed",
            phase="finished",
            measurement_seconds=2.0,
            measurement_started_at_utc="2026-12-04T00:00:00Z",
            measurement_finished_at_utc="2026-12-04T00:00:02Z",
            clock_anchor={"wall_ns": 1_796_342_400_000_000_000, "monotonic_ns": 0},
            sources={"requests": {"status": "ok"}},
        )
        write_json(out / "manifest.json", manifest)
        write_json(
            out / "request_summary.json",
            {
                "successful_requests": 4,
                "failed_requests": 0,
                "client_ttft_ms_p95": 50.0,
                "client_e2e_ms_p95": 100.0,
                "successful_output_tokens_per_second": 40.0,
            },
        )
        (out / "requests.jsonl").write_text(
            json.dumps({"request_id": "r1", "success": True, "response_sha256": "abc", "ttft_ms": 50.0}) + "\n",
            encoding="utf-8",
        )
        write_json(
            out / "analysis.json",
            {
                "source_status": {"requests": {"status": "ok"}},
                "kv_monitoring": {
                    "metrics": {
                        "host_available_mb_min": {"value": 8000.0, "observations": 2},
                        "kv_usage_peak": {"value": 0.9, "observations": 2},
                    },
                    "profile": {"thresholds": {"host_available_mb_low": 1024}},
                    "findings": [],
                },
            },
        )

    def test_optimization_holds_reservation_blocks_concurrent_runs_and_pauses_monitor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            workload = ROOT / "workloads/smoke.jsonl"

            started = threading.Event()
            release = threading.Event()

            def fake_launch(controller, out):
                started.set()
                release.wait(timeout=5)
                self._seed_completed_run(out)

            jobs = Jobs(root)
            cfg = {
                "model_path": str(model_dir),
                "workload_path": str(workload),
                "policy": "gpu_only",
                "gpu_kv_blocks": 64,
                "cpu_kv_blocks": 0,
                "requests": 4,
                "port": 8099,  # non-8000 port
            }

            with patch("app.main.jobs", jobs), \
                    patch("app.main.active_optimizer", None), \
                    patch("app.main.port_busy", return_value=False), \
                    patch.object(jobs, "models", return_value=[str(model_dir)]), \
                    patch.object(Controller, "_launch", fake_launch):
                client = TestClient(api.app)
                resp = client.post(
                    "/api/v1/optimizations",
                    json={"config": cfg, "options": {"max_runs": 1}},
                )
                self.assertEqual(resp.status_code, 202, resp.text)
                opt_id = resp.json()["optimization_id"]
                try:
                    self.assertTrue(started.wait(timeout=3))
                    # Reservation held while optimization is active
                    self.assertEqual(jobs.reservation, opt_id)
                    # Monitor paused even though port_busy(8000) is False
                    self.assertTrue(api.monitor.paused_when())
                    # Concurrent single run and optimization are rejected with 409
                    conflict_run = client.post("/api/v1/runs", json=cfg)
                    self.assertEqual(conflict_run.status_code, 409)
                    conflict_opt = client.post(
                        "/api/v1/optimizations",
                        json={"config": cfg, "options": {"max_runs": 1}},
                    )
                    self.assertEqual(conflict_opt.status_code, 409)
                    # Pause optimization so we can test resume reservation too
                    self.assertEqual(client.post(f"/api/v1/optimizations/{opt_id}/pause").status_code, 202)
                finally:
                    release.set()
                    api.active_optimizer.thread.join(timeout=5)

                # Reservation released cleanly after pause/exit
                self.assertIsNone(jobs.reservation)
                self.assertFalse(api.monitor.paused_when())

                # Resume re-acquires and releases reservation cleanly
                resume_resp = client.post(f"/api/v1/optimizations/{opt_id}/resume")
                self.assertEqual(resume_resp.status_code, 202, resume_resp.text)
                api.active_optimizer.thread.join(timeout=5)
                self.assertIsNone(jobs.reservation)

                # Managed single run on non-8000 port also pauses monitor
                fake_proc = MagicMock()
                fake_proc.poll.return_value = None
                jobs.process = fake_proc
                self.assertTrue(api.monitor.paused_when())
                fake_proc.poll.return_value = 0
                self.assertFalse(api.monitor.paused_when())


class TestWsl2InstallShKheadersBranches(unittest.TestCase):
    """WSL2 P0-1 compatible kheaders branches in collector/ebpf/install.sh."""

    def _extract_kheaders_helpers(self) -> str:
        text = (ROOT / "collector/ebpf/install.sh").read_text(encoding="utf-8")
        m = re.search(
            r"# --- BEGIN KHEADERS HELPERS ---\n(.*?)\n# --- END KHEADERS HELPERS ---",
            text,
            re.DOTALL,
        )
        self.assertIsNotNone(m, "install.sh must contain kheaders helper section")
        return m.group(1)

    def _make_headers_tree(self, base: Path):
        (base / "include/linux").mkdir(parents=True)
        (base / "include/generated/uapi/linux").mkdir(parents=True)
        (base / "include/linux/kconfig.h").write_text("/* kconfig */\n", encoding="utf-8")
        (base / "include/generated/autoconf.h").write_text("/* autoconf */\n", encoding="utf-8")
        (base / "include/generated/uapi/linux/version.h").write_text("/* ver */\n", encoding="utf-8")
        for root_dir, dirs, files in os.walk(base):
            os.chmod(root_dir, 0o755)
            for d in dirs:
                os.chmod(Path(root_dir) / d, 0o755)
            for f in files:
                os.chmod(Path(root_dir) / f, 0o644)

    def _run_helper_script(self, body: str, *, simulate_root: bool = False) -> subprocess.CompletedProcess:
        helpers = self._extract_kheaders_helpers()
        shim = ""
        if simulate_root:
            # Test-only shims to exercise positive root:root branches as an unprivileged user
            # while still using real filesystem lstat/symlink/permission checks.
            shim = """
stat() {
    if [ "$1" = "-c" ] && [ "$2" = "%u:%g" ]; then
        if [ -e "$3" ] || [ -L "$3" ]; then
            echo "0:0"
            return 0
        fi
        return 1
    fi
    command stat "$@"
}
find() {
    # Rewrite ! -uid 0 and ! -gid 0 to -false so real -type l / -perm /022 checks still execute.
    # Allow the OS /tmp parent dir (mode 1777) in unit tests while still checking all paths inside tmp.
    if [ "${1:-}" = "/tmp" ] && [ "${2:-}" = "-maxdepth" ]; then
        return 0
    fi
    /usr/bin/python3 -c '
import subprocess, sys
args = sys.argv[1:]
rewritten = []
i = 0
while i < len(args):
    if i + 2 < len(args) and args[i] == "!" and args[i+1] in ("-uid", "-gid") and args[i+2] == "0":
        rewritten.append("-false")
        i += 3
    else:
        rewritten.append(args[i])
        i += 1
res = subprocess.run(["/usr/bin/find", *rewritten], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
sys.stdout.write(res.stdout)
sys.stderr.write(res.stderr)
sys.exit(res.returncode)
' "$@"
}
install() {
    # Drop -o root -g root in unprivileged test harness
    /usr/bin/python3 -c '
import subprocess, sys
args = sys.argv[1:]
cleaned = []
i = 0
while i < len(args):
    if args[i] in ("-o", "-g") and i + 1 < len(args):
        i += 2
    else:
        cleaned.append(args[i])
        i += 1
sys.exit(subprocess.call(["/usr/bin/install", *cleaned]))
' "$@"
}
chown() { return 0; }
"""
        script = f"set -eu\n{helpers}\n{shim}\n{body}\n"
        return subprocess.run(["sh", "-c", script], capture_output=True, text=True)

    def test_install_sh_syntax_and_real_nonroot_rejection(self):
        install_sh = ROOT / "collector/ebpf/install.sh"
        syntax = subprocess.run(["sh", "-n", str(install_sh)], capture_output=True, text=True)
        self.assertEqual(syntax.returncode, 0, syntax.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "user-headers"
            dest = Path(tmp) / "dest-kheaders"
            self._make_headers_tree(src)
            if os.getuid() != 0:
                res = self._run_helper_script(
                    f'sync_kheaders "{dest}" "{src}" "/nonexistent/kconfig.h"',
                    simulate_root=False,
                )
                self.assertEqual(res.returncode, 2)
                self.assertIn("Refusing untrusted TRACEKV_KHEADERS_SRC", res.stderr)
                self.assertFalse(dest.exists())

    def test_explicit_kheaders_src_install_and_security_rejections(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.chmod(tmp, 0o755)
            src = Path(tmp) / "trusted-src"
            dest = Path(tmp) / "dest-kheaders"
            self._make_headers_tree(src)

            # 1. Valid explicit TRACEKV_KHEADERS_SRC installs cleanly
            res = self._run_helper_script(
                f'sync_kheaders "{dest}" "{src}" "/nonexistent/kconfig.h"',
                simulate_root=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("Installed trusted kernel headers", res.stdout)
            self.assertTrue((dest / "include/linux/kconfig.h").is_file())
            self.assertTrue((dest / "include/generated/autoconf.h").is_file())

            # 2. Symlink inside include/generated is rejected
            evil_link = src / "include/generated/evil.h"
            evil_link.symlink_to("/etc/passwd")
            res_sym = self._run_helper_script(
                f'sync_kheaders "{dest}" "{src}" "/nonexistent/kconfig.h"',
                simulate_root=True,
            )
            self.assertEqual(res_sym.returncode, 2)
            self.assertIn("Refusing untrusted TRACEKV_KHEADERS_SRC", res_sym.stderr)
            evil_link.unlink()

            # 3. Group/world-writable file is rejected
            os.chmod(src / "include/generated/autoconf.h", 0o664)
            res_gow = self._run_helper_script(
                f'sync_kheaders "{dest}" "{src}" "/nonexistent/kconfig.h"',
                simulate_root=True,
            )
            self.assertEqual(res_gow.returncode, 2)
            os.chmod(src / "include/generated/autoconf.h", 0o644)

            # 4. Relative / traversal path is rejected
            res_rel = self._run_helper_script(
                f'sync_kheaders "{dest}" "{src}/../trusted-src" "/nonexistent/kconfig.h"',
                simulate_root=True,
            )
            self.assertEqual(res_rel.returncode, 2)

    def test_wsl2_preserve_existing_trusted_or_warn_untrusted_or_hint_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.chmod(tmp, 0o755)
            dest = Path(tmp) / "kheaders"
            self._make_headers_tree(dest)

            # 1. Existing trusted dest is preserved when /usr/src/linux-headers-* has no valid headers
            res_keep = self._run_helper_script(
                f'find_trusted_system_headers() {{ return 1; }}\nsync_kheaders "{dest}" "" "/nonexistent/kconfig.h"',
                simulate_root=True,
            )
            self.assertEqual(res_keep.returncode, 0, res_keep.stderr)
            self.assertIn("Preserving existing trusted kernel headers", res_keep.stdout)

            # 2. Existing dest with go-w permission triggers clear warning
            os.chmod(dest / "include/linux/kconfig.h", 0o664)
            res_warn = self._run_helper_script(
                f'find_trusted_system_headers() {{ return 1; }}\nsync_kheaders "{dest}" "" "/nonexistent/kconfig.h"',
                simulate_root=True,
            )
            self.assertEqual(res_warn.returncode, 0)
            self.assertIn("failed trusted kheaders validation", res_warn.stderr)

            # 3. Missing dest prints clear WSL2 TRACEKV_KHEADERS_SRC notice
            missing = Path(tmp) / "missing-kheaders"
            res_hint = self._run_helper_script(
                f'find_trusted_system_headers() {{ return 1; }}\nsync_kheaders "{missing}" "" "/nonexistent/kconfig.h"',
                simulate_root=True,
            )
            self.assertEqual(res_hint.returncode, 0)
            self.assertIn("TRACEKV_KHEADERS_SRC", res_hint.stderr)


class TestPolicyProposeMissingKeysGuard(unittest.TestCase):
    """propose(), _window_candidate(), and propose_multi() must degrade cleanly on missing keys."""

    def test_propose_missing_next_detection_or_nested_keys_returns_reason(self):
        from policy.optimization import _window_candidate, propose, propose_multi

        cfg = {"policy": "gpu_only", "gpu_policy": "gpu_lru", "cpu_kv_blocks": 0}
        self.assertEqual(propose(cfg, {}, [72]), (None, "missing_kv_monitoring"))
        self.assertEqual(propose(cfg, {"kv_monitoring": {}}, [72]), (None, "missing_next_detection"))
        self.assertEqual(
            propose(cfg, {"kv_monitoring": {"next_detection": {}}}, [72]),
            (None, "missing_cache_config_patch"),
        )
        # Missing diagnosis/thresholds/metrics must not raise KeyError
        self.assertEqual(
            propose(cfg, {"kv_monitoring": {"next_detection": {"cache_config_patch": {}}}}, [72]),
            (None, "insufficient_host_memory_evidence_or_headroom"),
        )
        # Missing cpu_kv_blocks when patch recommends cpu_lru
        self.assertEqual(
            propose(
                cfg,
                {
                    "kv_monitoring": {
                        "next_detection": {"cache_config_patch": {"policy": "cpu_lru"}},
                        "metrics": {"host_available_mb_min": {"value": 8192}},
                        "profile": {"thresholds": {"host_available_mb_for_offload": 2048}},
                    }
                },
                [72],
            ),
            (None, "missing_cpu_kv_blocks_recommendation"),
        )
        # _window_candidate missing window_advice / evidence / kv_monitoring / reason_codes
        self.assertEqual(_window_candidate(cfg, {}, [72]), (None, "missing_window_advice"))
        self.assertEqual(_window_candidate(cfg, {"window_advice": {}}, [72]), (None, "missing_window_evidence"))
        self.assertEqual(
            _window_candidate(cfg, {"window_advice": {"evidence": {}}}, [72]),
            (None, "missing_kv_monitoring"),
        )
        self.assertEqual(
            _window_candidate(
                cfg,
                {
                    "search": {"live": False, "policies": ["cpu_lru"], "gpu_policies": []},
                    "window_advice": {"evidence": {"ranked": []}},
                    "kv_monitoring": {"metrics": {}, "profile": {"thresholds": {}}},
                },
                [72],
            ),
            (None, "no_supported_candidate"),
        )
        # propose_multi without next_detection
        self.assertEqual(
            propose_multi(cfg, {"search": {}, "kv_monitoring": {}}, [72]),
            (None, "missing_next_detection"),
        )


if __name__ == "__main__":
    unittest.main()
