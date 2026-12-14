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
            self.assertEqual(result["findings"][0]["coverage"], "kernel_cache_only")
            self.assertEqual(json.loads((out / "diagnosis_record.json").read_text())["cross_layer"], result)
            append_json(out / "requests.jsonl", {"request_id": 7, "success": True, "ttft_ms": 50,
                        "started_at_utc": "1970-01-01T00:00:01Z", "finished_at_utc": "1970-01-01T00:00:01.2Z"})
            from app.cross_layer import correlate
            aligned = correlate(out, manifest, {"profile": {"thresholds": {"gpu_pressure_ratio": .9}}})
            self.assertEqual(aligned["aligned_windows"], 1)
            self.assertEqual(aligned["findings"][0]["coverage"], "full_three_layer")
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

    def test_futex_idle_wait_ignored_and_reclaim_categorized(self):
        from collector.correlator import generate_aligned_snapshots, diagnose_system_bottlenecks
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run-idle-futex"
            out.mkdir()
            write_json(out / "sched_summary.json", {
                "run_id": out.name, "scope": "target_threads",
                "start_wall_ns": 1_700_000_000_000_000_000, "start_monotonic_ns": 1_000_000_000,
                "event_count": 1,
            })
            # 20.6s idle wait on condition variable should NOT trigger FUTEX_LOCK_CONTENTION
            append_json(out / "sched_events.jsonl", {
                "metric": "blocked", "timestamp_ns": 1_500_000_000, "tid": 42,
                "value": 20_651_110_000, "is_target": True,
            })
            snaps = generate_aligned_snapshots(out.name, sched_events_path=out / "sched_events.jsonl",
                                               sched_summary_path=out / "sched_summary.json", bucket_sec=1.0)
            self.assertTrue(snaps)
            self.assertEqual(snaps[0]["synchronization"]["blocked_count"], 0)
            self.assertEqual(snaps[0]["synchronization"]["idle_wait_count"], 1)
            diag = diagnose_system_bottlenecks(snaps)
            self.assertNotEqual(diag["primary_bottleneck"], "FUTEX_LOCK_CONTENTION")

            # Many short (8 ms) healthy sync waits summing > 1000 ms must NOT trigger FUTEX_LOCK_CONTENTION
            out2 = Path(tmp) / "run-short-futex"
            out2.mkdir()
            write_json(out2 / "sched_summary.json", {
                "run_id": out2.name, "scope": "target_threads",
                "start_wall_ns": 1_700_000_000_000_000_000, "start_monotonic_ns": 1_000_000_000,
                "event_count": 150,
            })
            for i in range(150):
                append_json(out2 / "sched_events.jsonl", {
                    "metric": "blocked", "timestamp_ns": 1_100_000_000 + i * 1_000_000, "tid": 42,
                    "value": 8_000_000, "ret": 0, "is_target": True,
                })
            snaps2 = generate_aligned_snapshots(out2.name, sched_events_path=out2 / "sched_events.jsonl",
                                                sched_summary_path=out2 / "sched_summary.json", bucket_sec=1.0)
            self.assertEqual(snaps2[0]["synchronization"]["blocked_p95_ms"], 8.0)
            self.assertNotEqual(diagnose_system_bottlenecks(snaps2)["primary_bottleneck"], "FUTEX_LOCK_CONTENTION")

    def test_gpu_only_marks_offload_cost_not_applicable_and_race_tolerance(self):
        from collector.cpu_scheduler import CollectorStats
        from collector.quality import reconcile
        from policy.monitoring import evaluate as eval_monitoring
        manifest = {
            "run_id": "run-gpu-only-na",
            "measurement_started_at_utc": "2026-12-14T00:00:00Z",
            "measurement_finished_at_utc": "2026-12-14T00:00:10Z",
            "clock_anchor": {"wall_ns": 1_765_670_400_000_000_000, "monotonic_ns": 1_000_000_000},
            "config": {"policy": "gpu_only", "cpu_kv_blocks": 0, "sample_interval_ms": 1000},
        }
        mon = eval_monitoring(manifest, [], [], [], [])
        by_id = {f["id"]: f for f in mon["findings"]}
        self.assertIs(by_id["offload_cost"]["applicable"], False)
        self.assertIs(by_id["cache_churn"]["applicable"], False)

        # Small multi-core bpftrace increment race (parsed=4331 vs kernel=4328) should be ok
        stats = CollectorStats(event_count=4331, runwait_event_count=0, oncpu_event_count=4497,
                               kernel_counts={"matched": 4328, "runwait_matched": 0, "oncpu_matched": 4496})
        q = reconcile(stats, "light")
        self.assertEqual(q["status"], "ok")
        self.assertEqual(q["probes"]["scheduler"]["counter_race_delta"], 3)
        # Large negative discrepancy still fails with counter_mismatch
        bad = CollectorStats(event_count=100, runwait_event_count=0, oncpu_event_count=100,
                             kernel_counts={"matched": 50, "runwait_matched": 0, "oncpu_matched": 100})
        self.assertEqual(reconcile(bad, "light")["status"], "degraded")

    def test_unsorted_futex_events_compute_true_p95_and_trigger_bottleneck(self):
        from collector.correlator import generate_aligned_snapshots, diagnose_system_bottlenecks
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run-unsorted-futex"
            out.mkdir()
            write_json(out / "sched_summary.json", {
                "run_id": out.name, "scope": "target_threads",
                "start_wall_ns": 1_700_000_000_000_000_000, "start_monotonic_ns": 1_000_000_000,
                "event_count": 10,
            })
            # 9 x 100ms blocked waits followed by 1 x 1ms wait; unsorted _percentile would return 1.0 ms.
            durations_ns = [100_000_000] * 9 + [1_000_000]
            for idx, dur in enumerate(durations_ns):
                append_json(out / "sched_events.jsonl", {
                    "metric": "blocked", "timestamp_ns": 1_100_000_000 + idx * 1_000_000,
                    "tid": 42, "value": dur, "ret": 0, "is_target": True,
                })
            snaps = generate_aligned_snapshots(
                out.name,
                sched_events_path=out / "sched_events.jsonl",
                sched_summary_path=out / "sched_summary.json",
                bucket_sec=1.0,
            )
            self.assertEqual(snaps[0]["synchronization"]["blocked_p95_ms"], 100.0)
            self.assertEqual(snaps[0]["synchronization"]["blocked_p99_us"], 100000.0)
            self.assertEqual(diagnose_system_bottlenecks(snaps)["primary_bottleneck"], "FUTEX_LOCK_CONTENTION")

    def test_reconcile_does_not_mask_loss_with_counter_race_delta(self):
        from collector.cpu_scheduler import CollectorStats
        from collector.quality import reconcile
        # matched has -5 race delta (within 1%/5 tolerance) while runwait_matched genuinely lost 5 events.
        stats = CollectorStats(
            event_count=505,
            runwait_event_count=495,
            oncpu_event_count=100,
            kernel_counts={"matched": 500, "runwait_matched": 500, "oncpu_matched": 100},
        )
        q = reconcile(stats, "light")
        self.assertEqual(q["status"], "degraded")
        self.assertIn("scheduler.loss", q["issues"])
        self.assertEqual(q["probes"]["scheduler"]["status"], "loss")
        self.assertEqual(q["probes"]["scheduler"]["lost"], 5)
        self.assertEqual(q["dropped_events"], 5)

    def test_managed_ebpf_publish_preserves_ret_and_filters_etimedout(self):
        from app.collectors import SchedulerSession
        from app.cross_layer import correlate
        from app.integrations import read_batches

        with tempfile.TemporaryDirectory() as tmp:
            # 1) Only -ETIMEDOUT (-110) blocked event: must be preserved in batch and filtered in cross_layer.
            out_timeout = Path(tmp) / "run-managed-etimedout"
            out_timeout.mkdir()
            manifest = {
                "run_id": out_timeout.name, "status": "completed", "measurement_seconds": 2,
                "measurement_started_at_utc": "1970-01-01T00:00:01Z",
                "measurement_finished_at_utc": "1970-01-01T00:00:03Z",
                "config": {"policy": "gpu_only", "requests": 1, "sample_interval_ms": 1000},
            }
            write_json(out_timeout / "manifest.json", manifest)
            append_json(out_timeout / "snapshots.jsonl", {
                "timestamp": "1970-01-01T00:00:01.2Z", "window_ms": 1000,
                "gpu": {}, "system": {}, "kv": {"usage_ratio": 0.96, "prefix_hit_ratio": None},
                "sources": {"kv": "vllm"},
            })
            append_json(out_timeout / "sched_events.jsonl", {
                "metric": "blocked", "timestamp_ns": 1_200_000_000, "tid": 42, "pid": 42,
                "comm": "vllm", "value": 50_000_000, "unit": "ns", "ret": -110, "is_target": True,
            })
            session = SchedulerSession(out_timeout, server_pid=42)
            session.tids = [42]
            session.publish({
                "start_wall_ns": 1_000_000_000, "start_monotonic_ns": 1_000_000_000,
                "measurement_start_ns": 1_000_000_000, "measurement_end_ns": 3_000_000_000,
                "dropped_events_count": 0,
            })
            batches = read_batches(out_timeout, "ebpf")
            self.assertEqual(len(batches), 1)
            self.assertEqual(batches[0]["payload"]["events"][0]["ret"], -110)
            result = correlate(out_timeout, manifest, {"profile": {"thresholds": {"gpu_pressure_ratio": 0.9}}})
            self.assertEqual(result["findings"], [])

            # 2) Real lock contention (ret == 0, 50ms) must still produce sync_contention finding.
            out_real = Path(tmp) / "run-managed-real-futex"
            out_real.mkdir()
            manifest_real = dict(manifest, run_id=out_real.name)
            write_json(out_real / "manifest.json", manifest_real)
            append_json(out_real / "snapshots.jsonl", {
                "timestamp": "1970-01-01T00:00:01.2Z", "window_ms": 1000,
                "gpu": {}, "system": {}, "kv": {"usage_ratio": 0.96, "prefix_hit_ratio": None},
                "sources": {"kv": "vllm"},
            })
            append_json(out_real / "sched_events.jsonl", {
                "metric": "blocked", "timestamp_ns": 1_200_000_000, "tid": 42, "pid": 42,
                "comm": "vllm", "value": 50_000_000, "unit": "ns", "ret": 0, "is_target": True,
            })
            session2 = SchedulerSession(out_real, server_pid=42)
            session2.tids = [42]
            session2.publish({
                "start_wall_ns": 1_000_000_000, "start_monotonic_ns": 1_000_000_000,
                "measurement_start_ns": 1_000_000_000, "measurement_end_ns": 3_000_000_000,
                "dropped_events_count": 0,
            })
            result_real = correlate(out_real, manifest_real, {"profile": {"thresholds": {"gpu_pressure_ratio": 0.9}}})
            self.assertEqual(len(result_real["findings"]), 1)
            self.assertEqual(result_real["findings"][0]["category"], "sync_contention")
