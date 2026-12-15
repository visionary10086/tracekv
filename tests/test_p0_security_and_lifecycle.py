"""Regression tests for P0-1..P0-4: install.sh path safety and process-group/signal cleanup."""
import asyncio
import json
import multiprocessing
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from app.jobs import Jobs
from app.optimization import Controller, Options, _terminate_run_proc
from app.runtime import PortLease, identity, port_busy
from collector import cpu_runtime, mem_reclaim
from collector.ebpf import ebpf_service


ROOT = Path(__file__).resolve().parents[1]


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_dead(pid: int, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_alive(pid)


def _live_worker_harness(child_pipe, server_pid_file: str, tmp_dir_file: str):
    """Run tools.live_cache._worker with a stubbed execute() that spawns a real session-leader server."""
    import tools.live_cache as live_cache
    import tools.run_experiment as run_experiment

    def fake_validate(cfg):
        return cfg

    def fake_execute(out, cfg, live=None):
        # Mirror tools/run_experiment.py:371 installing its own SIGTERM handler and never restoring it.
        def stale_window_handler(*_):
            pass

        signal.signal(signal.SIGTERM, stale_window_handler)
        signal.signal(signal.SIGINT, stale_window_handler)
        if live["server"] is None:
            proc = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                start_new_session=True,
            )
            live["server"] = proc
            Path(server_pid_file).write_text(str(proc.pid), encoding="utf-8")
            Path(tmp_dir_file).write_text(str(Path(live["socket"]).parent), encoding="utf-8")
        manifest_path = out / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["runner_ready"] = True
        manifest["live_policy"] = {"policy": cfg["policy"], "version": 1}
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return 0

    with patch.object(run_experiment, "validate_config", fake_validate), \
            patch.object(run_experiment, "execute", fake_execute):
        live_cache._worker(child_pipe)


class TestP0InstallPathSafety(unittest.TestCase):
    """P0-1: install.sh must never trust user home directories or symlinks."""

    def test_install_sh_syntax_and_no_home_or_symlink_copy(self):
        install_sh = ROOT / "collector/ebpf/install.sh"
        syntax = subprocess.run(["sh", "-n", str(install_sh)], capture_output=True, text=True)
        self.assertEqual(syntax.returncode, 0, syntax.stderr)
        text = install_sh.read_text(encoding="utf-8")
        self.assertNotIn("eval ", text)
        self.assertNotIn("acct_home", text)
        self.assertNotIn("kernel-headers-", text)
        self.assertNotIn("cp -a", text)
        self.assertIn("/usr/src/linux-headers-*", text)
        self.assertIn("cp -RL --no-preserve=ownership", text)
        self.assertIn("chown -R root:root", text)
        self.assertIn("chmod -R go-w", text)
        self.assertIn("-type l", text)

    def test_ebpf_service_trusted_kheaders_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            kheaders = Path(tmp) / "kheaders"
            (kheaders / "include/linux").mkdir(parents=True)
            (kheaders / "include/generated").mkdir(parents=True)
            kconfig = kheaders / "include/linux/kconfig.h"
            kconfig.write_text("/* ok */\n", encoding="utf-8")
            gen_hdr = kheaders / "include/generated/autoconf.h"
            gen_hdr.write_text("/* ok */\n", encoding="utf-8")
            for p in (kheaders, kheaders / "include", kheaders / "include/linux", kheaders / "include/generated"):
                os.chmod(p, 0o755)
            for f in (kconfig, gen_hdr):
                os.chmod(f, 0o644)

            if os.getuid() != 0:
                # Default expected_uid=0 rejects non-root user-owned tree (P0-1 repro).
                self.assertFalse(ebpf_service._trusted_kheaders(kheaders))

            uid = os.getuid()
            self.assertTrue(ebpf_service._trusted_kheaders(kheaders, expected_uid=uid))

            # Symlink inside include/generated must be rejected.
            evil_link = kheaders / "include/generated/evil.h"
            evil_link.symlink_to("/etc/passwd")
            self.assertFalse(ebpf_service._trusted_kheaders(kheaders, expected_uid=uid))
            evil_link.unlink()
            self.assertTrue(ebpf_service._trusted_kheaders(kheaders, expected_uid=uid))

            # Group/world-writable header must be rejected.
            os.chmod(gen_hdr, 0o664)
            self.assertFalse(ebpf_service._trusted_kheaders(kheaders, expected_uid=uid))
            os.chmod(gen_hdr, 0o644)
            self.assertTrue(ebpf_service._trusted_kheaders(kheaders, expected_uid=uid))

            # Symlinked kconfig.h must be rejected.
            kconfig.unlink()
            kconfig.symlink_to(gen_hdr)
            self.assertFalse(ebpf_service._trusted_kheaders(kheaders, expected_uid=uid))


class TestP0StandaloneCollectorProcessGroupCleanup(unittest.TestCase):
    """P0-2: cpu_runtime and mem_reclaim collectors must reap process groups on error/timeout."""

    def _make_fake_bpftrace(self, folder: Path, *, ignore_signals: bool) -> tuple[Path, Path]:
        pid_file = folder / "child.pid"
        script = folder / "fake_bpftrace.py"
        if ignore_signals:
            body = (
                f"#!{sys.executable}\n"
                "import os, signal, subprocess, sys, time\n"
                "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "child = subprocess.Popen([sys.executable, '-c', "
                "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'], "
                "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
                f"open({str(pid_file)!r}, 'w').write(f'{{os.getpid()}} {{child.pid}}')\n"
                "os.close(1)\n"
                "time.sleep(60)\n"
            )
        else:
            body = (
                f"#!{sys.executable}\n"
                "import os, subprocess, sys, time\n"
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                f"open({str(pid_file)!r}, 'w').write(f'{{os.getpid()}} {{child.pid}}')\n"
                "print('CLOCK|1000|1000', flush=True)\n"
                "time.sleep(60)\n"
            )
        script.write_text(body, encoding="utf-8")
        os.chmod(script, 0o755)
        return script, pid_file

    def _read_pids(self, pid_file: Path) -> list[int]:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if pid_file.exists() and pid_file.read_text(encoding="utf-8").strip():
                return [int(x) for x in pid_file.read_text(encoding="utf-8").split()]
            time.sleep(0.05)
        self.fail("fake bpftrace did not write child PIDs")

    def test_cpu_runtime_reaps_process_group_on_stream_exception(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_bt, pid_file = self._make_fake_bpftrace(Path(tmp), ignore_signals=False)

            def failing_stream(stream, **_kwargs):
                stream.readline()
                raise RuntimeError("injected stream error")

            with patch.object(cpu_runtime, "process_oncpu_stream", failing_stream):
                res = cpu_runtime.run_cpu_runtime_collector(
                    run_id="p0-2-oncpu-err", duration_s=30.0, bpftrace_path=str(fake_bt),
                )
            self.assertEqual(res.error, "injected stream error")
            for pid in self._read_pids(pid_file):
                self.assertTrue(_wait_dead(pid), f"Orphan process {pid} still alive")

    def test_cpu_runtime_sigkills_stubborn_process_group_on_wait_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_bt, pid_file = self._make_fake_bpftrace(Path(tmp), ignore_signals=True)
            with patch.object(cpu_runtime, "_WAIT_TIMEOUT", 0.2), \
                    patch.object(cpu_runtime, "_TERM_TIMEOUT", 0.2):
                res = cpu_runtime.run_cpu_runtime_collector(
                    run_id="p0-2-oncpu-timeout", duration_s=30.0, bpftrace_path=str(fake_bt),
                )
            self.assertIsNotNone(res.error)
            for pid in self._read_pids(pid_file):
                self.assertTrue(_wait_dead(pid), f"Stubborn orphan process {pid} still alive")

    def test_mem_reclaim_reaps_process_group_on_stream_exception(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_bt, pid_file = self._make_fake_bpftrace(Path(tmp), ignore_signals=False)

            def failing_stream(stream, **_kwargs):
                stream.readline()
                raise RuntimeError("injected reclaim error")

            with patch.object(mem_reclaim, "process_reclaim_stream", failing_stream):
                res = mem_reclaim.run_mem_reclaim_collector(
                    run_id="p0-2-reclaim-err", duration_s=30.0, bpftrace_path=str(fake_bt),
                )
            self.assertEqual(res.error, "injected reclaim error")
            for pid in self._read_pids(pid_file):
                self.assertTrue(_wait_dead(pid), f"Orphan process {pid} still alive")

    def test_mem_reclaim_sigkills_stubborn_process_group_on_wait_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_bt, pid_file = self._make_fake_bpftrace(Path(tmp), ignore_signals=True)
            with patch.object(mem_reclaim, "_WAIT_TIMEOUT", 0.2), \
                    patch.object(mem_reclaim, "_TERM_TIMEOUT", 0.2):
                res = mem_reclaim.run_mem_reclaim_collector(
                    run_id="p0-2-reclaim-timeout", duration_s=30.0, bpftrace_path=str(fake_bt),
                )
            self.assertIsNotNone(res.error)
            for pid in self._read_pids(pid_file):
                self.assertTrue(_wait_dead(pid), f"Stubborn orphan process {pid} still alive")


class TestP0LiveSessionSignalCleanup(unittest.TestCase):
    """P0-3: SIGTERM to LiveSession._worker during pipe.recv() must stop server, leases, and tmpdir."""

    def test_worker_sigterm_between_windows_cleans_server_and_tmpdir(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out = tmp_path / "run-live-1"
            out.mkdir()
            test_port = 18977
            (out / "manifest.json").write_text(
                json.dumps({"config": {"policy": "cpu_lru", "port": test_port, "cpu_kv_blocks": 16}}),
                encoding="utf-8",
            )
            server_pid_file = tmp_path / "server.pid"
            live_tmp_file = tmp_path / "live.tmp"

            ctx = multiprocessing.get_context("spawn")
            parent_pipe, child_pipe = ctx.Pipe()
            proc = ctx.Process(
                target=_live_worker_harness,
                args=(child_pipe, str(server_pid_file), str(live_tmp_file)),
            )
            proc.start()
            child_pipe.close()
            try:
                parent_pipe.send(out)
                self.assertTrue(parent_pipe.poll(10), "Window 1 did not complete in time")
                sock_path, err = parent_pipe.recv()
                self.assertIsNone(err)
                self.assertTrue(sock_path)

                server_pid = int(server_pid_file.read_text(encoding="utf-8").strip())
                live_tmp = Path(live_tmp_file.read_text(encoding="utf-8").strip())
                self.assertTrue(_pid_alive(server_pid))
                self.assertTrue(live_tmp.is_dir())
                self.assertTrue(port_busy(test_port))

                # Exact P0-3 repro: terminate worker while blocked in pipe.recv() after window 1.
                time.sleep(0.1)
                proc.terminate()
                proc.join(10)
                self.assertFalse(proc.is_alive(), "LiveSession worker ignored SIGTERM")
                self.assertTrue(_wait_dead(server_pid), f"Leaked server process {server_pid}")
                self.assertFalse(live_tmp.exists(), f"Leaked temp dir {live_tmp}")
                self.assertFalse(port_busy(test_port), "Port lease was not released")
            finally:
                parent_pipe.close()
                if proc.is_alive():
                    proc.kill()
                    proc.join(5)
                if server_pid_file.exists():
                    spid = int(server_pid_file.read_text(encoding="utf-8").strip())
                    if _pid_alive(spid):
                        try:
                            os.killpg(spid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass

    def test_live_session_close_reaps_recorded_server_and_tmpdir_after_worker_sigkill(self):
        from tools.live_cache import LiveSession

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out = tmp_path / "run-live-oom"
            out.mkdir()
            test_port = 18978
            grandchild_pid_file = tmp_path / "server_child.pid"
            server_script = (
                "import signal, subprocess, sys, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "c = subprocess.Popen([sys.executable, '-c', "
                "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'])\n"
                f"open({str(grandchild_pid_file)!r}, 'w').write(str(c.pid))\n"
                "time.sleep(60)\n"
            )
            server_proc = subprocess.Popen([sys.executable, "-c", server_script], start_new_session=True)
            session = LiveSession()
            try:
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and not grandchild_pid_file.exists():
                    time.sleep(0.02)
                grandchild_pid = int(grandchild_pid_file.read_text(encoding="utf-8").strip())
                (out / "manifest.json").write_text(
                    json.dumps({
                        "config": {"policy": "cpu_lru", "port": test_port, "cpu_kv_blocks": 16},
                        "server_pid": server_proc.pid,
                        "server_identity": identity(server_proc.pid),
                    }),
                    encoding="utf-8",
                )
                session.active_out = out
                session._outs.append(out)
                live_tmp = session._tmp_dir
                self.assertTrue(live_tmp.is_dir())
                self.assertTrue(_pid_alive(server_proc.pid))
                self.assertTrue(_pid_alive(grandchild_pid))

                # Simulate OOM / SIGKILL killing _worker before close() is called.
                session.proc.kill()
                session.proc.join(5)
                self.assertFalse(session.proc.is_alive())

                # close() must still kill the recorded server group, remove tmpdir, and leave leases free.
                session.close()
                server_proc.poll()
                self.assertTrue(_wait_dead(server_proc.pid), f"Leaked server process {server_proc.pid}")
                self.assertTrue(_wait_dead(grandchild_pid), f"Leaked server child {grandchild_pid}")
                self.assertFalse(live_tmp.exists(), f"Leaked temp dir {live_tmp}")
                self.assertFalse(port_busy(test_port), "Port lease was not released")
                self.assertFalse(port_busy("managed-gpu"), "GPU lease was not released")
            finally:
                session.close(force=True)
                if server_proc.poll() is None:
                    try:
                        os.killpg(server_proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    server_proc.wait(timeout=5)

    def test_live_session_measure_abnormal_exit_cleans_recorded_server_and_tmpdir(self):
        from tools.live_cache import LiveSession

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out = tmp_path / "run-live-measure-crash"
            out.mkdir()
            test_port = 18979
            server_proc = subprocess.Popen(
                [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"],
                start_new_session=True,
            )
            session = LiveSession()
            try:
                (out / "manifest.json").write_text(
                    json.dumps({
                        "config": {"policy": "cpu_lru", "port": test_port, "cpu_kv_blocks": 16},
                        "server_pid": server_proc.pid,
                        "server_identity": identity(server_proc.pid),
                    }),
                    encoding="utf-8",
                )
                live_tmp = session._tmp_dir
                self.assertTrue(live_tmp.is_dir())

                # Kill _worker abruptly before/during measure(); measure() must clean up before raising.
                session.proc.kill()
                session.proc.join(5)
                with self.assertRaises((EOFError, OSError, RuntimeError)):
                    session.measure(out, lambda between_runs=False: None)
                server_proc.poll()
                self.assertTrue(_wait_dead(server_proc.pid), f"Leaked server process {server_proc.pid}")
                self.assertFalse(live_tmp.exists(), f"Leaked temp dir {live_tmp}")
                self.assertFalse(port_busy(test_port), "Port lease was not released")
                self.assertFalse(port_busy("managed-gpu"), "GPU lease was not released")
            finally:
                session.close(force=True)
                if server_proc.poll() is None:
                    try:
                        os.killpg(server_proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    server_proc.wait(timeout=5)


class TestP0WebShutdownAndCancellation(unittest.TestCase):
    """P0-4: Jobs.close, optimization cancellation, and FastAPI lifespan must leave zero orphans."""

    def test_jobs_close_writes_cancel_flag_before_signaling_unready_runner(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_id = "run-unready-1"
            run_dir = root / run_id
            run_dir.mkdir()
            marker = run_dir / "marker.txt"
            (run_dir / "manifest.json").write_text(
                json.dumps({"run_id": run_id, "status": "running", "runner_ready": False}),
                encoding="utf-8",
            )
            script = (
                "import pathlib, time\n"
                f"flag = pathlib.Path({str(run_dir / 'cancel.flag')!r})\n"
                f"marker = pathlib.Path({str(marker)!r})\n"
                "deadline = time.monotonic() + 5\n"
                "while time.monotonic() < deadline:\n"
                "    if flag.exists():\n"
                "        marker.write_text('clean_cancel', encoding='utf-8')\n"
                "        raise SystemExit(0)\n"
                "    time.sleep(0.02)\n"
                "raise SystemExit(1)\n"
            )
            proc = subprocess.Popen([sys.executable, "-c", script], start_new_session=True)
            jobs = Jobs(root)
            jobs.process = proc
            jobs.active_id = run_id
            jobs.close(timeout=3.0)
            self.assertTrue((run_dir / "cancel.flag").exists())
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(marker.read_text(encoding="utf-8"), "clean_cancel")

    def test_jobs_close_sigkills_stubborn_process_group_and_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_id = "run-stubborn-1"
            run_dir = root / run_id
            run_dir.mkdir()
            child_pid_file = run_dir / "grandchild.pid"

            server_proc = subprocess.Popen(
                [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"],
                start_new_session=True,
            )
            runner_script = (
                "import signal, subprocess, sys, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "c = subprocess.Popen([sys.executable, '-c', "
                "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'])\n"
                f"open({str(child_pid_file)!r}, 'w').write(str(c.pid))\n"
                "time.sleep(60)\n"
            )
            runner_proc = subprocess.Popen([sys.executable, "-c", runner_script], start_new_session=True)
            try:
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and not child_pid_file.exists():
                    time.sleep(0.02)
                grandchild_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
                (run_dir / "manifest.json").write_text(
                    json.dumps({
                        "run_id": run_id,
                        "status": "running",
                        "runner_ready": True,
                        "server_pid": server_proc.pid,
                        "server_identity": identity(server_proc.pid),
                    }),
                    encoding="utf-8",
                )
                jobs = Jobs(root)
                jobs.process = runner_proc
                jobs.active_id = run_id
                jobs.close(timeout=0.3)

                self.assertTrue((run_dir / "cancel.flag").exists())
                self.assertTrue(_wait_dead(runner_proc.pid), "Runner still alive")
                self.assertTrue(_wait_dead(grandchild_pid), "Runner grandchild still alive")
                server_proc.poll()
                self.assertTrue(_wait_dead(server_proc.pid), "Server process still alive")
            finally:
                for p in (runner_proc, server_proc):
                    if p.poll() is None:
                        try:
                            os.killpg(p.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        p.wait(timeout=5)

    def test_terminate_run_proc_sigkills_stubborn_optimizer_child_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-opt-1"
            run_dir.mkdir()
            child_pid_file = run_dir / "grandchild.pid"
            runner_script = (
                "import signal, subprocess, sys, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "c = subprocess.Popen([sys.executable, '-c', "
                "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'])\n"
                f"open({str(child_pid_file)!r}, 'w').write(str(c.pid))\n"
                "time.sleep(60)\n"
            )
            proc = subprocess.Popen([sys.executable, "-c", runner_script], start_new_session=True)
            try:
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and not child_pid_file.exists():
                    time.sleep(0.02)
                grandchild_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
                (run_dir / "manifest.json").write_text(
                    json.dumps({"run_id": run_dir.name, "status": "running", "runner_ready": True}),
                    encoding="utf-8",
                )
                _terminate_run_proc(proc, run_dir, timeout=0.3)
                self.assertTrue((run_dir / "cancel.flag").exists())
                self.assertTrue(_wait_dead(proc.pid), "Optimizer runner still alive")
                self.assertTrue(_wait_dead(grandchild_pid), "Optimizer grandchild still alive")
            finally:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=5)

    def test_lifespan_shutdown_force_stops_active_optimizer_and_live_session(self):
        import app.main as main_mod

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run-opt-shutdown"
            run_dir.mkdir()
            (run_dir / "manifest.json").write_text(
                json.dumps({"run_id": run_dir.name, "status": "running", "runner_ready": True}),
                encoding="utf-8",
            )
            proc = subprocess.Popen(
                [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"],
                start_new_session=True,
            )
            ctrl = Controller(root)
            ctrl.active_proc = proc
            ctrl.active_run_dir = run_dir
            fake_live = MagicMock()
            ctrl.live = fake_live
            stop_thread = threading.Event()
            ctrl.thread = threading.Thread(target=lambda: stop_thread.wait(30), daemon=True)
            ctrl.thread.start()

            old_opt = main_mod.active_optimizer
            try:
                main_mod.active_optimizer = ctrl
                with patch.object(main_mod.monitor, "start"), \
                        patch.object(main_mod.monitor, "close"), \
                        patch.object(main_mod.comparisons, "close"), \
                        patch.object(main_mod.jobs, "close"):
                    async def _cycle():
                        async with main_mod.lifespan(main_mod.app):
                            pass

                    # Use short timeout via patching Controller.close default timeout
                    orig_close = Controller.close
                    with patch.object(Controller, "close", lambda self, timeout=10.0: orig_close(self, timeout=0.3)):
                        asyncio.run(_cycle())

                self.assertTrue(ctrl._shutdown.is_set())
                self.assertTrue(_wait_dead(proc.pid), "Optimizer child survived lifespan shutdown")
                fake_live.close.assert_called_once()
                _, kwargs = fake_live.close.call_args
                self.assertTrue(kwargs.get("force"))
            finally:
                stop_thread.set()
                main_mod.active_optimizer = old_opt
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
