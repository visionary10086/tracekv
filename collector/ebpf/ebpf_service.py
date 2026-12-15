"""Socket-activated, fixed-probe Linux collector. Install beside the trusted .bt file."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import secrets
import select
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time

if __package__:
    from . import protocol
    from .probe_registry import PROFILES, select_probes, tracepoints
else:
    # systemd runs python -IS. Only the administrator-installed directory is trusted.
    sys.path.append("/usr/local/lib/tracekv")
    import protocol
    from probe_registry import PROFILES, select_probes, tracepoints


PROBE = Path(__file__).with_name("telemetry_full.bt")
BPFTRACE = "/usr/bin/bpftrace"
SCOPE = """$session = (struct pid *)curtask->signal->pids[3];
    $sid = (struct upid *)((uint64)$session + sizeof(struct pid) + sizeof(struct upid) * $session->level);
    $scope_ok = uid == TRACEKV_UID && curtask->cred->euid.val == TRACEKV_UID &&
                $sid->nr == TRACEKV_SESSION && (uint64)$sid->ns == @tracekv_pidns;"""


def program(source, uid, leader, profile="full"):
    if source.count("$scope_ok = 1;") != 9 or source.count("args.address, args.ip,") != 2:
        raise ValueError("Unsupported TraceKV telemetry scope")
    source = select_probes(source, profile)
    source = source.partition("\n")[2].replace("$scope_ok = 1;", SCOPE)
    source = source.replace("args.address, args.ip,", "(uint64)0, (uint64)0,")
    return (f"#define TRACEKV_LOCAL_PIDS 1\n#define TRACEKV_UID {uid}\n"
            f"#define TRACEKV_SESSION {leader}\n{source}")


def check_environment():
    caps = next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines()
                if line.startswith("CapEff:"))
    if not all(int(caps, 16) & (1 << bit) for bit in (38, 39)):
        raise PermissionError("Collector requires CAP_BPF and CAP_PERFMON")
    if not os.access(BPFTRACE, os.X_OK):
        raise FileNotFoundError("Missing /usr/bin/bpftrace")
    if not os.access("/sys/kernel/btf/vmlinux", os.R_OK):
        raise PermissionError("Kernel BTF is unavailable")


def missing_events(profile):
    root = Path("/sys/kernel/tracing/events")
    return [name for name in tracepoints(profile)
            if not os.access(root / name.replace(":", "/") / "format", os.R_OK)]


def verify_child(leader, peer, uid, start_ticks=None):
    proc = Path(f"/proc/{leader}")
    fields = (proc / "stat").read_bytes().rsplit(b")", 1)[1].split()
    if fields[0] == b"Z" or (start_ticks is not None and int(fields[19]) != start_ticks):
        raise PermissionError("TARGET_CHANGED")
    if proc.stat().st_uid != uid or int(fields[1]) != peer or os.getsid(leader) != leader:
        raise PermissionError("Target must be the requesting user's direct child and session leader")
    argv = (proc / "cmdline").read_bytes().split(b"\0")
    if len(argv) < 2 or not argv[1].endswith(b"/tools/launch_vllm.py"):
        raise PermissionError("Expected a TraceKV vLLM launcher")


def relay(conn, target_fd, proc, session):
    """Drain stdout while servicing controls, even when the consumer stalls."""
    conn.setblocking(False)
    pipe = proc.stdout
    pending = bytearray()
    commands = bytearray()
    sent_bytes = 0
    peak_queue = 0
    began = time.monotonic()
    lease = began + protocol.LEASE_SECONDS
    stopping = None
    limit = 1024 * 1024
    next_stats = began
    blocked_since = None
    partial_written = False
    try:
        while pipe is not None or pending:
            now = time.monotonic()
            if stopping is not None and now >= stopping:
                raise TimeoutError("STOP_TIMEOUT")
            if stopping is None and now >= lease:
                raise TimeoutError("HEARTBEAT_TIMEOUT")
            if now - began >= 86400:
                raise TimeoutError("SESSION_TIMEOUT")
            if len(pending) >= limit:
                blocked_since = blocked_since or now
                if now - blocked_since > protocol.LEASE_SECONDS:
                    raise TimeoutError("CONSUMER_STALLED")
            else:
                blocked_since = None
            reads = [] if stopping else [conn, target_fd]
            if pipe is not None and len(pending) < limit:
                reads.append(pipe)
            readable, writable, _ = select.select(reads, [conn] if pending else [], [], 0.5)
            if target_fd in readable:
                raise RuntimeError("TARGET_EXITED")
            if conn in readable:
                chunk = conn.recv(512)
                if not chunk:
                    raise ConnectionError("CLIENT_DISCONNECTED")
                commands.extend(chunk)
                while b"\n" in commands:
                    line, _, commands = commands.partition(b"\n")
                    if line == b"STOP":
                        stopping = time.monotonic() + protocol.STOP_GRACE
                        proc.send_signal(signal.SIGINT)
                        break
                    if line == b"HEARTBEAT":
                        lease = time.monotonic() + protocol.LEASE_SECONDS
                    elif line != b"STATS":
                        raise ValueError("INVALID_CONTROL")
                    if now >= next_stats and len(pending) < limit:
                        next_stats = now + 1
                        pending.extend(protocol.status_frame("STATS", session=session,
                            bytes_read=sent_bytes, peak_queue_bytes=peak_queue, elapsed_ms=int((now - began) * 1000)))
                if len(commands) > 64:
                    raise ValueError("CONTROL_TOO_LONG")
            if pipe in readable:
                chunk = os.read(pipe.fileno(), protocol.MAX_FRAME)
                if chunk:
                    sent_bytes += len(chunk)
                    pending.extend(protocol.frame(b"D", chunk))
                    peak_queue = max(peak_queue, len(pending))
                else:
                    pipe = None
                    if not stopping:
                        raise RuntimeError("TRACER_EXITED")
            if conn in writable:
                try:
                    written = conn.send(pending)
                    del pending[:written]
                    partial_written = bool(pending)
                except BlockingIOError:
                    pass
    except (OSError, ValueError, RuntimeError) as exc:
        if partial_written and pending:
            exc._unaligned_stream = True
        raise
    proc.wait(timeout=max(0.1, stopping - time.monotonic()))
    return {"bytes_read": sent_bytes, "peak_queue_bytes": peak_queue,
            "elapsed_ms": int((time.monotonic() - began) * 1000)}


def _trusted_kheaders(kheaders: Path, *, expected_uid: int = 0) -> bool:
    """Return True only if kheaders is owned by expected_uid, non-symlinked, and non-go-writable."""
    def _safe_entry(path: Path, *, expect_dir: bool | None = None) -> bool:
        try:
            st = os.lstat(path)
        except OSError:
            return False
        if stat.S_ISLNK(st.st_mode):
            return False
        if st.st_uid != expected_uid or (st.st_mode & 0o022) != 0:
            return False
        if expect_dir is True and not stat.S_ISDIR(st.st_mode):
            return False
        if expect_dir is False and not stat.S_ISREG(st.st_mode):
            return False
        return True

    if not _safe_entry(kheaders, expect_dir=True):
        return False
    if not _safe_entry(kheaders / "include", expect_dir=True):
        return False
    if not _safe_entry(kheaders / "include/linux", expect_dir=True):
        return False
    if not _safe_entry(kheaders / "include/linux/kconfig.h", expect_dir=False):
        return False
    if not _safe_entry(kheaders / "include/generated", expect_dir=True):
        return False
    for root, dirs, files in os.walk(kheaders, followlinks=False):
        root_path = Path(root)
        if not _safe_entry(root_path, expect_dir=True):
            return False
        for name in dirs:
            if not _safe_entry(root_path / name, expect_dir=True):
                return False
        for name in files:
            if not _safe_entry(root_path / name, expect_dir=False):
                return False
    return True


def collect(conn, target_fd, source, profile=None):
    env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8",
           "BPFTRACE_MAX_MAP_KEYS": "65536", "BPFTRACE_PERF_RB_PAGES": "2048"}
    kheaders = PROBE.with_name("kheaders")
    if (not Path(f"/lib/modules/{os.uname().release}/build/include/linux/kconfig.h").is_file()
            and _trusted_kheaders(kheaders)):
        env["BPFTRACE_KERNEL_SOURCE"] = env["BPFTRACE_KERNEL_BUILD"] = str(kheaders)
    with PROBE.open("rb") as lock, tempfile.TemporaryFile() as errors:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("BUSY") from exc
        if select.select([target_fd], [], [], 0)[0]:
            raise RuntimeError("TARGET_EXITED")
        if profile:
            session = secrets.token_hex(12)
            conn.sendall(protocol.status_frame("ATTACHING", session=session, profile=profile))
        else:
            conn.settimeout(None)
        proc = subprocess.Popen([BPFTRACE, "-B", "none", "-e", source], stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE if profile else conn, stderr=errors, env=env, cwd="/")
        try:
            if profile:
                with proc.stdout:
                    try:
                        stats = relay(conn, target_fd, proc, session)
                    except RuntimeError as exc:
                        if str(exc) != "TRACER_EXITED":
                            raise
                        proc.wait(timeout=2)
                        errors.seek(0)
                        raise RuntimeError(f"TRACER_EXITED {proc.returncode}: "
                                           + errors.read(1200).decode(errors="replace")) from exc
            else:
                with os.fdopen(os.pidfd_open(proc.pid), "rb", buffering=0) as tracer:
                    ready, _, _ = select.select([conn, target_fd, tracer], [], [], 86400)
                    if not ready:
                        raise TimeoutError("SESSION_TIMEOUT")
                    if tracer not in ready:
                        proc.send_signal(signal.SIGINT)
                proc.wait(timeout=protocol.STOP_GRACE)
        finally:
            conn.settimeout(2)
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        if proc.returncode:
            errors.seek(0)
            detail = errors.read(1500).decode(errors="replace")
            raise RuntimeError(f"bpftrace exited {proc.returncode}: {detail}")
        if profile:
            conn.sendall(protocol.status_frame("DONE", session=session, exit_code=proc.returncode, **stats))
        else:
            conn.sendall(b"TRACEKV_DONE\n")


def serve(conn):
    peer, uid, _ = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    if uid != os.stat("/run/tracekv-ebpf.sock").st_uid:
        raise PermissionError("Unexpected TraceKV user")
    conn.settimeout(3)
    with conn.makefile("rb", buffering=0) as stream:
        request = stream.readline(128)
    if not request.endswith(b"\n"):
        raise ValueError("Incomplete request")
    v2 = request.startswith(b"START ")
    try:
        dispatch(conn, request, peer, uid)
    except (OSError, ValueError, OverflowError, RuntimeError, subprocess.SubprocessError) as exc:
        if getattr(exc, "_unaligned_stream", False):
            return
        detail = " ".join(str(exc).split())[:1600]
        conn.settimeout(2)
        try:
            conn.sendall(protocol.status_frame("ERROR", message=detail) if v2
                         else f"TRACEKV_ERROR {detail}\n".encode())
        except OSError:
            pass


def dispatch(conn, request, peer, uid):
    check_environment()
    source = PROBE.read_bytes()
    digest = hashlib.sha256(source).hexdigest().encode()
    if request == b"STATUS 2\n":
        with PROBE.open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                busy = False
            except BlockingIOError:
                busy = True
        missing = {profile: missing_events(profile) for profile in PROFILES}
        info = {"digest": digest.decode(), "busy": busy, "missing": missing}
        conn.sendall(b"TRACEKV_V2 " + json.dumps(info).encode() + b"\n")
        return
    if request == b"STATUS\n":
        if missing_events("full"):
            raise PermissionError("Missing required kernel tracepoints")
        conn.sendall(b"TRACEKV_V1 " + digest + b"\n")
        return
    parts = request.split()
    if len(parts) == 5 and parts[0] == b"START" and parts[3].isdigit():
        start_ticks = int(parts[3])
        profile = parts[4].decode("ascii")
    elif len(parts) == 3 and parts[0] == b"COLLECT":
        start_ticks = profile = None
    else:
        raise ValueError("Invalid TraceKV collector request")
    if parts[1] != digest or not parts[2].isdigit():
        raise ValueError("Invalid TraceKV collector request")
    leader = int(parts[2])
    with os.fdopen(os.pidfd_open(leader), "rb", buffering=0) as target:
        verify_child(leader, peer, uid, start_ticks)
        missing = missing_events(profile or "full")
        if missing:
            raise RuntimeError("MISSING_TRACEPOINTS " + ", ".join(missing))
        collect(conn, target, program(source.decode(), uid, leader, profile or "full"), profile)


if __name__ == "__main__":
    with socket.socket(fileno=0) as connection:
        try:
            serve(connection)
        except (OSError, ValueError, OverflowError, RuntimeError, subprocess.SubprocessError) as exc:
            detail = " ".join(str(exc).split())[:1600]
            try:
                connection.sendall(f"TRACEKV_ERROR {detail}\n".encode())
            except OSError:
                pass
