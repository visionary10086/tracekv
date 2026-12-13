"""Socket-activated, fixed-probe Linux collector. Install beside the trusted .bt file."""
import fcntl
import hashlib
import os
from pathlib import Path
import select
import signal
import socket
import struct
import subprocess
import tempfile


PROBE = Path(__file__).with_name("telemetry_full.bt")
BPFTRACE = "/usr/bin/bpftrace"
SCOPE = """$session = (struct pid *)curtask->signal->pids[3];
    $sid = (struct upid *)((uint64)$session + offsetof(struct pid, numbers) + sizeof(struct upid) * $session->level);
    $scope_ok = uid == TRACEKV_UID && curtask->cred->euid.val == TRACEKV_UID &&
                $sid->nr == TRACEKV_SESSION && (uint64)$sid->ns == @tracekv_pidns;"""


def program(source, uid, leader):
    if source.count("$scope_ok = 1;") != 9:
        raise ValueError("Unsupported TraceKV telemetry scope")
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
    if not os.access("/sys/kernel/tracing/events/sched/sched_switch/format", os.R_OK):
        raise PermissionError("Scheduler tracefs is unavailable")


def verify_child(leader, peer, uid):
    proc = Path(f"/proc/{leader}")
    fields = (proc / "stat").read_bytes().rsplit(b")", 1)[1].split()
    if proc.stat().st_uid != uid or int(fields[1]) != peer or os.getsid(leader) != leader:
        raise PermissionError("Target must be the requesting user's direct child and session leader")
    if not any(arg.endswith(b"/tools/launch_vllm.py") for arg in (proc / "cmdline").read_bytes().split(b"\0")):
        raise PermissionError("Expected a TraceKV vLLM launcher")


def collect(conn, target_fd, source):
    env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8",
           "BPFTRACE_MAX_MAP_KEYS": "65536", "BPFTRACE_PERF_RB_PAGES": "1024"}
    with PROBE.open("rb") as lock, tempfile.TemporaryFile() as errors:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        proc = subprocess.Popen([BPFTRACE, "-B", "none", "-e", source], stdin=subprocess.DEVNULL,
                                stdout=conn, stderr=errors, env=env, cwd="/")
        try:
            with os.fdopen(os.pidfd_open(proc.pid), "rb", buffering=0) as tracer:
                ready, _, _ = select.select([conn, target_fd, tracer], [], [])
                if tracer not in ready:
                    proc.send_signal(signal.SIGINT)
            proc.wait(timeout=8)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        if proc.returncode:
            errors.seek(0)
            detail = errors.read(1500).decode(errors="replace")
            raise RuntimeError(f"bpftrace exited {proc.returncode}: {detail}")
        conn.sendall(b"TRACEKV_DONE\n")


def serve(conn):
    peer, uid, _ = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    if uid != os.stat("/run/tracekv-ebpf.sock").st_uid:
        raise PermissionError("Unexpected TraceKV user")
    conn.settimeout(3)
    with conn.makefile("rb", buffering=0) as stream:
        request = stream.readline(128)
    conn.settimeout(None)
    check_environment()
    source = PROBE.read_bytes()
    digest = hashlib.sha256(source).hexdigest().encode()
    if request == b"STATUS\n":
        conn.sendall(b"TRACEKV_V1 " + digest + b"\n")
        return
    action, version, number = request.split()
    if action != b"COLLECT" or version != digest or not number.isdigit():
        raise ValueError("Invalid TraceKV collector request")
    leader = int(number)
    with os.fdopen(os.pidfd_open(leader), "rb", buffering=0) as target:
        verify_child(leader, peer, uid)
        collect(conn, target, program(source.decode(), uid, leader))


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
