"""Unprivileged client of the local TraceKV telemetry service."""
from contextlib import contextmanager
import hashlib
import socket
import struct
import threading

from collector.cpu_scheduler import _TELEMETRY_FULL_PATH, process_stream


SOCKET_PATH = "/run/tracekv-ebpf.sock"


def probe_digest():
    return hashlib.sha256(_TELEMETRY_FULL_PATH.read_bytes()).hexdigest()


@contextmanager
def connect(request):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(3)
        conn.connect(SOCKET_PATH)
        _, owner, _ = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        if owner != 0:
            raise PermissionError("Unexpected TraceKV collector socket owner")
        conn.sendall((request + "\n").encode("ascii"))
        with conn.makefile("r", encoding="utf-8", errors="replace") as stream:
            yield conn, stream


def check_service():
    with connect("STATUS") as (_, stream):
        reply = stream.readline(2048).strip()
    if reply.startswith("TRACEKV_ERROR "):
        raise OSError(reply.removeprefix("TRACEKV_ERROR "))
    if reply != "TRACEKV_V1 " + probe_digest():
        raise OSError("Installed TraceKV probe differs from this checkout or service is unavailable")


def collect(run_id, path, leader, tids, ready, stop):
    request = f"COLLECT {probe_digest()} {leader}"
    with connect(request) as (conn, stream), path.open("w", encoding="utf-8") as output:
        conn.settimeout(None)
        finished = threading.Event()

        def stop_service():
            while not finished.wait(.1):
                if stop.is_set():
                    try:
                        conn.shutdown(socket.SHUT_WR)
                        if not finished.wait(11):
                            conn.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    break

        def events():
            for line in stream:
                if line.startswith("TRACEKV_ERROR "):
                    raise RuntimeError(line.removeprefix("TRACEKV_ERROR ").strip())
                if line == "TRACEKV_DONE\n":
                    return
                if line.startswith("HEADER|"):
                    ready.set()
                yield line
            raise RuntimeError("TraceKV collector disconnected before final counters")

        watcher = threading.Thread(target=stop_service, daemon=True, name="tracekv-ebpf-stop")
        watcher.start()
        try:
            result = process_stream(events(), run_id, output=output, target_pids=tids, target_only_output=True)
            result.bpftrace_exit_code = 0
            return result
        finally:
            finished.set()
            watcher.join(timeout=1)
