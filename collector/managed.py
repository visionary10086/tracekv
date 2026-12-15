"""Unprivileged client of the local TraceKV telemetry service."""
from contextlib import contextmanager
import hashlib
import json
import socket
import struct
import threading
import time

from collector.cpu_scheduler import _TELEMETRY_FULL_PATH, process_stream
from collector.ebpf import protocol
from collector.ebpf.probe_registry import PROFILES


SOCKET_PATH = "/run/tracekv-ebpf.sock"


_PROBE_DIGEST_CACHE = {"stat": None, "digest": None}


def probe_digest():
    st = _TELEMETRY_FULL_PATH.stat()
    key = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)
    if _PROBE_DIGEST_CACHE["stat"] != key:
        _PROBE_DIGEST_CACHE["digest"] = hashlib.sha256(_TELEMETRY_FULL_PATH.read_bytes()).hexdigest()
        _PROBE_DIGEST_CACHE["stat"] = key
    return _PROBE_DIGEST_CACHE["digest"]


@contextmanager
def connect(request):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(3)
        conn.connect(SOCKET_PATH)
        _, owner, _ = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        if owner != 0:
            raise PermissionError("Unexpected TraceKV collector socket owner")
        conn.sendall((request + "\n").encode("ascii"))
        with conn.makefile("rb") as stream:
            yield conn, stream


def check_service():
    with connect("STATUS 2") as (_, stream):
        reply = stream.readline(4096)
    if reply.startswith(b"TRACEKV_V2 "):
        try:
            info = json.loads(reply.split(b" ", 1)[1])
            if info["digest"] != probe_digest():
                raise OSError("Installed TraceKV probe differs from this checkout")
            available = [key for key in PROFILES if info["missing"].get(key) == []]
            return {"protocol_version": 2, "probe_sets": available,
                    "missing_tracepoints": info["missing"], "busy": info["busy"]}
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise OSError("Invalid TraceKV service status") from exc
    # Original installations only support the fixed full probe.
    with connect("STATUS") as (_, stream):
        reply = stream.readline(2048).decode(errors="replace").strip()
    if reply.startswith("TRACEKV_ERROR "):
        raise OSError(reply.removeprefix("TRACEKV_ERROR "))
    if reply != "TRACEKV_V1 " + probe_digest():
        raise OSError("Installed TraceKV probe differs from this checkout or service is unavailable")
    return {"protocol_version": 1, "probe_sets": ["full"], "busy": None}


def _stream_v2(stream, profile, progress):
    partial = bytearray()
    session = None
    for kind, payload in protocol.frames(stream):
        if kind == b"S":
            info = json.loads(payload)
            event = info.pop("event")
            if event == "ERROR":
                raise RuntimeError(info["message"])
            if event == "ATTACHING" and not session and info.get("profile") == profile:
                session = info["session"]
            elif not session or info.get("session") != session or event not in ("STATS", "DONE"):
                raise RuntimeError("Unexpected collector status or session")
            if progress is not None:
                progress.update(service=info, session_id=session, last_status_ns=time.monotonic_ns())
            if event == "DONE":
                if partial or info.get("exit_code") != 0:
                    raise RuntimeError("Incomplete TraceKV event stream")
                return
            continue
        if not session:
            raise RuntimeError("Collector sent data before the session was accepted")
        partial.extend(payload)
        *lines, partial = partial.split(b"\n")
        if len(partial) > 4096:
            raise ValueError("Unterminated TraceKV event")
        for line in lines:
            yield line.decode(errors="replace")


def _stream_v1(stream):
    for raw in stream:
        line = raw.decode(errors="replace")
        if line.startswith("TRACEKV_ERROR "):
            raise RuntimeError(line.removeprefix("TRACEKV_ERROR ").strip())
        if line == "TRACEKV_DONE\n":
            return
        yield line
    raise RuntimeError("TraceKV collector disconnected before final counters")


def collect(run_id, path, leader, tids, ready, stop, *, version, profile, start_ticks, progress):
    if version == 2:
        request = f"START {probe_digest()} {leader} {start_ticks} {profile}"
    elif version == 1 and profile == "full":
        request = f"COLLECT {probe_digest()} {leader}"
    else:
        raise ValueError("Upgrade TraceKV collector to select this probe set")
    with connect(request) as (conn, stream), path.open("w", encoding="utf-8") as output:
        conn.settimeout(protocol.LEASE_SECONDS if version == 2 else None)
        finished = threading.Event()

        def stop_service():
            next_ping = time.monotonic() + protocol.PING_INTERVAL
            try:
                while not finished.wait(.1):
                    if stop.is_set():
                        if version == 2:
                            conn.sendall(b"STOP\n")
                        else:
                            conn.shutdown(socket.SHUT_WR)
                        if not finished.wait(protocol.STOP_GRACE + 3):
                            conn.shutdown(socket.SHUT_RDWR)
                        return
                    if version == 2 and time.monotonic() >= next_ping:
                        conn.sendall(b"HEARTBEAT\n")
                        next_ping = time.monotonic() + protocol.PING_INTERVAL
            except OSError:
                return

        def events():
            source = _stream_v2(stream, profile, progress) if version == 2 else _stream_v1(stream)
            for line in source:
                if line.startswith("HEADER|"):
                    ready.set()
                yield line

        watcher = threading.Thread(target=stop_service, daemon=True, name="tracekv-ebpf-stop")
        watcher.start()
        try:
            result = process_stream(events(), run_id, output=output, target_pids=tids, target_only_output=True,
                                    session_leader=leader, scoped_stream=True, progress=progress)
            result.bpftrace_exit_code = 0
            return result
        finally:
            finished.set()
            watcher.join(timeout=1)
