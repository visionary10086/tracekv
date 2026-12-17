"""Socket protocol v2. The privileged side never decodes client-supplied JSON."""
import json
import struct

HEADER = struct.Struct("!cI")
MAX_FRAME = 65536
PING_INTERVAL = 5
LEASE_SECONDS = 30
STOP_GRACE = 8


def frame(kind, payload):
    if len(payload) > MAX_FRAME:
        raise ValueError("Oversized collector frame")
    return HEADER.pack(kind, len(payload)) + payload


def status_frame(event, **details):
    return frame(b"S", json.dumps(dict(event=event, **details), separators=(",", ":")).encode())


def frames(stream):
    while True:
        header = stream.read(HEADER.size)
        if len(header) != HEADER.size:
            raise ConnectionError("Collector disconnected without a final status")
        kind, size = HEADER.unpack(header)
        if kind not in (b"S", b"D") or not 0 < size <= MAX_FRAME:
            raise ValueError("Invalid collector frame header")
        payload = stream.read(size)
        if len(payload) != size:
            raise ConnectionError("Truncated collector frame")
        yield kind, payload
