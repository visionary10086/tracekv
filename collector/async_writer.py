"""Thread-safe asynchronous batched JSONL writer for low-overhead telemetry sampling."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any


class AsyncJsonlWriter:
    """Buffer JSONL rows in memory and flush them in batches on a background thread."""

    def __init__(self, flush_interval_s: float = 0.5, batch_size: int = 32) -> None:
        if flush_interval_s <= 0:
            raise ValueError("flush_interval_s must be positive")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self._flush_interval_s = float(flush_interval_s)
        self._batch_size = int(batch_size)
        self._cond = threading.Condition(threading.Lock())
        self._buffer: list[tuple[Path, str]] = []
        self._enqueue_seq = 0
        self._flushed_seq = 0
        self._flush_requested = False
        self._closed = False
        self._error: Exception | None = None
        self._thread = threading.Thread(target=self._run, name="tracekv-async-jsonl", daemon=True)
        self._thread.start()

    def write(self, path: Path | str, obj: Any) -> None:
        line = json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n"
        target = Path(path)
        with self._cond:
            if self._closed:
                raise RuntimeError("AsyncJsonlWriter is already closed")
            self._buffer.append((target, line))
            self._enqueue_seq += 1
            if len(self._buffer) >= self._batch_size:
                self._cond.notify_all()

    def _drain_batch(self, batch: list[tuple[Path, str]]) -> None:
        if not batch:
            return
        grouped: dict[Path, list[str]] = {}
        for target, line in batch:
            grouped.setdefault(target, []).append(line)
        for target, lines in grouped.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as handle:
                handle.writelines(lines)

    def _run(self) -> None:
        while True:
            with self._cond:
                while (
                    not self._closed
                    and not self._flush_requested
                    and len(self._buffer) < self._batch_size
                ):
                    self._cond.wait(timeout=self._flush_interval_s)
                    if self._buffer:
                        break
                if not self._buffer:
                    self._flushed_seq = self._enqueue_seq
                    self._flush_requested = False
                    self._cond.notify_all()
                    if self._closed:
                        return
                    continue
                batch = self._buffer
                self._buffer = []
                batch_seq = self._enqueue_seq
                self._flush_requested = False
            try:
                self._drain_batch(batch)
            except Exception as exc:
                with self._cond:
                    self._error = exc
            with self._cond:
                self._flushed_seq = max(self._flushed_seq, batch_seq)
                self._cond.notify_all()
                if self._closed and not self._buffer:
                    return

    def flush(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._cond:
            target_seq = self._enqueue_seq
            if self._flushed_seq >= target_seq and not self._buffer:
                return True
            self._flush_requested = True
            self._cond.notify_all()
            while self._flushed_seq < target_seq:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=remaining)
            return True

    def close(self, timeout: float = 5.0) -> None:
        with self._cond:
            self._closed = True
            self._flush_requested = True
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=max(0.0, float(timeout)))
        with self._cond:
            leftover = self._buffer
            self._buffer = []
            seq = self._enqueue_seq
        if leftover:
            self._drain_batch(leftover)
            with self._cond:
                self._flushed_seq = max(self._flushed_seq, seq)

    @property
    def last_error(self) -> Exception | None:
        with self._cond:
            return self._error

    def __enter__(self) -> AsyncJsonlWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
