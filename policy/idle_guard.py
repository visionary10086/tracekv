"""Low-interference idle scheduling gate for active probes and background exploration."""
from __future__ import annotations

import math
import time
from typing import Any


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _extract_int(snapshot: dict[str, Any], flat_key: str, nested_section: str, nested_key: str) -> int:
    raw = snapshot.get(flat_key)
    if raw is None:
        section = snapshot.get(nested_section)
        if isinstance(section, dict):
            raw = section.get(nested_key)
    val = _finite_number(raw)
    return max(0, int(val)) if val is not None else 0


def _extract_float(
    snapshot: dict[str, Any],
    flat_keys: tuple[str, ...],
    nested_section: str,
    nested_key: str,
) -> float | None:
    for key in flat_keys:
        if key in snapshot:
            val = _finite_number(snapshot.get(key))
            if val is not None:
                return val
    section = snapshot.get(nested_section)
    if isinstance(section, dict):
        return _finite_number(section.get(nested_key))
    return None


class IdleGuard:
    """Gate active probe scheduling so foreground traffic is never disturbed."""

    def __init__(
        self,
        high_gpu_util_pct: float = 85.0,
        high_kv_usage: float = 0.80,
        base_backoff_seconds: float = 60.0,
        max_backoff_seconds: float = 1800.0,
        no_gain_threshold: int = 2,
    ) -> None:
        self.high_gpu_util_pct = float(high_gpu_util_pct)
        self.high_kv_usage = float(high_kv_usage)
        self.base_backoff_seconds = float(base_backoff_seconds)
        self.max_backoff_seconds = float(max_backoff_seconds)
        self.no_gain_threshold = max(1, int(no_gain_threshold))
        self.consecutive_no_gain: int = 0
        self.current_backoff_seconds: float = 0.0
        self.next_allowed_at: float | None = None

    def _running_and_waiting(self, snapshot: dict[str, Any] | None) -> tuple[int, int]:
        snap = snapshot if isinstance(snapshot, dict) else {}
        running = _extract_int(snap, "running_requests", "kv", "running_requests")
        waiting = _extract_int(snap, "waiting_requests", "kv", "waiting_requests")
        return running, waiting

    def evaluate(self, snapshot: dict[str, Any] | None, *, now: float | None = None) -> dict[str, Any]:
        """Evaluate whether a new active probe may run under current load and backoff state."""
        snap = snapshot if isinstance(snapshot, dict) else {}
        current_time = time.monotonic() if now is None else float(now)

        running, waiting = self._running_and_waiting(snap)
        if running > 0:
            return {
                "action": "pause_active_probe",
                "reason": "foreground_generating",
                "allow_new_probe": False,
            }
        if waiting > 0:
            return {
                "action": "pause_active_probe",
                "reason": "foreground_waiting",
                "allow_new_probe": False,
            }

        gpu_util = _extract_float(
            snap,
            ("gpu_util_pct", "gpu_utilization_pct", "utilization_pct"),
            "gpu",
            "utilization_pct",
        )
        kv_usage = _extract_float(
            snap,
            ("kv_usage", "usage_ratio"),
            "kv",
            "usage_ratio",
        )
        if (gpu_util is not None and gpu_util >= self.high_gpu_util_pct) or (
            kv_usage is not None and kv_usage >= self.high_kv_usage
        ):
            return {
                "action": "lightweight_only",
                "reason": "high_gpu_load",
                "allow_new_probe": False,
            }

        if self.next_allowed_at is not None and current_time < self.next_allowed_at:
            retry_after = round(max(0.0, self.next_allowed_at - current_time), 3)
            return {
                "action": "backoff_wait",
                "reason": "no_gain_backoff",
                "allow_new_probe": False,
                "retry_after_seconds": retry_after,
            }

        return {
            "action": "allow",
            "reason": "model_idle",
            "allow_new_probe": True,
        }

    def should_abort_probe(self, snapshot: dict[str, Any] | None) -> bool:
        """Immediately abort submitting new probe requests as soon as foreground traffic arrives."""
        running, waiting = self._running_and_waiting(snapshot)
        return running > 0 or waiting > 0

    def record_outcome(self, has_gain: bool, *, now: float | None = None) -> float:
        """Update exponential backoff after consecutive no-gain rounds; reset on gain."""
        current_time = time.monotonic() if now is None else float(now)
        if has_gain:
            self.consecutive_no_gain = 0
            self.current_backoff_seconds = 0.0
            self.next_allowed_at = None
            return 0.0

        self.consecutive_no_gain += 1
        if self.consecutive_no_gain < self.no_gain_threshold:
            self.current_backoff_seconds = 0.0
            self.next_allowed_at = None
            return 0.0

        exponent = self.consecutive_no_gain - self.no_gain_threshold
        backoff = min(self.max_backoff_seconds, self.base_backoff_seconds * (2 ** exponent))
        self.current_backoff_seconds = float(backoff)
        self.next_allowed_at = current_time + self.current_backoff_seconds
        return self.current_backoff_seconds
