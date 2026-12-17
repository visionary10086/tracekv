"""Causal streaming detectors. Historical baselines exclude the point under test."""
from collections import deque
import math
import statistics


SOURCES = {
    "sma": "https://itl.nist.gov/div898/software/dataplot/refman1/auxillar/movecont.htm",
    "ewma": "https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc314.htm",
    "mad": "https://www.itl.nist.gov/div898/handbook/eda/section3/eda35h.htm",
    "cusum": "https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc313.htm",
    "m_of_n": "https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/alarm-evaluation.html",
}


class Detector:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.history = deque(maxlen=self.config.window)
        self.smoothed = None
        self.baseline = None
        self.cumulative = 0.0

    def update(self, value):
        cfg = self.config
        if type(value) not in (int, float) or not math.isfinite(value):
            self.reset()
            return {"status": "insufficient_data", "score": None, "baseline": None}
        sign = 1 if cfg.direction == "high" else -1
        score = None
        baseline = None
        if cfg.algorithm == "sma":
            self.history.append(value)
            if len(self.history) >= cfg.warmup:
                score = statistics.mean(self.history)
        elif cfg.algorithm == "ewma":
            self.smoothed = value if self.smoothed is None else cfg.alpha * value + (1 - cfg.alpha) * self.smoothed
            self.history.append(value)
            if len(self.history) >= cfg.warmup:
                score = self.smoothed
        elif cfg.algorithm == "mad":
            if len(self.history) >= cfg.warmup:
                baseline = statistics.median(self.history)
                mad = statistics.median(abs(point - baseline) for point in self.history)
                score = sign * (value - baseline) / max(cfg.min_scale, 1.4826 * mad)
            self.history.append(value)
        elif cfg.algorithm == "cusum":
            if self.baseline is None:
                self.history.append(value)
                if len(self.history) == cfg.warmup:
                    self.baseline = statistics.mean(self.history)
            else:
                self.cumulative = max(0, self.cumulative + sign * (value - self.baseline) - cfg.drift)
                score, baseline = self.cumulative, self.baseline
        elif cfg.algorithm == "m_of_n":
            self.history.append(sign * value >= sign * cfg.threshold)
            if len(self.history) == cfg.window:
                score = sum(self.history)
        else:
            raise ValueError("Unknown detector algorithm")

        if score is None:
            return {"status": "insufficient_data", "score": None, "baseline": baseline}
        if not math.isfinite(score):
            self.reset()
            return {"status": "insufficient_data", "score": None, "baseline": None}
        if cfg.algorithm == "m_of_n":
            breached = score >= cfg.breaches
        elif cfg.algorithm in ("mad", "cusum"):
            breached = score >= cfg.threshold
        else:
            breached = sign * score >= sign * cfg.threshold
        return {"status": "triggered" if breached else "clear", "score": score, "baseline": baseline}


def evaluate_series(rule, points, max_gap_seconds):
    detector = Detector(rule)
    previous = None
    previous_scope = None
    alarm_count, usable_count, resets = 0, 0, 0
    recent = deque(maxlen=200)
    final_status = "insufficient_data"
    for point in points:
        timestamp = point["timestamp"]
        scope = point.get("scope")
        out_of_order = previous is not None and (
            timestamp < previous or (timestamp == previous and rule.series not in ("ttft_ms", "reload_ms"))
        )
        if previous is not None and (
            out_of_order or scope != previous_scope
            or (max_gap_seconds is not None and timestamp - previous > max_gap_seconds)
        ):
            detector.reset()
            resets += 1
            if out_of_order:
                previous, previous_scope = None, None
                final_status = "insufficient_data"
                continue
        value = point["value"]
        if type(value) not in (int, float) or not math.isfinite(value):
            resets += 1
            value = None
            point = dict(point, value=None)
        result = detector.update(value)
        final_status = result["status"]
        alarm_count += final_status == "triggered"
        usable_count += final_status != "insufficient_data"
        recent.append(dict(point, **result))
        previous, previous_scope = timestamp, scope
    return {
        "id": rule.id, "name": rule.name, "algorithm": rule.algorithm, "series": rule.series,
        "status": "triggered" if alarm_count else "clear" if usable_count else "insufficient_data",
        "final_status": final_status, "alarm_count": alarm_count,
        "evaluated_points": usable_count, "state_resets": resets,
        "parameters": rule.model_dump(), "recent_points": list(recent),
        "recent_points_truncated": len(points) > len(recent),
        "paper_ids": [], "source_urls": [SOURCES[rule.algorithm]],
        "next_action": rule.next_action, "next_check": "在相同输入与采样周期下复核时序异常及缓存策略变化。",
    }
