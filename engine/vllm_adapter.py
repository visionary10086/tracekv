"""Read vLLM Prometheus counters and derive one sampling-window KV snapshot."""
import math
import time
import urllib.request
from engine.histograms import histograms, deltas, series


def _totals(rows):
    """Totals for raw counters. Ratios and deltas require a single label set."""
    values = {}
    for row in rows:
        name = row["name"]
        total = values.get(name, 0.0) + row["value"]
        if math.isfinite(total):
            values[name] = total
    return values


def parse_metrics(body):
    return _totals(series(body))


class VllmAdapter:
    def __init__(self, url="http://127.0.0.1:8000/metrics", *, timeout=2):
        self.timeout = timeout
        self.previous_labels = None
        self.url = url
        self.previous = None
        self.last_counters = {}
        self.last_deltas = {}
        self.last_sample_monotonic = None
        self.last_window_ms = None
        self.previous_histograms = None
        self.last_histograms = []
        self.last_series = []

    def sample(self):
        with urllib.request.urlopen(self.url, timeout=self.timeout) as response:
            body = response.read().decode("utf-8")
            self.last_series = series(body)
            current = _totals(self.last_series)
            raw_histograms = histograms(body)
            self.last_histograms = deltas(raw_histograms, self.previous_histograms)
            self.previous_histograms = raw_histograms
        sampled_at = time.monotonic()
        if self.last_sample_monotonic is not None:
            self.last_window_ms = max(1, round((sampled_at - self.last_sample_monotonic) * 1000))
        self.last_sample_monotonic = sampled_at
        self.last_counters = {key: value for key, value in current.items() if key.endswith("_total")}
        self.last_deltas = {}
        # Scalar dashboard values require one label set. Never sum engine ratios
        # or hide a per-engine counter reset behind another engine's increase.
        scalar = {}
        labels = {}
        for name in ("kv_cache_usage_perc","num_requests_running","num_requests_waiting",
                     "prefix_cache_queries_total","prefix_cache_hits_total"):
            values=[r for r in self.last_series if r["name"]==name]
            scalar[name] = values[0]["value"] if len(values) == 1 else None
            labels[name] = values[0]["labels"] if len(values) == 1 else None
        usage = scalar.get("kv_cache_usage_perc")
        running = scalar.get("num_requests_running")
        ratio = None
        query_labels = labels["prefix_cache_queries_total"]
        if (self.previous is not None and query_labels is not None
                and query_labels == labels["prefix_cache_hits_total"] == self.previous_labels):
            query = scalar.get("prefix_cache_queries_total")
            hits = scalar.get("prefix_cache_hits_total")
            old_query = self.previous.get("prefix_cache_queries_total")
            old_hits = self.previous.get("prefix_cache_hits_total")
            if None not in (query, hits, old_query, old_hits):
                dq, dh = query - old_query, hits - old_hits
                if 0 <= dh <= dq:
                    self.last_deltas = {"queries": dq, "hits": dh}
                    if dq > 0:
                        ratio = dh / dq
        self.previous_labels = query_labels if query_labels == labels["prefix_cache_hits_total"] else None
        self.previous = scalar
        waiting = scalar.get("num_requests_waiting")
        return {"waiting_requests": int(waiting) if waiting is not None and waiting >= 0 and waiting.is_integer() else None,
                "usage_ratio": usage if usage is not None and 0 <= usage <= 1 else None,
                "prefix_hit_ratio": ratio,
                "running_requests": int(running) if running is not None and running >= 0 and running.is_integer() else None}
