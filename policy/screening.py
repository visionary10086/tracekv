"""Plan paired screens from prefix observations, never from a workload name."""
from collections import Counter
from math import isfinite
from statistics import quantiles

from policy.acceptance import MAX_REGRESSION


def ordered(rows, n):
    if len(rows) != n or any(type(r.get("request_id")) is not int or not r.get("success") for r in rows):
        return []
    rows = sorted(rows, key=lambda r: r["request_id"])
    return rows if all(r["request_id"] == i for i, r in enumerate(rows)) else []


def screen_plan(rows, n):
    """Detect a strong turnover in two neighboring windows of 20 requests."""
    default = dict(requests=min(30, n), split=None)
    keys = [r.get("input_prefix_sha256") for r in ordered(rows, n)]
    width = 20
    if len(keys) < 2 * width or not all(keys):
        return default
    best = None
    for i in range(width, n - width + 1):
        left, right = Counter(keys[i-width:i]), Counter(keys[i:i+width])
        # Ignore isolated cold tickets and require recurring keys on both sides.
        lost = sum(v for k, v in left.items() if v >= 2 and not right[k])
        new = sum(v for k, v in right.items() if v >= 2 and not left[k])
        if min(lost, new) >= .6 * width:
            score = (min(lost, new), lost + new, -abs(2*i-n))
            if best is None or score > best[0]:
                best = (score, i)
    return dict(requests=n, split=best[1]) if best else default


def phase_check(before, after, plan):
    n, split = plan["requests"], plan["split"]
    a, b = ordered(before, n), ordered(after, n)
    missing = "phase_evidence_missing", []
    if not a or not b or not 2 <= split <= n - 2:
        return missing
    for x, y in zip(a, b):
        if not x.get("input_prefix_sha256") or x["input_prefix_sha256"] != y.get("input_prefix_sha256"):
            return missing
        for r in (x, y):
            v = r.get("ttft_ms")
            if type(v) not in (int, float) or not isfinite(v) or v <= 0:
                return missing
    gains = []
    for lo, hi in ((0, split), (split, n)):
        base, cand = (quantiles([r["ttft_ms"] for r in rows[lo:hi]], n=100, method="inclusive")[94]
                      for rows in (a, b))
        gains.append((base - cand) / base * 100)
    return ("phase_ttft_regression" if min(gains) < -100 * MAX_REGRESSION else None), gains
