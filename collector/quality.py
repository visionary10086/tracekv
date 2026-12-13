"""Reconcile the complete probe stream before applying measurement-window filters."""
from collector.ebpf.probe_registry import COUNTERS, PROFILES


def reconcile(stats, profile):
    probes = {}
    issues = []
    total_lost = 0
    complete = True
    for group, mapping in COUNTERS.items():
        if group not in PROFILES[profile]:
            probes[group] = {"status": "disabled", "kernel": None, "parsed": None, "lost": None}
            continue
        parsed = sum(getattr(stats, field) for field in mapping.values())
        known = all(key in stats.kernel_counts for key in mapping)
        kernel = sum(stats.kernel_counts[key] for key in mapping) if known else None
        # A small negative difference (parsed slightly above kernel) can occur
        # from non-atomic multi-core bpftrace scalar increments while per-CPU
        # printf ring buffers remain lossless. Only flag counter_mismatch when
        # the negative gap exceeds a tight 1% / 5-event race tolerance.
        race_delta = 0
        if not known:
            status = "missing_counters"
        elif any(stats.kernel_counts[k] < getattr(stats, v) for k, v in mapping.items()):
            exceeded = False
            for k, v in mapping.items():
                p_val = getattr(stats, v)
                k_val = stats.kernel_counts[k]
                if k_val < p_val:
                    gap = p_val - k_val
                    race_delta += gap
                    if gap > max(5, int(p_val * 0.01)):
                        exceeded = True
            if exceeded:
                status = "counter_mismatch"
            elif stats.parser_error_count:
                status = "parse_errors"
            elif kernel > parsed:
                status = "loss"
            else:
                status = "ok"
        elif stats.parser_error_count:
            status = "parse_errors"
        else:
            status = "loss" if kernel > parsed else "ok"
        lost = max(0, kernel - parsed) if status in ("ok", "loss") else None
        if lost is None:
            complete = False
        else:
            total_lost += lost
        if status != "ok":
            issues.append(f"{group}.{status}")
        entry = {"status": status, "kernel": kernel, "parsed": parsed, "lost": lost}
        if race_delta and status == "ok":
            entry["counter_race_delta"] = race_delta
        probes[group] = entry
    if stats.map_overflow_count:
        issues.append("map_overflow")
    return {"status": "degraded" if issues else "ok", "issues": issues,
            "scope": "stream_before_target_and_time_filters", "probes": probes,
            "parser_errors": stats.parser_error_count, "filtered_events": stats.filtered_count,
            "dropped_events": total_lost if complete else None}


def comparable(sources):
    """All members must have usable evidence from the same probe configuration."""
    profiles = set()
    for sched in sources:
        if (sched.get("status") != "ok" or not sched.get("event_count")
                or (sched.get("quality") or {}).get("status") != "ok"):
            return False
        profiles.add((sched.get("probe_set"), sched.get("access_mode"),
                      sched.get("protocol_version"), sched.get("probe_digest")))
    return len(profiles) == 1
