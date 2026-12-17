"""Fixed probe profiles shared by the runner and the isolated systemd service."""
import re


PROFILES = {
    "full": ("scheduler", "cpu_runtime", "page_fault", "reclaim", "compaction", "futex"),
    "light": ("scheduler", "cpu_runtime"),
    "memory": ("page_fault", "reclaim", "compaction"),
    "sync": ("scheduler", "cpu_runtime", "futex"),
}

# Each entry maps the final kernel counter to the parsed observation counter.
COUNTERS = {
    "scheduler": {"matched": "event_count", "runwait_matched": "runwait_event_count"},
    "cpu_runtime": {"oncpu_matched": "oncpu_event_count"},
    "page_fault": {"user_faults": "user_fault_count", "kernel_faults": "kernel_fault_count"},
    "reclaim": {"reclaim_matched": "reclaim_event_count"},
    "compaction": {"compact_matched": "compaction_event_count"},
    "futex": {"futex_matched": "futex_event_count"},
}

TRACEPOINTS = {
    "scheduler": ("sched:sched_wakeup", "sched:sched_wakeup_new", "sched:sched_switch"),
    "cpu_runtime": (),  # shares sched_switch
    "page_fault": ("exceptions:page_fault_user", "exceptions:page_fault_kernel"),
    "reclaim": ("vmscan:mm_vmscan_direct_reclaim_begin", "vmscan:mm_vmscan_direct_reclaim_end"),
    "compaction": ("compaction:mm_compaction_begin", "compaction:mm_compaction_end"),
    "futex": ("syscalls:sys_enter_futex", "syscalls:sys_exit_futex"),
}


def tracepoints(profile):
    if profile not in PROFILES:
        raise ValueError("Unsupported eBPF probe set")
    return ("sched:sched_process_exit", *(name for group in PROFILES[profile] for name in TRACEPOINTS[group]))


def select_probes(source, profile):
    """Select complete top-level blocks. Keep only cleanup for maps with writers."""
    enabled = set(tracepoints(profile))
    if profile == "full":
        return source
    seen = set()

    def select(match):
        name = match[1]
        seen.add(name)
        return match[0] if name in enabled else ""

    source = re.sub(r"^tracepoint:([\w:]+)\n\{\n.*?^\}\n", select, source, flags=re.M | re.S)
    if seen != set(tracepoints("full")) or set(re.findall(r"^tracepoint:(\S+)", source, re.M)) != enabled:
        raise ValueError("Unsupported TraceKV probe template")
    if "scheduler" not in PROFILES[profile]:
        source = source.replace("    if (TRACEKV_LOCAL_PIDS) {\n        delete(@local_tid[args.pid]);\n    }\n", "")
    # A bpftrace map referenced only by delete()/clear() has no inferred type.
    maps = {"scheduler": ("local_tid", "enqueue_ts", "preempt_ts", "on_cpu_start"),
            "reclaim": ("reclaim_start",), "compaction": ("compact_start",), "futex": ("futex_start",)}
    for group, names in maps.items():
        if group in PROFILES[profile]:
            continue
        for name in names:
            source = re.sub(r"^    if \(@" + name + r"\[args\.pid\] != 0\) \{\n.*?^    \}\n",
                            "", source, flags=re.M | re.S)
            source = re.sub(r"^ +clear\(@" + name + r"\);\n", "", source, flags=re.M)
            if "@" + name in source:
                raise ValueError("Unexpected disabled probe map: " + name)
    return source
