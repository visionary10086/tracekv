"""Evidence-backed KV monitoring and bounded next-experiment proposals."""
from datetime import datetime
import hashlib
import json
import math
import operator

from contracts.monitoring import METRICS, Condition, MonitoringProfile
from contracts.cache import CPU_POLICIES


PAPERS = {
    "pagedattention": {
        "title": "Efficient Memory Management for Large Language Model Serving with PagedAttention",
        "url": "https://arxiv.org/html/2309.06180v1", "section": "4.5, 7.3",
        "adopted": "联合检查 KV 容量、等待与抢占，比较交换和重新计算的代价。",
    },
    "radixattention": {
        "title": "SGLang: Efficient Execution of Structured Language Model Programs",
        "url": "https://arxiv.org/html/2312.07104v2", "section": "3, 6.3",
        "adopted": "按 token 加权复用率，并联合观察淘汰、占用和低命中。",
    },
    "cachegen": {
        "title": "CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving",
        "url": "https://arxiv.org/html/2310.07240v6", "section": "3, 5.3",
        "adopted": "检查缓存加载成本；CPU/GPU 搬运监测是对论文网络场景的工程迁移。",
    },
}
RULES = {
    "capacity_pressure": ("持续 GPU KV 压力", "pagedattention", "compare_cpu_lru",
                          "固定 GPU 预算，对照 GPU-only 与 CPU LRU，核对外部命中和恢复成本。"),
    "prefix_reuse": ("前缀复用不足", "radixattention", "observe",
                     "下一轮对照共享与非共享长前缀，固定请求内容并记录请求顺序。"),
    "offload_cost": ("CPU 回读成本偏高", "cachegen", "compare_gpu_only",
                     "固定输入与 GPU 预算，对照启用和关闭 CPU 卸载，并检查 TTFT 与完成回读。"),
    "cache_churn": ("CPU 缓存淘汰与低复用", "radixattention", "observe",
                     "下一轮分别使用热点重访、顺序扫描和热点切换，核查 LRU 淘汰及连续可恢复前缀。"),
    "host_memory": ("整机内存余量偏低", "pagedattention", "compare_gpu_only",
                     "核查整机内存来源，在下一轮对照关闭 CPU 卸载。"),
}
OPS = {"ge": operator.ge, "gt": operator.gt, "le": operator.le, "lt": operator.lt}


def catalog():
    from policy.detectors import SOURCES
    return {
        "version": "1.0", "default_profile": MonitoringProfile().model_dump(),
        "profile_schema": MonitoringProfile.model_json_schema(),
        "metrics": list(METRICS), "papers": PAPERS,
        "rules": [{"id": key, "name": rule[0], "paper": rule[1], "next_action": rule[2]}
                  for key, rule in RULES.items()],
        "composition": "all / any；组合引用启用的基础规则或自定义规则。",
        "detectors": [{"id": key, "source_url": url} for key, url in SOURCES.items()],
        "detector_series": ["kv_usage", "prefix_hit_ratio", "waiting_requests", "host_available_mb", "ttft_ms", "reload_ms"],
    }


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def percentile(values):
    return sorted(values)[max(0, math.ceil(len(values) * .95) - 1)] if values else None


def combine(states, mode):
    """Three-valued logic preserves missing evidence in AND/OR expressions."""
    decisive = "clear" if mode == "all" else "triggered"
    if decisive in states:
        return decisive
    if "insufficient_data" in states:
        return "insufficient_data"
    return "triggered" if mode == "all" else "clear"


def epoch(value):
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None


def collect_metrics(manifest, samples, transfers, occupancy, records, profile):
    metrics = {name: {"value": None, "observations": 0} for name in METRICS}
    quality = {"excluded_samples": 0, "invalid_counter_intervals": 0, "duplicate_jobs": 0}
    start = epoch(manifest.get("measurement_started_at_utc"))
    end = epoch(manifest.get("measurement_finished_at_utc"))
    anchor = manifest.get("clock_anchor") or {}
    bounded = start is not None and end is not None and start <= end

    def in_window(row, timestamp="timestamp"):
        stamp = epoch(row.get(timestamp))
        return bounded and stamp is not None and start <= stamp <= end

    def put(name, value, count):
        metrics[name] = {"value": value, "observations": count}

    usable = [row for row in samples if in_window(row) and not row.get("synthetic")]
    quality["excluded_samples"] = len(samples) - len(usable)
    usages, waiting, memory, streaks = [], [], [], []
    streak = 0
    previous = None
    last_timestamp = None
    combined_hits, combined_queries = [], []
    counter_values = {"queries": [], "hits": [], "external_hits": [], "preemptions": []}
    for row in usable:
        timestamp = epoch(row["timestamp"])
        if last_timestamp is not None and timestamp <= last_timestamp:
            previous, streak = None, 0
            quality["excluded_samples"] += 1
            continue
        max_gap = max(.25, manifest["config"].get("sample_interval_ms", 1000) / 1000) * 3
        if last_timestamp is not None and timestamp - last_timestamp > max_gap:
            previous, streak = None, 0
        last_timestamp = timestamp
        kv = row.get("kv", {})
        valid = row.get("sources", {}).get("kv") == "vllm"
        labels = kv.get("metric_labels", [])
        single = not labels or all(sum(item["name"] == name for item in labels) <= 1
                                   for name in {item["name"] for item in labels})
        usage = number(kv.get("usage_ratio")) if valid and single else None
        streak = streak + 1 if usage is not None and profile.thresholds.gpu_pressure_ratio <= usage <= 1 else 0
        streaks.append(streak)
        if usage is not None and usage <= 1:
            usages.append(usage)
        queued = number(kv.get("waiting_requests")) if valid and single else None
        if queued is not None:
            waiting.append(queued)
        available = number(row.get("system", {}).get("mem_available_mb"))
        if row.get("sources", {}).get("system") in ("proc", "proc+ebpf_sched") and available is not None:
            memory.append(available)

        current = kv.get("counters", {}) if valid and single else {}
        identity = sorted((item["name"], json.dumps(item["labels"], sort_keys=True)) for item in labels)
        if previous is not None and previous[1] == identity:
            old = previous[0]
            query_name, hit_name = "prefix_cache_queries_total", "prefix_cache_hits_total"
            values = [number(mapping.get(name)) for mapping in (old, current) for name in (query_name, hit_name)]
            if None not in values:
                dq, dh = values[2] - values[0], values[3] - values[1]
                if dq >= 0 and 0 <= dh <= dq:
                    counter_values["queries"].append(dq)
                    counter_values["hits"].append(dh)
                    external_name = "external_prefix_cache_hits_total"
                    a, b = number(old.get(external_name)), number(current.get(external_name))
                    if a is None and b is None and manifest["config"].get("policy") == "gpu_only":
                        a, b = 0, 0
                    if a is not None and b is not None and 0 <= b - a <= dq - dh:
                        combined_queries.append(dq)
                        combined_hits.append(dh + b - a)
                else:
                    quality["invalid_counter_intervals"] += 1
            for key, name in (("external_hits", "external_prefix_cache_hits_total"),
                              ("preemptions", "num_preemptions_total")):
                a, b = number(old.get(name)), number(current.get(name))
                if a is not None and b is not None and b >= a:
                    counter_values[key].append(b - a)
        previous = (current, identity)

    for name, values, reduce in (
        ("kv_usage_peak", usages, max), ("waiting_requests_peak", waiting, max),
        ("host_available_mb_min", memory, min),
    ):
        put(name, reduce(values) if values else None, len(values))
    put("kv_high_usage_streak", max(streaks) if usages else None, len(usages))
    for key, target in (("queries", "prefix_queries"), ("hits", "prefix_hits"),
                        ("external_hits", "external_hits"), ("preemptions", "preemptions")):
        values = counter_values[key]
        put(target, sum(values) if values else None, len(values))
    queries = metrics["prefix_queries"]["value"]
    hits = metrics["prefix_hits"]["value"]
    put("prefix_hit_ratio", hits / queries if queries else None, metrics["prefix_queries"]["observations"])
    combined_query_count = sum(combined_queries)
    put("total_hit_ratio", sum(combined_hits) / combined_query_count if combined_query_count else None,
        len(combined_queries))
    metrics["total_hit_ratio"]["queried_tokens"] = combined_query_count
    successful = [r for r in records if in_window(r, "started_at_utc") and r.get("success") and not r.get("synthetic")]
    ttft = [number(r.get("ttft_ms")) for r in successful]
    ttft = [value for value in ttft if value is not None]
    put("ttft_ms_p95", percentile(ttft), len(ttft))

    def monotonic_window(row, field):
        stamp = number(row.get(field))
        wall, monotonic = number(anchor.get("wall_ns")), number(anchor.get("monotonic_ns"))
        if None in (stamp, wall, monotonic):
            return False
        return bounded and start <= (wall + stamp - monotonic) / 1e9 <= end

    completed = []
    seen = set()
    for job in transfers:
        if job.get("synthetic") or job.get("status") != "completed" or not monotonic_window(job, "submitted_ns"):
            continue
        key = (job.get("worker_id", "single-worker"), job.get("job_id"))
        if key in seen:
            quality["duplicate_jobs"] += 1
            continue
        if key[1] is None:
            continue
        seen.add(key)
        completed.append(job)
    for prefix, direction in (("reload", "cpu_to_gpu"), ("store", "gpu_to_cpu")):
        jobs = [job for job in completed if job.get("direction") == direction]
        durations = [number(job.get("elapsed_ms")) for job in jobs]
        durations = [duration for duration in durations if duration is not None]
        # An absent event file cannot prove a zero transfer count, but once completed
        # transfers are observed in the window a zero count for one direction is observed.
        put(prefix + "_jobs", len(jobs) if completed else None, len(jobs) if jobs else len(completed))
        put(prefix + "_ms_p95", percentile(durations), len(durations))
    cpu_rows = [row for row in occupancy if not row.get("synthetic") and monotonic_window(row, "monotonic_ns")]
    ratios, evictions = [], []
    for row in cpu_rows:
        occupied, capacity = number(row.get("occupied_blocks")), number(row.get("capacity_blocks"))
        if occupied is not None and capacity and occupied <= capacity:
            ratios.append(occupied / capacity)
        evicted = number(row.get("evicted_blocks"))
        if evicted is not None:
            evictions.append(evicted)
    put("cpu_occupancy_peak", max(ratios) if ratios else None, len(ratios))
    put("cpu_evicted_blocks", sum(evictions) if evictions else None, len(evictions))
    quality["measurement_window_known"] = bounded
    return metrics, quality


def evaluate_condition(condition, metrics):
    evidence = metrics[condition.metric]
    if evidence["value"] is None or evidence["observations"] < condition.min_observations:
        state = "insufficient_data"
    else:
        state = "triggered" if OPS[condition.op](evidence["value"], condition.threshold) else "clear"
    return dict(condition.model_dump(), **evidence, status=state)


def detector_points(rule, manifest, samples, transfers, records):
    start = epoch(manifest.get("measurement_started_at_utc"))
    end = epoch(manifest.get("measurement_finished_at_utc"))
    if start is None or end is None:
        return []
    points = []
    if rule.series == "ttft_ms":
        for row in records:
            stamp = epoch(row.get("finished_at_utc") or row.get("started_at_utc"))
            if stamp is not None and start <= stamp <= end and not row.get("synthetic"):
                points.append({"timestamp": stamp, "value": number(row.get("ttft_ms")) if row.get("success") else None})
    elif rule.series == "reload_ms":
        anchor = manifest.get("clock_anchor") or {}
        if "wall_ns" not in anchor or "monotonic_ns" not in anchor:
            return []
        seen = set()
        for row in transfers:
            observed = number(row.get("observed_ns"))
            key = (row.get("worker_id", "single-worker"), row.get("job_id"))
            if (observed is None or row.get("direction") != "cpu_to_gpu" or key in seen
                    or key[1] is None or row.get("synthetic") or row.get("status") not in ("completed", "failed")):
                continue
            seen.add(key)
            stamp = (anchor["wall_ns"] + observed - anchor["monotonic_ns"]) / 1e9
            if start <= stamp <= end:
                points.append({"timestamp": stamp, "value": number(row.get("elapsed_ms")) if row.get("status") == "completed" else None})
    else:
        fields = {"kv_usage": "usage_ratio", "prefix_hit_ratio": "prefix_hit_ratio",
                  "waiting_requests": "waiting_requests", "host_available_mb": "mem_available_mb"}
        section = "system" if rule.series == "host_available_mb" else "kv"
        for row in samples:
            stamp = epoch(row.get("timestamp"))
            if stamp is None or not start <= stamp <= end or row.get("synthetic"):
                continue
            source = row.get("sources", {}).get(section)
            valid = source in ("proc", "proc+ebpf_sched") if section == "system" else source == "vllm"
            labels = row.get("kv", {}).get("metric_labels", []) if section == "kv" else []
            valid &= all(sum(item["name"] == name for item in labels) <= 1 for name in {item["name"] for item in labels})
            value = number(row.get(section, {}).get(fields[rule.series])) if valid else None
            if rule.series in ("kv_usage", "prefix_hit_ratio") and value is not None and value > 1:
                value = None
            scope = json.dumps(sorted(labels, key=lambda item: (item["name"], json.dumps(item["labels"], sort_keys=True))), sort_keys=True)
            points.append({"timestamp": stamp, "value": value, "scope": scope})
    if rule.series in ("ttft_ms", "reload_ms"):
        points.sort(key=lambda point: point["timestamp"])
    return points


def evaluate(manifest, samples, transfers, occupancy, records, profile=None):
    profile = MonitoringProfile.model_validate(profile or {})
    metrics, quality = collect_metrics(manifest, samples, transfers, occupancy, records, profile)
    t = profile.thresholds
    conditions = {
        "capacity_pressure": [
            Condition(metric="kv_high_usage_streak", op="ge", threshold=float(t.pressure_consecutive_samples),
                      min_observations=t.pressure_consecutive_samples),
        ],
        "prefix_reuse": [
            Condition(metric="prefix_queries", op="ge", threshold=float(t.min_query_tokens)),
            Condition(metric="prefix_hit_ratio", op="le", threshold=t.prefix_hit_ratio_low),
        ],
        "offload_cost": [
            Condition(metric="reload_ms_p95", op="ge", threshold=t.reload_ms_p95_high,
                      min_observations=t.min_transfer_jobs),
        ],
        "cache_churn": [
            Condition(metric="cpu_occupancy_peak", op="ge", threshold=t.cpu_occupancy_high),
            Condition(metric="cpu_evicted_blocks", op="gt", threshold=0.0),
            Condition(metric="prefix_queries", op="ge", threshold=float(t.min_query_tokens)),
            Condition(metric="total_hit_ratio", op="le", threshold=t.prefix_hit_ratio_low),
        ],
        "host_memory": [
            Condition(metric="host_available_mb_min", op="le", threshold=t.host_available_mb_low),
        ],
    }
    findings = []
    cfg_policy = (manifest.get("config") or {}).get("policy")
    cfg_cpu_blocks = (manifest.get("config") or {}).get("cpu_kv_blocks") or 0
    is_gpu_only = (cfg_policy == "gpu_only" and cfg_cpu_blocks == 0)
    for key in profile.enabled:
        name, paper, action, next_check = RULES[key]
        checks = [evaluate_condition(item, metrics) for item in conditions[key]]
        state = combine([c["status"] for c in checks], "all")
        if key in ("prefix_reuse", "cache_churn") and (metrics["prefix_queries"]["value"] or 0) < t.min_query_tokens:
            state = "insufficient_data"
        if key == "cache_churn" and metrics["total_hit_ratio"]["queried_tokens"] < t.min_query_tokens:
            state = "insufficient_data"
        entry = {"id": key, "name": name, "status": state,
                 "conditions": checks, "paper_ids": [paper], "next_action": action, "next_check": next_check}
        if is_gpu_only and key in ("offload_cost", "cache_churn"):
            entry["applicable"] = False
            entry["not_applicable_reason"] = "当前为 GPU-only 模式且未启用 CPU KV 卸载，该规则不适用。"
        findings.append(entry)
    for rule in profile.custom_rules:
        checks = [evaluate_condition(item, metrics) for item in rule.conditions]
        findings.append({"id": rule.id, "name": rule.name, "status": combine([c["status"] for c in checks], rule.mode),
                         "conditions": checks, "paper_ids": [], "next_action": rule.next_action,
                         "next_check": "按自定义阈值重复检测，并与相同输入的基线比较。"})
    from policy.detectors import evaluate_series
    for rule in profile.detectors:
        points = detector_points(rule, manifest, samples, transfers, records)
        max_gap = rule.max_gap_ms / 1000 if rule.max_gap_ms is not None else None
        if max_gap is None and rule.series not in ("ttft_ms", "reload_ms"):
            max_gap = max(.25, manifest["config"].get("sample_interval_ms", 1000) / 1000) * 3
        findings.append(evaluate_series(rule, points, max_gap))
    by_id = {finding["id"]: finding for finding in findings}
    for combo in profile.combinations:
        members = [by_id[key] for key in combo.rules]
        findings.append({
            "id": combo.id, "name": combo.name, "mode": combo.mode, "rules": combo.rules,
            "status": combine([item["status"] for item in members], combo.mode),
            "paper_ids": sorted({paper for item in members for paper in item["paper_ids"]}),
            "next_action": combo.next_action, "next_check": "联合触发条件需在同一轮独立对照中复核。",
        })

    config = dict(manifest["config"])
    config["monitoring_profile"] = profile.model_dump()
    if config.get("trace_profile") == "off":
        config["trace_profile"] = "sampling"
    active = [item for item in findings if item["status"] == "triggered"]
    actions = {item["next_action"] for item in active}
    memory = metrics["host_available_mb_min"]["value"]
    patch = {}
    if "compare_gpu_only" in actions and config.get("policy") in CPU_POLICIES:
        patch = {"policy": "gpu_only", "cpu_kv_blocks": 0}
    elif ("compare_cpu_lru" in actions and config.get("policy") == "gpu_only"
          and memory is not None and memory >= t.host_available_mb_for_offload):
        patch = {"policy": "cpu_lru", "cpu_kv_blocks": profile.candidate_cpu_kv_blocks}
    config.update(patch)
    return {
        "version": "1.0", "run_id": manifest["run_id"], "profile": profile.model_dump(),
        "scope": {"kv": "single_label_set", "system": "whole_host",
                  "transfers": "single-worker native offload events"},
        "causality_established": False,
        "profile_sha256": hashlib.sha256(json.dumps(profile.model_dump(), sort_keys=True).encode()).hexdigest(),
        "metrics": metrics, "data_quality": quality, "findings": findings, "papers": PAPERS,
        "input_files": ["manifest.json", "snapshots.jsonl", "kv_transfers.jsonl",
                        "kv_cpu_occupancy.jsonl", "requests.jsonl"],
        "next_detection": {
            "apply_mode": "next_run", "config": config, "cache_config_patch": patch,
            "triggered_rules": [item["id"] for item in active],
            "checks": [item["next_check"] for item in active],
            "comparison": {"repetitions": 3, "successful_requests_per_run": 100,
                           "preserve": ["model", "workload", "seed", "GPU KV block budget"]},
        },
        "limitations": [
            "阈值由工程经验设定，可自定义；论文提供观察维度和实验方向。",
            "规则为调查线索，性能收益和因果关系需要相同输入与资源预算下的重复对照。",
            "命中率由有效区间的 token 增量加权计算；重置、缺失和多标签歧义区间被排除。",
            "迁移耗时含提交、等待和完成轮询；CPU 块位占用含写入预留；GPU 指标表示在用块。",
            "正式测量窗口以外的预热与初始化记录被排除；样本不足时返回 insufficient_data。",
            "组合表达同一次测量窗口内的联合线索，同时性需要进一步对齐事件确认。",
        ],
    }


def report_lines(result):
    lines = ["", "## KV Cache 监测策略", ""]
    states = {"triggered": "触发", "clear": "未触发", "insufficient_data": "证据不足", "not_applicable": "不适用"}
    for item in result["findings"]:
        evidence = "，".join(
            f"{condition['metric']}={condition['value']}（有效观测 {condition['observations']}，"
            f"{condition['op']} {condition['threshold']}）"
            for condition in item.get("conditions", [])
        )
        if "rules" in item:
            evidence = item["mode"] + " " + ", ".join(item["rules"])
        if "algorithm" in item:
            evidence = f"{item['algorithm']} / {item['series']}。有效检测 {item['evaluated_points']}，触发 {item['alarm_count']}。"
            evidence += " ".join(f"[方法依据]({url})" for url in item["source_urls"])
        state_label = "不适用" if item.get("applicable") is False and item["status"] == "insufficient_data" else states[item["status"]]
        lines.append(f"- {item['name']} — {state_label}。{evidence}")
    lines += ["", "### 下一轮检测", ""]
    lines += ["- " + check for check in result["next_detection"]["checks"]]
    lines += ["- 可加载配置见 next_detection.json。", "- 对照建议为每组 3 轮、每轮至少 100 次成功请求。", ""]
    lines += ["- " + limit for limit in result["limitations"]]
    lines += ["", "### 论文依据", ""]
    for paper in result["papers"].values():
        lines.append(f"- {paper['adopted']} [{paper['title']}]({paper['url']})")
    return lines
