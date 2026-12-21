"""Evidence records for run analysis and explicit decisions on paired comparisons."""
import difflib
import hashlib
import json
from typing import Literal

from pydantic import Field, field_validator

from contracts.cache import CPU_POLICIES, CachePolicy
from app.timeline import records
from collector.quality import comparable
from contracts.platform import Contract
from contracts.schema import utc_now
from policy.monitoring import epoch
from policy.acceptance import output_problem, performance_problem


def output_completeness(path):
    return output_stats(records(path))


def output_stats(rows):
    total = 0
    successful = 0
    truncated = 0
    unclosed_think = 0
    incomplete = 0
    checked = incorrect = unknown = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        total += 1
        if row.get("success") is True:
            successful += 1
        finish = row.get("finish_reason")
        text = row.get("output_text") or ""
        is_trunc = finish == "length"
        is_unclosed = isinstance(text, str) and "<think>" in text and "</think>" not in text
        if is_trunc:
            truncated += 1
        if is_unclosed:
            unclosed_think += 1
        if finish not in ("stop", "length"):
            unknown += 1
        if "expected_match" in row:
            checked += 1
            incorrect += row["expected_match"] is not True
        if finish != "stop" or is_unclosed or not isinstance(text, str) or not text.strip():
            incomplete += 1
    return {
        "total": total,
        "successful": successful,
        "truncated": truncated,
        "unclosed_think": unclosed_think,
        "incomplete": incomplete,
        "unknown_finish": unknown,
        "checked": checked,
        "incorrect": incorrect,
        "all_complete": total > 0 and successful == total and incomplete == 0,
        "all_truncated": total > 0 and truncated == total,
    }


def output_texts(path):
    outputs = {}
    for row in records(path):
        if not isinstance(row, dict) or row.get("success") is not True or not isinstance(row.get("output_text"), str) or not row["output_text"]:
            return None
        key = (row.get("request_id"), row.get("case_id"))
        if type(key[0]) is not int or not isinstance(key[1], str) or key in outputs:
            return None
        outputs[key] = row["output_text"]
    if not outputs or {key[0] for key in outputs} != set(range(len(outputs))):
        return None
    return outputs


def output_digest(path):
    outputs = output_texts(path)
    if not outputs:
        return None
    return hashlib.sha256(json.dumps(sorted(outputs.items()), ensure_ascii=False).encode()).hexdigest(), len(outputs)


def pair_output_consistency_rate(base_path, cand_path):
    base = output_texts(base_path)
    cand = output_texts(cand_path)
    if not base or not cand or base.keys() != cand.keys():
        return None
    matched = sum(1 for key, text in base.items() if cand.get(key) == text)
    return round(matched / len(base), 6)


def pair_output_similarity(base_path, cand_path):
    """Per-request verbatim rate plus SequenceMatcher similarity for paired runs."""
    base = output_texts(base_path)
    cand = output_texts(cand_path)
    if not base or not cand or base.keys() != cand.keys():
        return None
    matched = 0
    ratios = []
    for key, text in base.items():
        other = cand[key]
        if other == text:
            matched += 1
            ratios.append(1.0)
        else:
            ratios.append(difflib.SequenceMatcher(None, text, other, autojunk=False).ratio())
    return {
        "verbatim_rate": round(matched / len(base), 6),
        "mean_similarity": round(sum(ratios) / len(ratios), 6),
        "min_similarity": round(min(ratios), 6),
        "compared": len(base),
    }


class DecisionInput(Contract):
    candidate_policy: CachePolicy | None = None
    outcome: Literal["accept", "rollback"]
    reason: str = Field(min_length=1, max_length=2000)

    @field_validator("reason")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Decision reason is required")
        return value.strip()


TraceProfile = Literal["off", "sampling", "ebpf"]


def metric_source(metric):
    if metric.startswith(("reload_", "store_")):
        return "kv_transfers.jsonl"
    if metric.startswith("cpu_"):
        return "kv_cpu_occupancy.jsonl"
    if metric == "ttft_ms_p95":
        return "requests.jsonl"
    return "snapshots.jsonl"


def diagnosis_record(manifest, monitoring, system, samples):
    timestamps = [row["timestamp"] for row in samples if epoch(row.get("timestamp")) is not None]
    system_window = {"scope": "all_snapshots", "start_utc": min(timestamps, key=epoch, default=None),
                     "end_utc": max(timestamps, key=epoch, default=None)}
    measurement = {"scope": "measurement", "start_utc": manifest.get("measurement_started_at_utc"),
                   "end_utc": manifest.get("measurement_finished_at_utc")}
    coverage = system["source_coverage"]
    findings = [{
        "id": "system/" + system["primary_bottleneck"], "window": system_window,
        "assessment_kind": system["assessment_kind"], "summary": system["summary"],
        "evidence_files": ["snapshots.jsonl"], "observations": system["metrics_summary"],
        "coverage": coverage, "missing": [name for name, count in coverage.items() if not count],
        "suggested_actions": system["recommendations"],
    }]
    rules = {item["id"]: item for item in monitoring["findings"]}
    for item in rules.values():
        members = item.get("rules", [item["id"]])
        checks = []
        for member in members:
            rule = rules[member]
            if "series" in rule:
                series = rule["series"]
                source = {"ttft_ms": "requests.jsonl", "reload_ms": "kv_transfers.jsonl"}.get(series, "snapshots.jsonl")
                checks.append({"rule_id": member, "metric": series, "source": source,
                               "status": rule["status"], "observations": rule})
            else:
                checks.extend(dict(check, rule_id=member, source=metric_source(check["metric"]))
                              for check in rule.get("conditions", []))
        missing = {c["metric"] for c in checks if c["status"] == "insufficient_data"}
        for member in members:
            if member in ("prefix_reuse", "cache_churn") and rules[member]["status"] == "insufficient_data":
                minimum = monitoring["profile"]["thresholds"]["min_query_tokens"]
                if (monitoring["metrics"]["prefix_queries"]["value"] or 0) < minimum:
                    missing.add("minimum_query_tokens")
                if member == "cache_churn" and monitoring["metrics"]["total_hit_ratio"]["queried_tokens"] < minimum:
                    missing.add("minimum_total_hit_ratio_query_tokens")
        findings.append({
            "id": "kv/" + item["id"], "status": item["status"], "window": measurement,
            "evidence_files": sorted({c["source"] for c in checks}), "observations": checks,
            "missing": sorted(missing), "suggested_actions": [item["next_action"], item["next_check"]],
        })
    return {"schema_version": 1, "run_id": manifest["run_id"], "comparison_id": manifest.get("comparison_id"),
            "optimization_id": manifest.get("optimization_id", manifest.get("comparison_id")),
            "cross_layer": system.get("cross_layer"),
            "profile_sha256": monitoring["profile_sha256"], "findings": findings}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot_run(jobs, comparison_id, member, optimization_id=None):
    folder = jobs.resolve(member["run_id"])
    if (folder / "manifest.json").is_symlink():
        raise ValueError("Invalid run manifest")
    manifest = read_json(folder / "manifest.json")
    config = manifest["config"]
    if (manifest.get("run_id") != folder.name or manifest.get("comparison_id") != comparison_id
            or (optimization_id is not None and manifest.get("optimization_id") != optimization_id)
            or config.get("policy") != member["policy"] or config.get("trace_profile") != member["trace_profile"]
            or ("gpu_policy" in member and config.get("gpu_policy", "gpu_lru") != member["gpu_policy"])
            or manifest.get("status") != "completed"):
        raise ValueError("Run identity, configuration or status does not match the comparison")
    diagnosis_path = folder / "diagnosis_record.json"
    if diagnosis_path.is_symlink():
        raise ValueError("Invalid diagnosis artifact")
    diagnosis = read_json(diagnosis_path) if diagnosis_path.exists() else None
    if diagnosis and (diagnosis["run_id"] != folder.name or diagnosis["comparison_id"] != comparison_id):
        raise ValueError("Diagnosis does not belong to the selected run")
    sources = {"manifest.json", "requests.jsonl", "request_summary.json", "snapshots.jsonl", "kv_monitoring.json",
               "kv_transfers.jsonl", "kv_cpu_occupancy.jsonl", "kv_block_events.jsonl", "diagnosis_record.json"}
    if config.get("trace_profile") == "ebpf":
        sources.update(("sched_summary.json", "sched_events.jsonl"))
    artifacts = {}
    for name in sorted(sources):
        path = folder / name
        if path.is_symlink():
            raise ValueError("Invalid run artifact")
        if path.is_file():
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            artifacts[name] = {"url": f"/api/v1/runs/{folder.name}/files/{name}", "sha256": digest}
    if "requests.jsonl" not in artifacts or "request_summary.json" not in artifacts:
        raise ValueError("Raw requests and request summary are required for a decision")
    return {"run_id": folder.name, "config": config, "artifacts": artifacts,
            "collector": manifest.get("sources", {}).get("sched") or {},
            "identities": {key: manifest.get(key) for key in ("git_commit", "git_worktree_dirty",
                           "model_weights_digest", "config.json_sha256", "tokenizer_config.json_sha256", "workload_sha256")},
            "request_summary": read_json(folder / "request_summary.json"),
            "output_completeness": output_completeness(folder / "requests.jsonl"),
            "missing_files": sorted(sources - artifacts.keys()), "diagnosis": diagnosis}


def build_decision(jobs, folder, profile, decision):
    manifest = read_json(folder / "manifest.json")
    if manifest["status"] != "completed":
        raise ValueError("Finish the comparison before recording a decision")
    summary_path = folder / "summary.json"
    summary = read_json(summary_path) if summary_path.exists() else {}
    if summary.get("status") != "completed" or summary.get("comparison_id") != folder.name:
        raise ValueError("Final comparison summary is required")
    pairs = {}
    available = {m["policy"] for m in manifest["members"]
                 if m["trace_profile"] == profile and m["policy"] in CPU_POLICIES}
    candidate = decision.candidate_policy
    if candidate is None and len(available) == 1:
        candidate = next(iter(available))
    if candidate not in available:
        raise ValueError("Specify candidate_policy from the CPU policies in this profile")
    cell = summary.get("cells", {}).get(f"{candidate}/{profile}")
    if not cell:
        raise ValueError("Missing candidate evidence")
    if decision.outcome == "accept" and (cell.get("comparison_result") != "observed_improvement"
                                         or cell.get("output_consistency") is not True):
        raise ValueError("Acceptance requires verified improvement and identical outputs")
    roles = {"gpu_only": "baseline", candidate: "candidate"}
    for member in manifest["members"]:
        if member["trace_profile"] != profile or member["policy"] not in roles:
            continue
        pair = pairs.setdefault(member["repeat"], {})
        role = roles[member["policy"]]
        if role in pair or not member["run_id"]:
            raise ValueError("Invalid comparison membership")
        pair[role] = snapshot_run(jobs, folder.name, member)
    if not pairs or any(set(pair) != {"baseline", "candidate"} for pair in pairs.values()):
        raise ValueError("Both policies are required in every repeat of the selected profile")
    if profile == "ebpf" and decision.outcome == "accept" and not comparable(
            run["collector"] for pair in pairs.values() for run in pair.values()):
        raise ValueError("Incomplete or inconsistent eBPF evidence")
    rounds = []
    for repeat, pair in sorted(pairs.items()):
        before, after = pair["baseline"]["config"], pair["candidate"]["config"]
        changes = {key: {"baseline": before.get(key), "candidate": after.get(key)}
                   for key in sorted(before.keys() | after.keys())
                   if key not in before or key not in after or before[key] != after[key]}
        if decision.outcome == "accept":
            if before.get("concurrency", 1) != after.get("concurrency", 1):
                raise ValueError("load_change_diagnostic_only")
            for run in pair.values():
                problem = output_problem(run["output_completeness"], run["config"]["requests"])
                if problem:
                    raise ValueError(problem)
            problem = performance_problem(pair["baseline"]["request_summary"],
                                          pair["candidate"]["request_summary"], fixed=True)
            if problem:
                raise ValueError(problem)
            digests = [output_digest(jobs.resolve(run["run_id"]) / "requests.jsonl") for run in pair.values()]
            if not digests[0] or digests[0] != digests[1] or digests[0][1] != before["requests"]:
                raise ValueError("Missing or changed paired outputs")
        rounds.append(dict(pair, repeat=repeat, config_diff=changes))
    return {"schema_version": 1, "decision_id": f"{folder.name}/{profile}",
            "optimization_id": manifest.get("optimization_id", folder.name),
            "comparison_id": folder.name, "trace_profile": profile, "recorded_at_utc": utc_now(),
            "origin": "manual", **decision.model_dump(),
            "selected_role": "candidate" if decision.outcome == "accept" else "baseline",
            "candidate_policy": candidate, "comparison_result": cell["comparison_result"],
            "evaluation_rule": summary["evaluation_rule"], "rounds": rounds}
