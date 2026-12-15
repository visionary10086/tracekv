"""Persist advice provenance and assess follow-up runs without claiming causal gains."""
import hashlib
import json
from pathlib import Path
import re
from uuid import uuid4
from tools.run_experiment import write_json, load_jsonl
from app.decisions import build_advice_decision_record, relative_change_pct


def register(jobs, advice, snapshot, current_config=None, diagnosis=None):
    key = "advice-"+uuid4().hex
    source = None
    try:
        out = jobs.resolve(snapshot["run_id"])
        manifest = json.loads((out/"manifest.json").read_text())
        effective = {"gpu_policy": "gpu_lru", **manifest["config"]}
        matches_config=current_config is None or all(effective.get(k)==v for k,v in current_config.items())
        if matches_config and any(row==snapshot for row in load_jsonl(out/"snapshots.jsonl")):
            source={"run_id":out.name,"config":manifest["config"],
                    "snapshot_sha256":hashlib.sha256(json.dumps(snapshot,sort_keys=True).encode()).hexdigest()}
    except (OSError,ValueError,KeyError):
        pass
    enriched = dict(advice, recommendation_id=key, source_run_verified=source is not None)
    effective_base = (source or {}).get("config") or current_config or {}
    decision_record = build_advice_decision_record(enriched, effective_base, snapshot=snapshot, diagnosis=diagnosis)
    record={"recommendation_id":key,"advice":advice,"source":source,"snapshot":snapshot,"decision_record":decision_record}
    folder=jobs.root/".recommendations"
    folder.mkdir(parents=True,exist_ok=True)
    write_json(folder/(key+".json"),record)
    return enriched


def get(jobs, key):
    if not isinstance(key, str) or not re.fullmatch(r"advice-[a-f0-9]{32}", key):
        raise ValueError("Invalid recommendation_id")
    path = jobs.root / ".recommendations" / (key + ".json")
    if not path.is_file():
        raise FileNotFoundError(key)
    record = json.loads(path.read_text(encoding="utf-8"))
    if "decision_record" not in record:
        advice = dict(record["advice"], recommendation_id=key, source_run_verified=record.get("source") is not None)
        base_cfg = (record.get("source") or {}).get("config") or {}
        record["decision_record"] = build_advice_decision_record(advice, base_cfg, snapshot=record.get("snapshot"))
    return record


def resolve(jobs,key,config):
    if not isinstance(key,str) or not re.fullmatch(r"advice-[a-f0-9]{32}",key):
        raise ValueError("Invalid recommendation_id")
    record=json.loads((jobs.root/".recommendations"/(key+".json")).read_text())
    effective = {"gpu_policy": "gpu_lru", **config}
    expected = {"gpu_policy": "gpu_lru", **record["advice"]["config_patch"]}
    if any(effective.get(name)!=value for name,value in expected.items()):
        raise ValueError("Run configuration does not match the selected recommendation")
    return record


def assess(out,manifest,summary):
    record=manifest.get("recommendation")
    if not record:
        return None
    result={"recommendation_id":record["recommendation_id"],"source_run_id":(record.get("source") or {}).get("run_id"),
            "status":"insufficient_data","causality_established":False}
    if not record.get("source"):
        result["reason"]="Source snapshot was not verified against saved run records."
        return result
    try:
        source=Path(out).parent/record["source"]["run_id"]
        old_manifest=json.loads((source/"manifest.json").read_text())
        baseline=json.loads((source/"request_summary.json").read_text())
        keys=("model_path","workload_path","requests","warmup","concurrency","max_tokens","seed","gpu_kv_blocks","trace_profile","slo_ttft_ms","slo_e2e_ms","slo_tpot_ms")
        same=all(manifest["config"].get(k)==old_manifest["config"].get(k) for k in keys)
        patch = (record.get("advice") or {}).get("config_patch") or {}
        expected_gpu_policy = patch.get("gpu_policy", old_manifest["config"].get("gpu_policy", "gpu_lru"))
        same &= manifest["config"].get("gpu_policy", "gpu_lru") == expected_gpu_policy
        if "gpu_policy" in patch and "policy" not in patch:
            same &= manifest["config"].get("policy") == old_manifest["config"].get("policy")
            same &= manifest["config"].get("cpu_kv_blocks") == old_manifest["config"].get("cpu_kv_blocks")
        identity_keys=("model_weights_digest","workload_sha256","config.json_sha256","tokenizer_config.json_sha256","git_commit")
        result["identity_checks"]={k:bool(manifest.get(k)) and manifest.get(k)==old_manifest.get(k) for k in identity_keys}
        if manifest["config"].get("trace_profile") == "ebpf":
            from collector.quality import comparable
            result["identity_checks"]["ebpf"] = comparable(
                run.get("sources", {}).get("sched") or {} for run in (manifest, old_manifest))
        result["identity_checks"]["clean_worktree"]=manifest.get("git_worktree_dirty") is False and old_manifest.get("git_worktree_dirty") is False
        same &= all(result["identity_checks"].values())
        result["comparable_configuration"]=bool(same)
        for metric in ("client_ttft_ms_p95","client_e2e_ms_p95","successful_output_tokens_per_second"):
            a,b=baseline.get(metric),summary.get(metric)
            result[metric]={"baseline":a,"candidate":b,"relative_change_pct":relative_change_pct(a,b)}
        if manifest.get("status")!="completed" or old_manifest.get("status")!="completed":
            result["reason"]="Both source and follow-up experiments must complete before assessing benefit."
        elif not same:
            result["status"]="incomparable_configuration"
        elif min(baseline.get("successful_requests",0),summary.get("successful_requests",0))<100:
            result["reason"]="Short functional runs cannot establish a performance benefit; use repeated comparisons."
        else:
            result["status"]="paired_observation_requires_repeats"
            result["reason"]="Paired observations saved; repeated randomized comparisons are required for a decision."
    except (OSError,ValueError,KeyError) as exc:
        result["reason"]="Baseline evidence unavailable: "+str(exc)
    return result
