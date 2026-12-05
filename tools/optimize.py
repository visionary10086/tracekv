"""Run a bounded, evidence-driven KV configuration search on managed Linux experiments."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from uuid import uuid4

from app.jobs import Jobs
from app.provenance import read_json, snapshot_run
from app.timeline import records
from contracts.schema import utc_now
from tools.run_experiment import ROOT, create_run, validate_config, write_json
from tools.report import optimization_report


def propose(config, analysis, budgets):
    monitoring = analysis["kv_monitoring"]
    patch = monitoring["next_detection"]["cache_config_patch"]
    if patch.get("policy") == "gpu_only":
        return dict(config, **patch), "monitoring_recommends_disabling_offload"
    if analysis["diagnosis"].get("cross_layer", {}).get("findings"):
        return None, "repeat_with_host_contention_controlled"
    free = monitoring["metrics"]["host_available_mb_min"]["value"]
    if free is None or free < monitoring["profile"]["thresholds"]["host_available_mb_for_offload"]:
        return None, "insufficient_host_memory_evidence_or_headroom"
    if patch.get("policy") == "cpu_lru":
        desired = patch["cpu_kv_blocks"]
        blocks = min(budgets, key=lambda b: (abs(b - desired), b))
        return dict(config, policy="cpu_lru", cpu_kv_blocks=blocks), "monitoring_recommends_offload"
    triggered = monitoring["next_detection"]["triggered_rules"]
    if config["policy"] == "cpu_lru" and "cache_churn" in triggered:
        for blocks in sorted(budgets):
            if blocks > config["cpu_kv_blocks"]:
                return dict(config, cpu_kv_blocks=blocks), "test_larger_budget_after_cache_churn"
    return None, "no_supported_candidate"


def output_digest(path):
    outputs = {}
    for row in records(path):
        if not row.get("success") or not isinstance(row.get("output_text"), str):
            return None
        key = (row.get("request_id"), row.get("case_id"))
        if None in key or key in outputs:
            return None
        outputs[key] = row["output_text"]
    if not outputs:
        return None
    return hashlib.sha256(json.dumps(sorted(outputs.items()), ensure_ascii=False).encode()).hexdigest(), len(outputs)


def evaluate_pairs(pairs, threshold):
    gains = []
    identity = pairs[0]["baseline"]["identities"]
    for pair in pairs:
        base, candidate = pair["baseline"], pair["candidate"]
        for run in (base, candidate):
            ids = run["identities"]
            if ids != identity or ids["git_worktree_dirty"] is not False or any(v is None for v in ids.values()):
                return "inconclusive", "unverified_or_changed_experiment_identity", gains
            metrics = run["request_summary"]
            if (metrics["successful_requests"] < 100 or metrics["successful_requests"] != run["config"]["requests"]
                    or run["output_count"] != metrics["successful_requests"] or metrics.get("failed_requests") != 0):
                return "inconclusive", "insufficient_successful_requests", gains
        if not base["output_digest"] or base["output_digest"] != candidate["output_digest"]:
            return "inconclusive", "output_mismatch", gains
        before, after = base["request_summary"], candidate["request_summary"]
        if candidate["config"]["policy"] == "cpu_lru":
            available = candidate["host_available_mb_min"]
            if available is None:
                return "inconclusive", "candidate_host_memory_unobserved", gains
            if available <= candidate["host_memory_floor_mb"]:
                return "rollback", "candidate_host_memory_below_floor", gains
        a, b = before.get("client_ttft_ms_p95"), after.get("client_ttft_ms_p95")
        if a is None or b is None or a <= 0:
            return "inconclusive", "ttft_unavailable", gains
        gains.append((a - b) / a * 100)
        if before["slo"]["configured"]:
            if (after["slo"]["unknown"] or after["slo"]["violation"] or not after["slo"]["configured"]):
                return "rollback", "candidate_failed_slo", gains
    if len(gains) < 3:
        return "inconclusive", "insufficient_paired_repeats", gains
    if min(gains) <= threshold:
        return "rollback", "paired_ttft_gain_below_threshold", gains
    return "accept", "paired_ttft_gain_above_threshold", gains


def launch(out):
    subprocess.run([sys.executable, "-m", "tools.run_experiment", "--run-dir", str(out)], cwd=ROOT, check=True)


def optimize(config, root, *, max_rounds=3, repetitions=3, budgets=(72, 96), threshold=5.0, runner=launch):
    best = validate_config(config)
    if not 1 <= max_rounds <= 10 or not 3 <= repetitions <= 10:
        raise ValueError("max_rounds must be 1..10 and repetitions 3..10")
    if not budgets or any(type(b) is not int or not 1 <= b <= 100000 for b in budgets):
        raise ValueError("CPU block budgets must be integers in 1..100000")
    if not math.isfinite(threshold) or not 0 <= threshold <= 100:
        raise ValueError("Minimum gain must be in [0,100]")
    jobs = Jobs(root)
    task = "opt-" + uuid4().hex
    folder = jobs.root / ".optimizations" / task
    folder.mkdir(parents=True)
    path = folder / "history.json"
    state = {"schema_version": 1, "optimization_id": task, "status": "running", "created_at_utc": utc_now(),
             "best_config": best, "rounds": [], "runs": [], "max_rounds": max_rounds,
             "repetitions": repetitions, "cpu_budgets": sorted(set(budgets)), "minimum_ttft_gain_pct": threshold}

    def measure(cfg, role, round_no, repeat):
        out, _ = create_run(cfg, jobs.root, origin="optimizer", optimization_id=task)
        member = {"run_id": out.name, "policy": cfg["policy"], "trace_profile": cfg["trace_profile"]}
        state["runs"].append(dict(member, role=role, round=round_no, repeat=repeat))
        write_json(path, state)
        runner(out)
        snapshot = snapshot_run(jobs, None, member, optimization_id=task)
        digest = output_digest(out / "requests.jsonl")
        snapshot["output_digest"], snapshot["output_count"] = digest or (None, 0)
        analysis = read_json(out / "analysis.json")
        monitoring = analysis["kv_monitoring"]
        snapshot["host_available_mb_min"] = monitoring["metrics"]["host_available_mb_min"]["value"]
        snapshot["host_memory_floor_mb"] = monitoring["profile"]["thresholds"]["host_available_mb_low"]
        return snapshot, analysis

    tried = {(best["policy"], best["cpu_kv_blocks"])}
    rng = random.Random(best["seed"])
    try:
        probe, analysis = measure(best, "initial", 0, 0)
        if not probe["request_summary"].get("successful_requests"):
            raise ValueError("Baseline has no successful requests")
        origin = probe["run_id"]
        for index in range(1, max_rounds + 1):
            candidate, reason = propose(best, analysis, budgets)
            if candidate is None or (candidate["policy"], candidate["cpu_kv_blocks"]) in tried:
                state["stop_reason"] = reason if candidate is None else "candidate_already_tested"
                break
            tried.add((candidate["policy"], candidate["cpu_kv_blocks"]))
            step = {"round": index, "source_run_id": origin, "candidate_reason": reason,
                    "baseline_config": best, "candidate_config": candidate, "pairs": [], "outcome": "running",
                    "config_diff": {k: {"baseline": best[k], "candidate": v} for k, v in candidate.items() if best[k] != v}}
            state["rounds"].append(step)
            for repeat in range(1, repetitions + 1):
                pair = {"repeat": repeat}
                step["pairs"].append(pair)
                order = [("baseline", best), ("candidate", candidate)]
                rng.shuffle(order)
                for role, cfg in order:
                    snapshot, result = measure(cfg, role, index, repeat)
                    pair[role] = snapshot
                    if role == "candidate":
                        feedback, candidate_run_id = result, snapshot["run_id"]
                    write_json(path, state)
            outcome, reason, gains = evaluate_pairs(step["pairs"], threshold)
            step.update(outcome=outcome, reason=reason, paired_ttft_p95_gain_pct=gains)
            if outcome != "accept":
                state["stop_reason"] = reason
                break
            best = state["best_config"] = candidate
            analysis, origin = feedback, candidate_run_id
            write_json(path, state)
        else:
            state["stop_reason"] = "round_budget_reached"
        state["status"] = "completed"
    except (Exception, KeyboardInterrupt) as exc:
        state.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                     stop_reason=type(exc).__name__, error=str(exc))
        if state["rounds"] and state["rounds"][-1]["outcome"] == "running":
            state["rounds"][-1].update(outcome="rollback", reason="experiment_interrupted_or_failed")
        raise
    finally:
        state["finished_at_utc"] = utc_now()
        write_json(path, state)
        optimization_report(folder, state)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--cpu-budgets", type=int, nargs="+", default=[72, 96])
    parser.add_argument("--min-gain-pct", type=float, default=5)
    args = parser.parse_args()
    print(optimize(read_json(args.config), args.results_dir, max_rounds=args.max_rounds,
                   repetitions=args.repetitions, budgets=args.cpu_budgets, threshold=args.min_gain_pct))


if __name__ == "__main__":
    main()
