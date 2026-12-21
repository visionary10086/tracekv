"""Serial, randomized repeated comparisons with explicit instrumentation scope."""
import itertools
import json
import math
from pathlib import Path
import random
import re
import statistics
import threading
from uuid import uuid4
from contracts.schema import utc_now
from contracts.cache import CPU_POLICIES
from app.runtime import identity, alive
from app.collectors import capability, require_profile
from collector.quality import comparable
from app.provenance import build_decision, read_json, output_digest, output_completeness, pair_output_similarity
from policy.acceptance import output_problem, performance_problem
from policy.optimization import nondeterministic_drift_acceptable, strict_output_required
from tools.run_experiment import validate_config, write_json, analyze


def load_manual_decisions(folder) -> dict[str, dict]:
    """Load all persisted decision-{profile}.json records inside a comparison directory."""
    comp_dir = Path(folder)
    decisions: dict[str, dict] = {}
    if not comp_dir.is_dir():
        return decisions
    for path in sorted(comp_dir.glob("decision-*.json")):
        if path.is_symlink() or not path.is_file():
            continue
        profile = path.stem.removeprefix("decision-")
        if not profile:
            continue
        try:
            data = read_json(path)
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            decisions[profile] = data
    return decisions


def validate_request(data, *, preset=False):
    allowed = {"base_config","policies","trace_profiles","repetitions","cpu_kv_blocks","order_seed","effect_threshold_pct","optimization_id"}
    if not isinstance(data,dict) or set(data)-allowed:
        raise ValueError("Unknown comparison fields")
    task = data.get("optimization_id")
    if task is not None and (not isinstance(task, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", task)):
        raise ValueError("Invalid optimization_id")
    base = validate_config(data.get("base_config",{}), check_paths=not preset)
    if base["backend"] == "llama_cpp":
        raise ValueError("GGUF supports single experiments only")
    policies = data.get("policies",["gpu_only","cpu_lru"])
    traces = data.get("trace_profiles",["off","sampling"])
    for values, valid, name in ((policies,{"gpu_only", *CPU_POLICIES},"policies"),(traces,{"off","sampling","ebpf"},"trace_profiles")):
        if not isinstance(values,list) or not values or any(not isinstance(v, str) or v not in valid for v in values) or len(set(values))!=len(values):
            raise ValueError("Invalid unique "+name)
    repetitions = data.get("repetitions",3)
    cpu = data.get("cpu_kv_blocks",72)
    seed = data.get("order_seed",42)
    threshold = data.get("effect_threshold_pct",5)
    if type(repetitions) is not int or not 1<=repetitions<=10:
        raise ValueError("repetitions must be 1..10")
    if type(cpu) is not int or not 1<=cpu<=100000:
        raise ValueError("cpu_kv_blocks must be positive")
    if type(seed) is not int or not 0<=seed<=2147483647:
        raise ValueError("order_seed must be a nonnegative 32-bit integer")
    if isinstance(threshold,bool) or not isinstance(threshold,(int,float)) or not math.isfinite(threshold) or not 0<=threshold<=100:
        raise ValueError("effect_threshold_pct must be finite in [0,100]")
    if not preset and "ebpf" in traces:
        try:
            require_profile(capability(), base["ebpf"]["probe_set"])
        except RuntimeError as exc:
            raise ValueError("Requested eBPF profile unavailable: " + str(exc)) from exc
    return dict(optimization_id=task,base_config=base,policies=policies,trace_profiles=traces,repetitions=repetitions,
                cpu_kv_blocks=cpu,order_seed=seed,effect_threshold_pct=threshold)


def schedule(config):
    rng = random.Random(config["order_seed"])
    result = []
    for repeat in range(config["repetitions"]):
        cells = list(itertools.product(config["policies"],config["trace_profiles"]))
        rng.shuffle(cells)
        for policy,trace in cells:
            result.append({"repeat":repeat+1,"policy":policy,"trace_profile":trace,"status":"pending","run_id":None,
                           "gpu_policy":config.get("base_config", {}).get("gpu_policy", "gpu_lru")})
    return result


def summarize_comparison(folder, result_root):
    manifest = json.loads((folder/"manifest.json").read_text())
    cells, outputs, run_meta, run_info = {}, {}, {}, []
    for member in manifest["members"]:
        key = member["policy"]+"/"+member["trace_profile"]
        cell = cells.setdefault(key,{"policy":member["policy"],"trace_profile":member["trace_profile"],"members":[],"completed":0,"failed_or_interrupted":0,"pending":0})
        item = dict(member)
        if member["run_id"]:
            out = Path(result_root)/member["run_id"]
            try:
                run_manifest = json.loads((out/"manifest.json").read_text())
                if run_manifest["config"].get("gpu_policy", "gpu_lru") != member.get("gpu_policy", "gpu_lru"):
                    raise ValueError("Comparison GPU policy mismatch")
                item["status"] = run_manifest["status"]
                item["concurrency"] = run_manifest["config"].get("concurrency", 1)
                item["summary"] = json.loads((out/"request_summary.json").read_text()) if (out/"request_summary.json").exists() else None
                item["source_status"] = run_manifest.get("sources",{})
                item["identities"] = {k:run_manifest.get(k) for k in ("workload_sha256","config.json_sha256","tokenizer_config.json_sha256","model_weights_digest","model_revision","git_commit","git_worktree_dirty")}
                if item["status"] == "completed" and item["summary"]:
                    digest = output_digest(out / "requests.jsonl")
                    item["output_completeness"] = output_completeness(out / "requests.jsonl")
                    item["output_problem"] = output_problem(item["output_completeness"], run_manifest["config"]["requests"])
                    if digest and digest[1] == run_manifest["config"]["requests"] == item["summary"]["successful_requests"]:
                        outputs[(member["repeat"], key)] = digest
                        run_meta[(member["repeat"], key)] = {
                            "config": run_manifest["config"],
                            "output_completeness": item["output_completeness"],
                            "requests_path": out / "requests.jsonl",
                        }
                run_info.append(item)
            except (OSError, ValueError, KeyError) as exc:
                item["error"]=str(exc)
                item["status"]="failed"
        if item["status"]=="completed":
            cell["completed"]+=1
        elif item["status"] in ("pending","running"):
            cell["pending"]+=1
        else:
            cell["failed_or_interrupted"]+=1
        cell["members"].append(item)
    keys = ("client_ttft_ms_p95","client_e2e_ms_p95","client_tpot_estimate_ms_p95","successful_output_tokens_per_second","successful_requests_per_second")
    for key,cell in cells.items():
        completed = [m["summary"] for m in cell["members"] if m["status"]=="completed" and m.get("summary")]
        cell["descriptive_statistics"]={}
        for metric in keys:
            values=[s[metric] for s in completed if isinstance(s.get(metric),(int,float))]
            cell["descriptive_statistics"][metric]={"mean":statistics.mean(values) if values else None,"min":min(values) if values else None,"max":max(values) if values else None,"rounds":len(values)}
        values=[s.get("slo",{}).get("goodput_requests_per_second") for s in completed]
        values=[v for v in values if isinstance(v,(int,float))]
        cell["slo_goodput_mean"]=statistics.mean(values) if values else None
        cell["successful_requests"]=sum(s["successful_requests"] for s in completed)
        cell["recorded_requests_in_completed_rounds"]=sum(s["requests"] for s in completed)
        cell["comparison_result"]="baseline" if cell["policy"]=="gpu_only" else "insufficient_data"
    for key,cell in cells.items():
        if cell["policy"] in CPU_POLICIES:
            baseline=cells.get("gpu_only/"+cell["trace_profile"])
            consistency=[]
            verbatim_rates=[]
            similarity_rates=[]
            for m in cell["members"]:
                cand_key=(m["repeat"],key)
                base_key=(m["repeat"],"gpu_only/"+cell["trace_profile"])
                ours=outputs.get(cand_key)
                theirs=outputs.get(base_key)
                if ours is not None and theirs is not None:
                    if bool(ours) and ours==theirs:
                        consistency.append(True)
                        verbatim_rates.append(1.0)
                        similarity_rates.append(1.0)
                    else:
                        cand_info=run_meta.get(cand_key) or {}
                        base_info=run_meta.get(base_key) or {}
                        sim=None
                        if base_info.get("requests_path") and cand_info.get("requests_path"):
                            try:
                                sim=pair_output_similarity(base_info["requests_path"],cand_info["requests_path"])
                            except (OSError,ValueError,KeyError):
                                sim=None
                        if sim is not None:
                            verbatim_rates.append(sim["verbatim_rate"])
                            similarity_rates.append(sim["mean_similarity"])
                        if strict_output_required(base_info,cand_info):
                            consistency.append(False)
                        elif sim is not None and nondeterministic_drift_acceptable(
                                sim["verbatim_rate"],sim["mean_similarity"]):
                            consistency.append(True)
                        else:
                            consistency.append(False)
            cell["output_consistency"] = (False if False in consistency else
                                          True if consistency and len(consistency) == len(cell["members"]) else None)
            if verbatim_rates:
                cell["output_consistency_rate"] = round(statistics.mean(verbatim_rates), 6)
            if similarity_rates:
                cell["output_similarity_rate"] = round(statistics.mean(similarity_rates), 6)
            paired_complete=bool(baseline and cell["completed"]>=3 and baseline["completed"]>=3
                and not cell["failed_or_interrupted"] and not baseline["failed_or_interrupted"]
                and not cell["pending"] and not baseline["pending"])
            enough=paired_complete and all((m.get("summary") or {}).get("successful_requests",0)>=100 for m in cell["members"]+baseline["members"])
            ebpf_degraded = False
            if paired_complete and cell["trace_profile"] == "ebpf":
                cell["telemetry_comparable"] = comparable(
                    m.get("source_status", {}).get("sched", {}) for m in cell["members"] + baseline["members"])
                if not cell["telemetry_comparable"]:
                    cell["comparison_reason"] = "ebpf_quality_or_profile_mismatch"
                    ebpf_degraded = True
            if enough and cell["output_consistency"]:
                ours=cell["descriptive_statistics"]["client_e2e_ms_p95"]["mean"]
                theirs=baseline["descriptive_statistics"]["client_e2e_ms_p95"]["mean"]
                gain=(theirs-ours)/theirs*100 if theirs and ours is not None else None
                cell["e2e_p95_improvement_pct"]=gain
                if ebpf_degraded:
                    cell["comparison_result"]="telemetry_degraded"
                else:
                    threshold=manifest["config"]["effect_threshold_pct"]
                    if gain is not None:
                        cell["comparison_result"]="observed_improvement" if gain>threshold else "observed_regression" if gain<-threshold else "no_clear_gain"
                if ebpf_degraded:
                    continue
                by_repeat = {m["repeat"]: m for m in baseline["members"]}
                for candidate in cell["members"]:
                    reference = by_repeat[candidate["repeat"]]
                    problem = (reference.get("output_problem") or candidate.get("output_problem")
                               or ("load_change_diagnostic_only" if reference["concurrency"] != candidate["concurrency"] else None)
                               or performance_problem(reference["summary"], candidate["summary"], fixed=True))
                    if problem:
                        cell["comparison_result"] = "insufficient_data" if problem in (
                            "output_evidence_missing", "performance_evidence_missing", "load_change_diagnostic_only",
                            "incorrect_output", "output_incomplete_or_truncated") else "observed_regression"
                        cell["comparison_reason"] = problem
                        break
            elif consistency and not all(consistency):
                cell["comparison_result"]="output_mismatch"
    source_sets={}
    for name in ("workload_sha256","config.json_sha256","tokenizer_config.json_sha256","model_weights_digest","git_commit"):
        values={m["identities"].get(name) for m in run_info}
        source_sets[name]={"consistent":len(values)==1 and None not in values,"values":sorted(v for v in values if v is not None)}
    overhead = []
    for key,cell in cells.items():
        if cell["trace_profile"]=="off":
            continue
        baseline=cells.get(cell["policy"]+"/off")
        if baseline:
            ours=cell["descriptive_statistics"]["client_e2e_ms_p95"]["mean"]
            theirs=baseline["descriptive_statistics"]["client_e2e_ms_p95"]["mean"]
            overhead.append({"policy":cell["policy"],"profile":cell["trace_profile"],
                             "e2e_p95_relative_change_pct":(ours-theirs)/theirs*100 if ours is not None and theirs else None,
                             "completed_rounds":cell["completed"],"baseline_rounds":baseline["completed"],
                             "interpretation":"Descriptive instrumentation comparison; negative values may reflect noise or workload variability."})
    summary={"comparison_id":manifest["comparison_id"],"status":manifest["status"],"config":manifest["config"],
             "cells":cells,"identity_checks":source_sets,"instrumentation_comparisons":overhead,
             "manual_decisions":load_manual_decisions(folder),
             "evaluation_rule":{"minimum_completed_rounds":3,"minimum_successful_requests_per_round":100,
                                "effect_threshold_pct":manifest["config"]["effect_threshold_pct"],
                                "primary_observation":"client E2E P95; also inspect SLO goodput, TTFT, failures and resource cost",
                                "causality_established":False},
             "limitations":["Results below the sample/round gate remain insufficient_data.",
                            "Per-round P95 values are compared descriptively, not averaged to claim a pooled request P95.",
                            "off disables platform sampling/eBPF; request logging and offload event hooks remain common instrumentation.",
                            "CPU cache policies use additional CPU capacity; fixed GPU budget does not mean equal total memory resources.",
                            "No significance test or causal attribution is implied.",
                             "E2E P95 is primary. Each pair must also pass output, SLO, TTFT and throughput guards."]}
    from app.decisions import build_comparison_decision_record, write_decision_record
    source_sets["clean_worktree"]={"consistent":bool(run_info) and all(m["identities"].get("git_worktree_dirty") is False for m in run_info)}
    if any(not check["consistent"] for check in source_sets.values()):
        for cell in cells.values():
            if cell["policy"] in CPU_POLICIES and cell["output_consistency"] is not False:
                cell["comparison_result"]="incomparable_or_unverified_identity"
    decision_record=build_comparison_decision_record(manifest,summary)
    summary["decision_record"]=decision_record
    write_decision_record(folder,decision_record)
    write_json(folder/"summary.json",summary)
    from tools.report import comparison_report
    comparison_report(folder, manifest, summary)
    return summary


class Comparisons:
    def __init__(self,jobs):
        self.jobs=jobs
        self.root=jobs.root/".comparisons"
        self.thread=None
        self.stop_event=threading.Event()
        self.active_id=None
        self.lock=threading.RLock()

    def resolve(self,name):
        if not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in name):
            raise ValueError("Invalid comparison_id")
        folder=self.root/name
        if folder.is_symlink() or folder.resolve().parent!=self.root.resolve() or not folder.is_dir():
            raise FileNotFoundError(name)
        return folder

    def start(self,data):
        if isinstance(data, dict) and isinstance(data.get("base_config"), dict):
            pre_base = validate_config(data["base_config"], check_paths=False)
            self.jobs.validate_paths(pre_base)
        config=validate_request(data)
        if str(Path(config["base_config"]["model_path"]).resolve()) not in self.jobs.models():
            raise ValueError("Select a configured model")
        from tools.kv_capacity import check_capacity
        self.jobs.validate_paths(config["base_config"])
        check_capacity(config["base_config"])
        with self.lock,self.jobs.lock:
            if self.thread and self.thread.is_alive() or self.jobs.reservation is not None or any(r["status"]=="running" for r in self.jobs.list()):
                raise RuntimeError("An experiment/comparison is already active")
            name="cmp-"+utc_now().replace(":","").replace("-","").split(".")[0].replace("Z","")+"-"+uuid4().hex[:8]
            self.root.mkdir(parents=True,exist_ok=True)
            folder=self.root/name
            folder.mkdir()
            manifest={"comparison_id":name,"optimization_id":config["optimization_id"] or name,
                      "status":"running","created_at_utc":utc_now(),"owner_identity":identity(),
                      "config":config,"members":schedule(config)}
            write_json(folder/"manifest.json",manifest)
            self.jobs.reservation=name
            self.active_id=name
            self.stop_event.clear()
            self.thread=threading.Thread(target=self._run,args=(folder,manifest),daemon=True,name="tracekv-comparison")
            self.thread.start()
            return manifest

    def _run(self,folder,manifest):
        try:
            for member in manifest["members"]:
                if self.stop_event.is_set():
                    break
                cfg=dict(manifest["config"]["base_config"],policy=member["policy"],trace_profile=member["trace_profile"],
                         cpu_kv_blocks=manifest["config"]["cpu_kv_blocks"] if member["policy"] in CPU_POLICIES else 0)
                try:
                    run=self.jobs.start(cfg,comparison_id=manifest["comparison_id"],reservation=manifest["comparison_id"],
                                        optimization_id=manifest.get("optimization_id", manifest["comparison_id"]))
                    member.update(run_id=run["run_id"],status="running")
                    write_json(folder/"manifest.json",manifest)
                    proc=self.jobs.process
                    sent=False
                    while proc.poll() is None:
                        if self.stop_event.wait(.2) and not sent:
                            try:
                                self.jobs.stop(run["run_id"])
                            except ValueError:
                                if proc.poll() is None:
                                    raise
                            sent=True
                    proc.wait()
                    out=self.jobs.resolve(run["run_id"])
                    data=json.loads((out/"manifest.json").read_text())
                    if data["status"]=="running":
                        data.update(status="failed",phase="finished",error="Runner exited without final status",finished_at_utc=utc_now())
                        write_json(out/"manifest.json",data)
                        analyze(out)
                    member["status"]=data["status"]
                except Exception as exc:
                    member.update(status="failed",error=str(exc))
                write_json(folder/"manifest.json",manifest)
                summarize_comparison(folder,self.jobs.root)
            manifest["status"]="interrupted" if self.stop_event.is_set() else (
                "completed" if all(m["status"]=="completed" for m in manifest["members"]) else "failed")
        except Exception as exc:
            manifest.update(status="failed",error=str(exc))
        finally:
            manifest["finished_at_utc"]=utc_now()
            try:
                write_json(folder/"manifest.json",manifest)
                summarize_comparison(folder,self.jobs.root)
            finally:
                with self.jobs.lock:
                    if self.jobs.reservation==manifest["comparison_id"]:
                        self.jobs.reservation=None

    def stop(self,name):
        if name!=self.active_id or not self.thread or not self.thread.is_alive():
            raise ValueError("This controller does not own a live comparison")
        self.stop_event.set()
        return {"comparison_id":name,"status":"stopping"}

    def _read_manifest(self, folder, *, cached=False):
        from app.monitor_data import metadata
        name = folder.name
        manifest = metadata(folder / "manifest.json") if cached else read_json(folder / "manifest.json")
        if not isinstance(manifest, dict) or not isinstance(manifest.get("status"), str):
            raise ValueError(f"Invalid comparison manifest: {folder / 'manifest.json'}")
        with self.lock:
            is_owned = name == self.active_id and self.thread is not None and self.thread.is_alive()
        if manifest["status"] == "running" and not is_owned:
            manifest["status"] = "external_running" if alive(manifest.get("owner_identity")) else "interrupted"
            manifest["error"] = "Controller ownership changed; member runs retain their individual process state."
        return manifest

    def get(self, name):
        folder = self.resolve(name)
        manifest = self._read_manifest(folder, cached=True)
        manual_decisions = load_manual_decisions(folder)
        result = {"manifest": manifest, "decisions": {
            profile: f"/api/v1/comparisons/{name}/decisions/{profile}"
            for profile in ("off", "sampling", "ebpf")
            if (folder / f"decision-{profile}.json").is_file()
        }, "manual_decisions": manual_decisions}
        summary = None
        summary_path = folder / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(summary, dict):
                summary["manual_decisions"] = manual_decisions
            result["summary"] = summary
        from app.decisions import load_comparison_decision_record
        decision = load_comparison_decision_record(folder, manifest=manifest, summary=summary)
        if decision is not None:
            result["decision_record"] = decision
        return result

    def decision(self, name, profile, request=None):
        if profile not in ("off", "sampling", "ebpf"):
            raise ValueError("Unknown trace profile")
        folder = self.resolve(name)
        path = folder / f"decision-{profile}.json"
        with self.lock:
            if path.exists():
                saved = read_json(path)
                if request and request.candidate_policy and request.candidate_policy != saved.get("candidate_policy", "cpu_lru"):
                    raise ValueError("A decision already exists for a different policy")
                if request and (saved["outcome"], saved["reason"]) != (request.outcome, request.reason):
                    raise ValueError("A different decision has already been recorded for this profile")
                return saved
            if request is None:
                raise FileNotFoundError(path)
            with self.jobs.lock:
                record = build_decision(self.jobs, folder, profile, request)
                write_json(path, record)
                summary_path = folder / "summary.json"
                if summary_path.is_file():
                    manifest = read_json(folder / "manifest.json")
                    summary = read_json(summary_path)
                    if isinstance(summary, dict):
                        summary["manual_decisions"] = load_manual_decisions(folder)
                        from app.decisions import build_comparison_decision_record, write_decision_record
                        decision_record = build_comparison_decision_record(manifest, summary)
                        summary["decision_record"] = decision_record
                        write_decision_record(folder, decision_record)
                        write_json(summary_path, summary)
                        from tools.report import comparison_report
                        comparison_report(folder, manifest, summary)
            return record

    def list(self, optimization_id=None):
        if not self.root.exists():
            return []
        root_resolved = self.root.resolve()
        found = []
        for path in sorted(self.root.iterdir(), reverse=True):
            if path.is_dir() and not path.is_symlink():
                try:
                    resolved = path.resolve()
                    if not resolved.is_relative_to(root_resolved) or resolved == root_resolved:
                        continue
                    manifest = self._read_manifest(resolved, cached=True)
                except (ValueError, OSError):
                    continue
                if optimization_id is None or manifest.get("optimization_id", path.name) == optimization_id:
                    found.append(manifest)
                    if len(found) == 100:
                        break
        return found

    def close(self):
        self.stop_event.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=45)
