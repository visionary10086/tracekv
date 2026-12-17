"""Rebuild the bundled Qwen3 case from the six archived runs, without inference."""
import argparse
import json
from pathlib import Path

from app.jobs import Jobs
from app.provenance import output_digest
from app.window_advice import analyze_window
from contracts.platform import WindowStrategyRequest
from policy.optimization import evaluate_pairs


def read(folder, name):
    return json.loads((folder / name).read_text(encoding="utf-8"))


def member(folder):
    manifest = read(folder, "manifest.json")
    cfg = manifest["config"]
    digest_info = output_digest(folder / "requests.jsonl")
    if digest_info is None:
        raise ValueError(f"缺少有效请求输出摘要 {folder.name}")
    digest, count = digest_info
    keys = ("git_commit", "git_worktree_dirty", "model_weights_digest", "config.json_sha256",
            "tokenizer_config.json_sha256", "workload_sha256")
    metrics = read(folder, "analysis.json")["kv_monitoring"]["metrics"]
    expected_cpu = {"cpu_lru": 72, "gpu_only": 0}.get(cfg.get("policy"))
    if (manifest["status"] != "completed" or manifest["run_id"] != folder.name
            or Path(cfg["model_path"]).name != "Qwen3-8B-AWQ"
            or Path(cfg["workload_path"]).name != "kv-reuse-pressure.jsonl"
            or (cfg["requests"], cfg["max_tokens"], cfg["concurrency"], cfg["gpu_kv_blocks"],
                cfg["max_model_len"], cfg["gpu_policy"]) != (100, 4, 1, 33, 512, "gpu_lru")
            or expected_cpu is None or cfg["cpu_kv_blocks"] != expected_cpu):
        raise ValueError(f"实验条件不匹配 {folder.name}")
    return dict(run_id=folder.name, identities={k: manifest[k] for k in keys}, config=cfg,
                request_summary=read(folder, "request_summary.json"), output_digest=digest,
                output_count=count, host_available_mb_min=metrics["host_available_mb_min"]["value"],
                host_memory_floor_mb=1024)


def collect(root):
    runs = [member(p.parent) for p in sorted(root.glob("*/manifest.json"))]
    if len(runs) != 6:
        raise ValueError("需要三组成对实验")
    pairs = []
    for i in range(0, 6, 2):
        pair = {("baseline" if r["config"]["policy"] == "gpu_only" else "candidate"): r
                for r in runs[i:i+2]}
        if len(pair) != 2:
            raise ValueError("相邻实验必须分别为基线和候选")
        pairs.append(pair)
    outcome, reason, gains = evaluate_pairs(pairs, 5)
    if outcome != "rollback" or reason != "paired_ttft_gain_below_threshold":
        raise ValueError(f"实测结论与演示案例不符 {reason}")
    if any(g >= 0 for g in gains) or any(
        p["candidate"]["request_summary"]["successful_requests_per_second"] <=
        p["baseline"]["request_summary"]["successful_requests_per_second"] for p in pairs
    ):
        raise ValueError("本案例要求三组均为吞吐提升、首 token P95 变慢")
    windows = []
    for run in pairs[0].values():
        req = WindowStrategyRequest(run_id=run["run_id"], window_seconds=60, candidate_cpu_kv_blocks=72)
        advice, _ = analyze_window(Jobs(root), None, req)
        ev = advice["evidence"]
        windows.append(dict(policy=run["config"]["policy"], samples=ev["samples"],
                            reason=advice["reason"], first=ev["ranked"][0]["id"],
                            repeats=ev["case_reuse"].get("repeats"),
                            **{k: ev["metrics"][k]["value"] for k in
                               ("prefix_hit_ratio", "total_hit_ratio", "kv_usage_peak", "reload_ms_p95")}))
    if {w["policy"]: w["first"] for w in windows}.get("gpu_only") != "cpu_lru":
        raise ValueError("基线窗口试算已改变，请同步更新演示讲解")
    fields = ("client_ttft_ms_p95", "client_e2e_ms_p95", "successful_requests_per_second")

    def point(run):
        return [run["run_id"], *(run["request_summary"][k] for k in fields)]

    return dict(windows={w["policy"]: w for w in windows}, outcome=outcome, reason=reason,
                pairs=[dict(a=point(p["baseline"]), b=point(p["candidate"]), gain=g,
                            matched=p["baseline"]["output_count"]) for p, g in zip(pairs, gains)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.dumps(collect(args.archive.resolve()), ensure_ascii=False, allow_nan=False)
    template = Path(__file__).resolve().parents[1] / "app/static/demo.html"
    prefix, body = template.read_text(encoding="utf-8").split('<script type="application/json" id="data">')
    suffix = body.split("</script>", 1)[1]
    args.output.write_text(prefix + '<script type="application/json" id="data">' +
                           data.replace("<", "\\u003c") + "</script>" + suffix, encoding="utf-8")
