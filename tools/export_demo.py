"""Rebuild the bundled Qwen3 case from the six archived runs, without inference."""
import argparse
import json
from pathlib import Path

from app.provenance import output_completeness, output_digest
from policy.optimization import evaluate_pairs


TEMPLATE = Path(__file__).resolve().parents[1] / "app/static/demo.html"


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
                output_completeness=output_completeness(folder / "requests.jsonl"),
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
    # Only the original archive has these historical, case-ID-based recommendations.
    frozen = json.loads(TEMPLATE.read_text(encoding="utf-8").split(
        '<script type="application/json" id="data">')[1].split("</script>")[0])
    review, review_reason, _ = evaluate_pairs(pairs, 5)
    gains = []
    for pair, old in zip(pairs, frozen["pairs"], strict=True):
        a, b = pair["baseline"], pair["candidate"]
        if ([a["run_id"], b["run_id"]] != [old["a"][0], old["b"][0]]
                or a["output_digest"] != b["output_digest"] or a["output_count"] != 100):
            raise ValueError("实验编号或输出与历史回放不符")
        before, after = a["request_summary"], b["request_summary"]
        gain = (1 - after["client_ttft_ms_p95"] / before["client_ttft_ms_p95"]) * 100
        if gain >= 0 or after["successful_requests_per_second"] <= before["successful_requests_per_second"]:
            raise ValueError("本案例要求三组均为吞吐提升、首 token P95 变慢")
        gains.append(gain)
    fields = ("client_ttft_ms_p95", "client_e2e_ms_p95", "successful_requests_per_second")

    def point(run):
        return [run["run_id"], *(run["request_summary"][k] for k in fields)]

    return dict(windows=frozen["windows"], outcome=frozen["outcome"], reason=frozen["reason"],
                current_review=review, current_review_reason=review_reason,
                pairs=[dict(a=point(p["baseline"]), b=point(p["candidate"]), gain=g,
                            matched=p["baseline"]["output_count"]) for p, g in zip(pairs, gains)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.dumps(collect(args.archive.resolve()), ensure_ascii=False, allow_nan=False)
    prefix, body = TEMPLATE.read_text(encoding="utf-8").split('<script type="application/json" id="data">')
    suffix = body.split("</script>", 1)[1]
    args.output.write_text(prefix + '<script type="application/json" id="data">' +
                           data.replace("<", "\\u003c") + "</script>" + suffix, encoding="utf-8")
