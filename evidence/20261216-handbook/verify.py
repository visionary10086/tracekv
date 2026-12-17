"""Check the archived paired trials using only Python's standard library."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

HERE = Path(__file__).resolve().parent


def read_json(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def rows(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def check(ok, context):
    if not ok:
        raise ValueError(f"Inconsistent evidence: {context}")


def summarize(records, meta):
    # Inclusive linear interpolation matches tools.benchmark.percentile.
    def p95(field):
        values = [float(r[field]) for r in records]
        return quantiles(values, n=100, method="inclusive")[94]

    tokens = sum(int(r["completion_tokens"]) for r in records)
    return dict(ttft=p95("ttft_ms"), e2e=p95("e2e_ms"),
                tok_s=tokens / meta["measurement_seconds"],
                evicted_blocks=meta["evicted_blocks"], prefix_block_hits=meta["prefix_block_hits"])


def main():
    cfg = read_json("experiment.json")
    tasks, runs = read_json("decisions.json"), read_json("runs.json")
    workload = HERE.parents[1] / cfg["config"]["workload_path"]
    digest = hashlib.sha256(workload.read_bytes()).hexdigest()
    cases = [json.loads(line)["id"] for line in workload.read_text(encoding="utf-8").splitlines()]
    records = defaultdict(list)
    for row in rows("requests.csv"):
        records[row["run_id"]].append(row)
    check(len(tasks) == 3 and len(runs) == 18 and set(records) == set(runs), "run roster")
    check(len({r["model_weights_digest"] for r in runs.values()}) == 1, "model")
    remaining = {(name, i) for name in tasks for i in range(1, 4)}
    used = set()
    changes = defaultdict(list)
    for pair in rows("paired.csv"):
        task, i = tasks[pair["task"]], int(pair["pair"])
        remaining.remove((pair["task"], i))
        check(task["optimization_id"] == pair["optimization_id"], "task ID")
        stats, inputs = {}, []
        for side in ("LRU", "SLRU"):
            key = pair[side + "_id"]
            meta = runs[key]
            check(key not in used and meta["gpu_policy"] == "gpu_" + side.lower(), key)
            used.add(key)
            check(meta["optimization_id"] == task["optimization_id"], key)
            check(meta["workload_sha256"] == digest, "workload SHA-256")
            data = sorted(records[key], key=lambda r: int(r["request_id"]))
            check(len(data) == cfg["config"]["requests"], key)
            for index, r in enumerate(data):
                check(int(r["request_id"]) == index and r["case_id"] == cases[index % len(cases)], key)
                check(r["success"] == "True" and r["output_text"] == "OK"
                      and r["finish_reason"] == "stop" and int(r["completion_tokens"]) == 2, key)
            inputs.append([r["prompt_tokens"] for r in data])
            stats[side] = summarize(data, meta)
            for metric, value in stats[side].items():
                check(math.isclose(value, float(pair[side + "_" + metric])), (key, metric))
        check(inputs[0] == inputs[1], "prompt lengths")
        for metric in ("ttft", "e2e", "tok_s"):
            delta = stats["SLRU"][metric] / stats["LRU"][metric] - 1
            gain = delta * (100 if metric == "tok_s" else -100)
            check(math.isclose(gain, float(pair[metric + "_pct"])), metric)
            changes[metric].append(gain)
            if metric == "ttft":
                check(math.isclose(gain, task["paired_ttft_p95_gain_pct"][i - 1]), "decision")
                check(gain > cfg["options"]["threshold"] and task["outcome"] == "accept", "threshold")
    check(not remaining and used == set(runs), "pair coverage")
    print(f"Verified {len(used)} paired runs, {sum(map(len, records.values()))} requests")
    for metric, gains in changes.items():
        print(f"{metric} median improvement {median(gains):.2f}% ({min(gains):.2f} to {max(gains):.2f}%)")


if __name__ == "__main__":
    main()
