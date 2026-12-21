"""Create fixed controls, representative workload metadata, and workload classifiers."""
import json
from pathlib import Path

from tools.benchmark import load_cases


WORKLOAD_CATEGORIES = (
    "short_probe",
    "normal_generation",
    "multiturn",
    "hotspot_revisit",
    "sequential_scan",
    "hotspot_shift",
    "general",
)

REPRESENTATIVE_WORKLOAD_SPECS = {
    "gen-normal-chat.jsonl": {
        "category": "normal_generation",
        "min_cases": 24,
        "description": "Normal 2-4 sentence text generation (QA, explanation, summary) for realistic E2E/TPOT.",
    },
    "gen-multiturn.jsonl": {
        "category": "multiturn",
        "min_cases": 24,
        "description": "Multi-turn conversations with shared system prompt and growing user/assistant context.",
    },
    "kv-hotspot-revisit.jsonl": {
        "category": "hotspot_revisit",
        "min_cases": 40,
        "description": "Frequent revisits of a few long shared hot prefixes interleaved with occasional cold prefixes.",
    },
    "kv-seq-scan.jsonl": {
        "category": "sequential_scan",
        "min_cases": 40,
        "description": "One-time sequential long-prefix scans interleaved with repeated hot prefixes for scan resistance.",
    },
    "kv-hotspot-shift.jsonl": {
        "category": "hotspot_shift",
        "min_cases": 40,
        "description": "Phased hotspot drift from hot set A in the first half to hot set B in the second half.",
    },
}

_SHORT_PROBE_MARKERS = (
    "reply with exactly ok",
    "nothing else.",
)


def _is_short_probe_case(item: dict) -> bool:
    expected = item.get("expected_output")
    if isinstance(expected, str) and len(expected.strip()) <= 4:
        return True
    messages = item.get("messages") or []
    if not messages:
        return False
    last_content = str(messages[-1].get("content", "")).lower()
    return any(marker in last_content for marker in _SHORT_PROBE_MARKERS)


def _is_multiturn_case(item: dict) -> bool:
    messages = item.get("messages") or []
    if len(messages) < 3:
        return False
    return any(isinstance(m, dict) and m.get("role") == "assistant" for m in messages)


def workload_category(workload_path, cases=None) -> str:
    """Classify a workload into a canonical category for reporting and trend grouping.

    Returns one of:
      "short_probe" | "normal_generation" | "multiturn" |
      "hotspot_revisit" | "sequential_scan" | "hotspot_shift" | "general"
    """
    path = Path(workload_path) if workload_path else None
    name = path.name.lower() if path is not None else ""
    stem = path.stem.lower() if path is not None else ""

    if name in REPRESENTATIVE_WORKLOAD_SPECS:
        return REPRESENTATIVE_WORKLOAD_SPECS[name]["category"]

    if "multiturn" in stem or "multi-turn" in stem or "multi_turn" in stem:
        return "multiturn"
    if "hotspot-revisit" in stem or "hotspot_revisit" in stem:
        return "hotspot_revisit"
    if "seq-scan" in stem or "seq_scan" in stem or "sequential" in stem:
        return "sequential_scan"
    if "hotspot-shift" in stem or "hotspot_shift" in stem:
        return "hotspot_shift"
    if "normal-chat" in stem or "normal_chat" in stem or "normal-gen" in stem:
        return "normal_generation"

    loaded_cases = cases
    if loaded_cases is None and path is not None and path.is_file():
        try:
            loaded_cases = load_cases(path)
        except (OSError, ValueError, json.JSONDecodeError):
            loaded_cases = None

    if loaded_cases:
        total = len(loaded_cases)
        multiturn_count = sum(1 for c in loaded_cases if _is_multiturn_case(c))
        if multiturn_count * 2 >= total:
            return "multiturn"
        short_probe_count = sum(1 for c in loaded_cases if _is_short_probe_case(c))
        if short_probe_count * 2 >= total:
            return "short_probe"

    if any(token in stem for token in ("handbook", "verify-hot", "verify-distinct", "verify-shift")):
        return "short_probe"
    if stem == "smoke":
        return "normal_generation"
    return "general"


def validate_workload(workload_path) -> dict:
    """Validate a workload file via load_cases and return summary metadata."""
    path = Path(workload_path)
    loaded = load_cases(path)
    category = workload_category(path, loaded)
    spec = REPRESENTATIVE_WORKLOAD_SPECS.get(path.name)
    min_cases = spec["min_cases"] if spec else 1
    if len(loaded) < min_cases:
        raise ValueError(f"{path.name} has {len(loaded)} cases, expected at least {min_cases}")
    return {
        "path": str(path),
        "name": path.name,
        "category": category,
        "case_count": len(loaded),
    }


def cases(mode):
    for i in range(100):
        if mode == "decode":
            start = 1 + 10 * (i % 4)
            prompt = (f"List every integer from {start} through {start + 79} inclusive. "
                      "Use decimal digits separated by commas. No spaces, explanation or final punctuation.")
            answer = ",".join(str(n) for n in range(start, start + 80))
        else:
            # Identical lengths and tails across controls. 20 cold requests break up the hot set.
            group = i
            if mode != "distinct" and i % 5:
                group = 100 + i % 2 + (2 if mode == "shift" and i >= 50 else 0)
            prompt = (f"Group {group:03d}. " + "reference " * 160 +
                      f"\nTicket {i:03d}. Reply with exactly OK and nothing else.")
            answer = "OK"
        yield dict(id=f"{mode}-{i:03d}", messages=[dict(role="user", content=prompt)],
                   expected_output=answer)


def generate(folder):
    for mode in ("distinct", "hot", "shift", "decode"):
        path = folder / f"verify-{mode}.jsonl"
        data = "".join(json.dumps(row) + "\n" for row in cases(mode)).encode()
        if path.exists():
            if path.read_bytes() != data:
                raise FileExistsError(f"Refusing to overwrite a different workload at {path}")
        else:
            with path.open("xb") as stream:
                stream.write(data)


if __name__ == "__main__":
    generate(Path(__file__).resolve().parents[1] / "workloads")
