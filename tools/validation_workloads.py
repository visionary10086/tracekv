"""Create fixed controls for the cache experiments without changing sampling."""
import json
from pathlib import Path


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
