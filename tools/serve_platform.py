"""Start TraceKV's local Linux monitoring platform."""
import argparse
import os
from pathlib import Path
import platform
import uvicorn


def serve(host: str = "127.0.0.1", port: int = 8010, results_dir: Path | None = None) -> None:
    if platform.system() != "Linux":
        raise RuntimeError("Run the monitoring platform in Linux / WSL")
    if results_dir is not None:
        os.environ["TRACEKV_RESULTS_DIR"] = str(results_dir.resolve())
    uvicorn.run("app.main:app", host=host, port=port, workers=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()
    try:
        serve(port=args.port)
    except RuntimeError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
