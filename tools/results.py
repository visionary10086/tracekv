"""Shared durable results root and exact optimization lookup for CLI and Web."""
import os
from pathlib import Path
import re


def results_root():
    return Path(os.environ.get("TRACEKV_RESULTS_DIR") or Path(__file__).resolve().parents[1] / "results").resolve()


def histories(root):
    parent = Path(root) / ".optimizations"
    if parent.is_symlink():
        raise ValueError("Invalid optimization directory")
    paths = [p for p in parent.glob("opt-*/history.json")
             if not p.parent.is_symlink() and not p.is_symlink() and p.is_file()]
    return sorted(paths, key=lambda p: (p.stat().st_mtime_ns, p.parent.name), reverse=True)


def history_path(root, task):
    if task == "latest":
        paths = histories(root)
        if paths:
            return paths[0]
    elif re.fullmatch(r"opt-[A-Za-z0-9_-]{1,100}", task):
        parent = Path(root) / ".optimizations"
        path = parent / task / "history.json"
        if not (parent.is_symlink() or path.parent.is_symlink() or path.is_symlink()) and path.is_file():
            return path
    else:
        raise ValueError("Invalid optimization ID")
    raise FileNotFoundError(f"找不到优化记录 {task}，请核对结果根目录 {root} 和任务 ID")
