"""Run, inspect and control checkpointed TraceKV optimization tasks."""
import argparse
import json
from pathlib import Path

from contracts.cache import CPU_POLICIES, GPU_POLICIES
from app.optimization import Controller, Options, control, list_tasks, status
from app.provenance import read_json
from tools.results import history_path, results_root


def optimize(config, root, *, runner=None, **options):
    return Controller(root, runner).start(config, Options(**options))


def arguments(parser):
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", type=Path)
    for action in ("status", "pause", "cancel", "resume"):
        group.add_argument("--" + action, metavar="ID")
    group.add_argument("--list", action="store_true")
    parser.add_argument("--max-rounds", type=int)
    parser.add_argument("--window-seconds", type=int, default=60, help="Lookback for adaptive_multi recommendations")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--cpu-budgets", type=int, nargs="+", default=[72, 96])
    parser.add_argument("--min-gain-pct", type=float, default=5)
    parser.add_argument("--max-runs", type=int, default=201)
    parser.add_argument("--max-seconds", type=int)
    parser.add_argument("--screen-candidates", type=int, default=2, help="Shortlist size for formal adaptive_multi (0 disables)")
    parser.add_argument("--auto-token-limit", type=int, default=0, help="Compatibility option; automatic output mutation is disabled (0)")
    parser.add_argument("--live", action="store_true", help="Reuse a resident vLLM server across GPU/CPU policy switches")
    parser.add_argument("--decision-mode", choices=("conservative", "active_explore"), default=None,
                        help="Candidate selection mode: conservative or active_explore")
    parser.add_argument("--no-offline-replay", action="store_true",
                        help="Disable offline KV trace replay prescreening")
    parser.add_argument("--quick-explore", "--exploration", dest="quick_explore", action="store_true",
                        help="Fast exploration mode (1 pair per round, updates exploration_config only)")
    parser.add_argument("--allow-dirty-worktree", action="store_true",
                        help="Allow local demo/tuning runs on a dirty git worktree (records warning in report)")
    parser.add_argument("--strategy", default="adaptive_lru")
    parser.add_argument("--policies", nargs="+", choices=list(CPU_POLICIES), help="CPU eviction candidates")
    parser.add_argument("--gpu-policies", nargs="+", choices=GPU_POLICIES, help="GPU candidates for adaptive_multi")
    parser.add_argument("--monitors", nargs="+", default=[])
    parser.set_defaults(func=command)


def command(args):
    root = args.results_dir
    if args.config:
        search = {key: getattr(args, key) for key in ("max_rounds", "policies", "gpu_policies")
                  if getattr(args, key) is not None}
        path = optimize(read_json(args.config), root, **search,
                        repetitions=args.repetitions, budgets=args.cpu_budgets, threshold=args.min_gain_pct,
                        max_seconds=args.max_seconds, max_runs=args.max_runs, live=args.live,
                        decision_mode=args.decision_mode, use_offline_replay=not args.no_offline_replay,
                        screen_candidates=args.screen_candidates, auto_token_limit=args.auto_token_limit,
                        quick_explore=args.quick_explore, allow_dirty_worktree=args.allow_dirty_worktree,
                        strategy=args.strategy, monitors=args.monitors, window_seconds=args.window_seconds)
        result = status(path)
    elif args.resume:
        path = Controller(root).resume(args.resume)
        result = status(path)
    elif args.list:
        result = list_tasks(root)
    elif args.status:
        result = status(history_path(root, args.status))
    else:
        result = control(root, args.pause or args.cancel, "pause" if args.pause else "cancel")
    if not args.json and (args.config or args.resume):
        print(path)
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=results_root())
    parser.add_argument("--json", action="store_true")
    arguments(parser)
    try:
        command(parser.parse_args())
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))
