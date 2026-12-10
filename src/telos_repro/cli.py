"""``telos-repro`` CLI: list | status | run | plot."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from telos_repro import __version__
from telos_repro.runner import (
    build_experiment_argv,
    build_plot_argv,
    get_context,
    run_argv,
    status_experiment,
)


def _cmd_list(args: argparse.Namespace) -> int:
    root, _paths, experiments, plots = get_context()
    print(f"repo: {root}")
    print(f"paths: {_paths.get('_config_path')}")
    print(f"backend: {_paths.get('backend', 'telos')}")
    print()
    print("Experiments:")
    for eid, exp in experiments.items():
        kind = exp.kind
        plot = f"  plot={exp.plot_id}" if exp.plot_id else ""
        print(f"  {eid:40s} [{kind}]{plot}")
        if args.verbose and exp.description:
            print(f"      {exp.description}")
        if args.verbose and exp.notes:
            print(f"      Notes: {exp.notes}")
    print()
    print("Plots:")
    for pid, plot in plots.items():
        print(f"  {pid:40s} mode={plot.plot_mode}")
        if args.verbose and plot.description:
            print(f"      {plot.description}")
        if args.verbose and plot.notes:
            print(f"      Notes: {plot.notes}")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    root, paths, experiments, _plots = get_context()
    ids = [args.experiment] if args.experiment else list(experiments)
    rows = []
    for eid in ids:
        if eid not in experiments:
            print(f"unknown experiment: {eid}", file=sys.stderr)
            return 2
        rows.append(status_experiment(experiments[eid], root, paths))

    if args.json:
        print(json.dumps(rows, indent=2))
        return 0

    for row in rows:
        local = "yes" if row["outdir_exists"] else "no"
        print(f"{row['id']:40s}  local={local} summaries={row['local_summary_count']}")
        if args.verbose:
            print(f"  outdir:  {row['outdir']}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    root, paths, experiments, _plots = get_context()
    if args.experiment not in experiments:
        print(f"unknown experiment: {args.experiment}", file=sys.stderr)
        print("Use: telos-repro list", file=sys.stderr)
        return 2
    exp = experiments[args.experiment]
    argv = build_experiment_argv(exp, root, paths, extra_args=list(args.extra or []))
    return run_argv(argv, repo_root=root, paths=paths, dry_run=args.dry_run)


def _cmd_plot(args: argparse.Namespace) -> int:
    root, paths, experiments, plots = get_context()
    key = args.target
    # Allow experiment id → linked plot, or direct plot id.
    if key in experiments and experiments[key].plot_id:
        key = experiments[key].plot_id  # type: ignore[assignment]
    if key not in plots:
        print(f"unknown plot (or experiment without plot=): {args.target}", file=sys.stderr)
        print("Use: telos-repro list", file=sys.stderr)
        return 2
    plot = plots[key]
    argv = build_plot_argv(plot, root, paths, extra_args=list(args.extra or []))
    return run_argv(argv, repo_root=root, paths=paths, dry_run=args.dry_run)



def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="telos-repro",
        description=(
            "Paper reproduction add-on for product Telos: list/status/run/plot. "
            "Train/predict use product telos via telos_repro.backend."
        ),
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    pl = sub.add_parser("list", help="List registered experiments and plots")
    pl.add_argument("-v", "--verbose", action="store_true")
    pl.set_defaults(func=_cmd_list)

    ps = sub.add_parser("status", help="Show which experiments have local results")
    ps.add_argument("experiment", nargs="?", help="Experiment id (default: all)")
    ps.add_argument("-v", "--verbose", action="store_true")
    ps.add_argument("--json", action="store_true")
    ps.set_defaults(func=_cmd_status)

    pr = sub.add_parser(
        "run",
        help="Run a registered experiment (forwards extra args after --)",
    )
    pr.add_argument("-n", "--dry-run", action="store_true", help="Print command only")
    pr.add_argument("experiment", help="Experiment id from the registry")
    pr.set_defaults(func=_cmd_run, extra=[])

    pp = sub.add_parser(
        "plot",
        help="Run a registered plot (or experiment id that has plot=)",
    )
    pp.add_argument("-n", "--dry-run", action="store_true")
    pp.add_argument("target", help="Plot id or experiment id with a linked plot")
    pp.set_defaults(func=_cmd_plot, extra=[])


    return p


def _split_forwarded_argv(argv: list[str]) -> tuple[list[str], list[str]]:
    """Split ``cmd ... -- forwarded`` so ``-n`` is not swallowed by REMAINDER."""
    if "--" not in argv:
        return argv, []
    idx = argv.index("--")
    return argv[:idx], argv[idx + 1 :]


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    own, forwarded = _split_forwarded_argv(raw)
    parser = build_parser()
    args = parser.parse_args(own)
    args.extra = forwarded
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
