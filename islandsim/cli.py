"""Command line.

    islandsim run <scenario.yaml> [-o key=value ...] [--dry-run]
    islandsim sweep <sweep.yaml> [--dry-run]
    islandsim report <run_dir> [<run_dir> ...] --out <dir>
    islandsim prep-data ...
    islandsim linkbench [--quick]          (real mode: measured TCP transfers vs the link model)
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def _print_final(final: dict) -> None:
    print(json.dumps({k: v for k, v in final.items() if not k.startswith("_")}, indent=2, default=str))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="islandsim")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a scenario")
    r.add_argument("scenario")
    r.add_argument("--out", default="runs")
    r.add_argument("--name", default=None, help="run directory name (default: <scenario>-<timestamp>)")
    r.add_argument("-o", "--override", action="append", default=[], help="dotted override, e.g. train.seed=1")
    r.add_argument("--dry-run", action="store_true", help="build the timeline only (timing, comm, staleness)")

    s = sub.add_parser("sweep", help="run a sweep file (several scenarios / override grids) and report")
    s.add_argument("sweep")
    s.add_argument("--out", default="runs")
    s.add_argument("--dry-run", action="store_true")

    sub.add_parser("prep-data", help="tokenize a dataset into shards (see islandsim.data.prep)", add_help=False)
    sub.add_parser("report", help="plots and summary table for run directories", add_help=False)
    sub.add_parser("linkbench", help="real-mode TCP transfers vs the link model", add_help=False)

    args, rest = ap.parse_known_args(argv)
    if args.cmd == "report":
        from islandsim.report import main as report_main

        report_main(rest)
    elif args.cmd == "prep-data":
        from islandsim.data.prep import main as prep_main

        prep_main(rest)
    elif args.cmd == "linkbench":
        from islandsim.realnet import linkbench_main

        linkbench_main(rest)
    elif args.cmd == "sweep":
        if rest:
            ap.error(f"unrecognized arguments: {rest}")
        from islandsim.sweep import run_sweep

        run_sweep(args.sweep, args.out, dry=args.dry_run)
    elif args.cmd == "run":
        if rest:
            ap.error(f"unrecognized arguments: {rest}")
        from islandsim.config.schema import load_scenario

        sc = load_scenario(args.scenario, args.override)
        if args.dry_run:
            from islandsim.executor import dry_run

            _print_final(dry_run(sc, args.out, args.name))
            return
        from islandsim.runner import run

        final = run(sc, args.out, args.name)
        if final.get("run_dir") or "WORLD_SIZE" not in os.environ:
            _print_final(final)
    else:
        sys.exit(f"unknown command {args.cmd}")


if __name__ == "__main__":
    main()
