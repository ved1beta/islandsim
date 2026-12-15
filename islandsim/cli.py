"""``islandsim run <scenario.yaml>``, ``islandsim prep-data ...``; ``report`` and ``sweep`` arrive in M3."""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="islandsim")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a scenario")
    r.add_argument("scenario")
    r.add_argument("--out", default="runs")
    r.add_argument("--name", default=None, help="run directory name (default: <scenario>-<timestamp>)")
    r.add_argument("-o", "--override", action="append", default=[], help="dotted override, e.g. train.seed=1")

    sub.add_parser("prep-data", help="tokenize a dataset into shards (see islandsim.data.prep)", add_help=False)
    sub.add_parser("report", help="plots and summary table for run directories", add_help=False)
    sub.add_parser("sweep", help="(M3) run a sweep file")

    args, rest = ap.parse_known_args(argv)
    if args.cmd == "report":
        from islandsim.report import main as report_main

        report_main(rest)
    elif args.cmd == "prep-data":
        from islandsim.data.prep import main as prep_main

        prep_main(rest)
    elif args.cmd == "run":
        if rest:
            ap.error(f"unrecognized arguments: {rest}")
        from islandsim.config.schema import load_scenario
        from islandsim.runner import run

        final = run(load_scenario(args.scenario, args.override), args.out, args.name)
        if final.get("run_dir") or "WORLD_SIZE" not in __import__("os").environ:
            print(json.dumps({k: v for k, v in final.items() if not k.startswith("_")}, indent=2))
    else:
        sys.exit(f"`islandsim {args.cmd}` is not implemented yet (milestone M3)")


if __name__ == "__main__":
    main()
