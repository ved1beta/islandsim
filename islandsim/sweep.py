"""``islandsim sweep <sweep.yaml>``: run several scenarios and override grids, then report.

    name: m3_all                       # output group: <out>/<name>/<run>
    overrides: [train.device=cpu]      # applied to every run (optional)
    grid:                              # cartesian product applied to every run (optional)
      train.seed: [0, 1]
    runs:
      - {scenario: scenarios/diloco_4islands_ideal.yaml, name: ideal}
      - {scenario: scenarios/diloco_4islands_straggler.yaml, name: straggler_drop,
         overrides: [merge_policy.name=drop_late, merge_policy.params.deadline_s=5]}
    dry_run: false                     # timeline only (also settable with --dry-run)

Runs execute one after another in this process (single-process virtual mode), so a sweep is
meant for CPU / single-GPU scales and for dry runs at any scale. Multi-GPU runs go through
torchrun (or modal_app.py) one scenario at a time.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import yaml

from islandsim.config.schema import load_scenario


def expand(spec: dict) -> list[tuple[str, str, list[str]]]:
    """(run name, scenario path, overrides) for every run in the sweep."""
    common = list(spec.get("overrides", []))
    grid = spec.get("grid") or {}
    keys = list(grid)
    combos = list(itertools.product(*(grid[k] for k in keys))) or [()]
    out = []
    for r in spec["runs"]:
        base = r.get("name") or Path(r["scenario"]).stem
        for combo in combos:
            ov = common + list(r.get("overrides", [])) + [f"{k}={json.dumps(v)}" for k, v in zip(keys, combo)]
            suffix = "".join(f"-{k.split('.')[-1]}{v}" for k, v in zip(keys, combo))
            out.append((base + suffix, r["scenario"], ov))
    return out


def run_sweep(path: str, out_root: str = "runs", dry: bool = False) -> list[Path]:
    spec = yaml.safe_load(Path(path).read_text())
    dry = dry or bool(spec.get("dry_run", False))
    group = Path(out_root) / spec.get("name", Path(path).stem)
    group.mkdir(parents=True, exist_ok=True)
    dirs = []
    for name, scen, ov in expand(spec):
        sc = load_scenario(scen, ov)
        print(f"[sweep] {name}: {scen} {' '.join(ov)}")
        if dry:
            from islandsim.executor import dry_run

            res = dry_run(sc, str(group), name)
        else:
            from islandsim.runner import run

            res = run(sc, str(group), name)
        dirs.append(Path(res["run_dir"]))
    from islandsim.report import main as report_main

    report_main([str(d) for d in dirs] + ["--out", str(group)])
    return dirs
