"""Run directories and jsonl event logging.

Each run writes a self-contained directory::

    runs/<scenario>-<timestamp>/
      config.resolved.yaml   the validated scenario after overrides
      run_meta.json          git hash, versions, device, parameter count, deviations
      metrics.jsonl          one JSON object per event ({"event": "train" | "eval" | ...})
      final_eval.json        final held-out loss and bits per byte
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from islandsim.config.schema import Scenario


def git_hash() -> str:
    if os.environ.get("ISLANDSIM_GIT"):  # set by modal_app.py, where the repo is not available
        return os.environ["ISLANDSIM_GIT"]
    try:
        root = Path(__file__).resolve().parent.parent
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True).stdout
        return h.stdout.strip() + ("-dirty" if dirty.strip() else "")
    except Exception:
        return "unknown"


class RunLogger:
    def __init__(self, out_root: str | Path, scenario: Scenario, run_name: str | None = None, enabled: bool = True):
        self.enabled = enabled
        self.t0 = time.time()
        name = run_name or f"{scenario.name}-{time.strftime('%Y%m%d-%H%M%S')}"
        self.dir = Path(out_root) / name
        self.deviations: list[str] = []
        if enabled:
            self.dir.mkdir(parents=True, exist_ok=False)
            (self.dir / "config.resolved.yaml").write_text(yaml.safe_dump(scenario.model_dump(mode="json"), sort_keys=False))
            self._f = open(self.dir / "metrics.jsonl", "a", buffering=1)

    @classmethod
    def attach(cls, out_root: str | Path, run_name: str, filename: str) -> "RunLogger":
        """Secondary writer (e.g. another island's leader) appending to its own file in an existing run dir."""
        self = cls.__new__(cls)
        self.enabled, self.t0, self.dir, self.deviations = True, time.time(), Path(out_root) / run_name, []
        self._f = open(self.dir / filename, "a", buffering=1)
        return self

    def write_jsonl(self, name: str, rows: list[dict]) -> None:
        if self.enabled:
            with open(self.dir / name, "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")

    def note_deviation(self, msg: str) -> None:
        """Record a departure from the reference recipe; also printed so it is never silent."""
        self.deviations.append(msg)
        print(f"[deviation] {msg}")

    def write_meta(self, **extra: Any) -> None:
        if not self.enabled:
            return
        meta = {
            "git": git_hash(),
            "torch": torch.__version__,
            "python": platform.python_version(),
            "host": platform.node(),
            "cuda": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "deviations": self.deviations,
            **extra,
        }
        (self.dir / "run_meta.json").write_text(json.dumps(meta, indent=2))

    def log(self, event: str, **fields: Any) -> None:
        if self.enabled:
            self._f.write(json.dumps({"event": event, "real_time_s": round(time.time() - self.t0, 3), **fields}) + "\n")

    def write_json(self, name: str, obj: dict) -> None:
        if self.enabled:
            (self.dir / name).write_text(json.dumps(obj, indent=2))

    def close(self) -> None:
        if self.enabled:
            self._f.close()


def read_metrics(run_dir: str | Path) -> list[dict]:
    with open(Path(run_dir) / "metrics.jsonl") as f:
        return [json.loads(line) for line in f]
