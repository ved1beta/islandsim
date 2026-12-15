"""Fault schedules per island: crashes with rejoin, and slowdown windows. Tensor-free.

Scenario syntax (``islands[i].faults``), all step numbers in the island's own optimizer steps:

    - {type: crash, at_step: 300, down_steps: 100}              # one crash
    - {type: crash, at_step: 300, down_steps: 100, every: 600}  # periodic churn: 300, 900, ...
    - {type: slow, from_step: 1000, to_step: 1500, factor: 0.5} # half speed for those steps

Crash semantics (timeline.py implements them):

* The island dies when it is about to start step ``at_step``. Local work since its last send is
  lost, as are messages in flight to it. Messages it already sent are still delivered.
* It is down for ``down_steps`` x its nominal step time, then rejoins: it waits for an active
  donor island to reach a clean point (end of a step with no round in flight), receives the
  donor's global params, outer-optimizer state and inner AdamW state over the donor->joiner link,
  and resumes at the donor's step count. Skipped steps are not trained (their tokens are lost).
* Other islands stop expecting its messages while it is down (perfect failure detection).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict


class CrashFault(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["crash"]
    at_step: int
    down_steps: int
    every: int | None = None


class SlowFault(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["slow"]
    from_step: int
    to_step: int
    factor: float  # speed multiplier during the window (0.5 = steps take twice as long)


@dataclass
class FaultPlan:
    crash_steps: list[tuple[int, int]]  # (step, down_steps), ascending
    slow: list[SlowFault]

    @classmethod
    def from_config(cls, faults: list[dict], total_steps: int) -> "FaultPlan":
        crashes, slow = [], []
        for f in faults:
            kind = f.get("type")
            if kind == "crash":
                c = CrashFault.model_validate(f)
                if c.at_step < 1 or c.down_steps < 0:
                    raise ValueError(f"bad crash fault {f}")
                s = c.at_step
                while s <= total_steps:
                    crashes.append((s, c.down_steps))
                    if not c.every:
                        break
                    s += c.every
            elif kind == "slow":
                sf = SlowFault.model_validate(f)
                if sf.factor <= 0 or sf.to_step < sf.from_step:
                    raise ValueError(f"bad slow fault {f}")
                slow.append(sf)
            else:
                raise ValueError(f"unknown fault type {kind!r} (crash | slow)")
        return cls(sorted(crashes), slow)

    @property
    def has_crashes(self) -> bool:
        return bool(self.crash_steps)

    def speed(self, step: int) -> float:
        m = 1.0
        for s in self.slow:
            if s.from_step <= step <= s.to_step:
                m *= s.factor
        return m

    def discard_through(self, step: int) -> None:
        """Forget crashes scheduled at or before ``step`` (steps the island skipped while down)."""
        self.crash_steps = [c for c in self.crash_steps if c[0] > step]

    def pop_crash(self, step: int) -> int | None:
        """Down time in steps if a crash is due when starting ``step``; consumes it."""
        due = None
        while self.crash_steps and self.crash_steps[0][0] <= step:
            due = self.crash_steps.pop(0)[1]
        return due
