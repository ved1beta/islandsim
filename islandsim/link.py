"""Link models: how long it takes to move ``nbytes`` from one island to another.

M2 implements the deterministic part (bandwidth + RTT, or an ideal link). Jitter
distributions, the Mathis loss bound, stalls and retries are added in M3 behind the same
``sample_transfer`` signature.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Transfer:
    duration_s: float
    stalled: bool = False
    retries: int = 0


@dataclass(frozen=True)
class LinkParams:
    bandwidth_gbps: float | None = None  # None = infinite
    rtt_ms: float = 0.0

    @classmethod
    def from_dict(cls, d: dict | None) -> "LinkParams":
        d = dict(d or {})
        unknown = set(d) - {"bandwidth_gbps", "rtt_ms"}
        if unknown:
            raise NotImplementedError(f"link fields {sorted(unknown)} arrive in M3")
        return cls(**d)


class LinkModel:
    """Per-pair link parameters plus one seeded RNG stream per directed link.

    ``links`` in the scenario is ``{"default": {...}, "0-1": {...}, ...}``; a pair key applies to
    both directions. Each directed link gets its own RNG seeded by (seed, src, dst), so adding an
    island never changes the samples of existing links.
    """

    def __init__(self, links: dict, n_islands: int, seed: int):
        default = LinkParams.from_dict(links.get("default"))
        self.params: dict[tuple[int, int], LinkParams] = {}
        for s in range(n_islands):
            for d in range(n_islands):
                if s != d:
                    key = links.get(f"{s}-{d}", links.get(f"{d}-{s}"))
                    self.params[(s, d)] = LinkParams.from_dict(key) if key is not None else default
        self.rng = {k: np.random.default_rng([seed, 0x11AC, k[0], k[1]]) for k in self.params}

    def sample_transfer(self, nbytes: int, src: int, dst: int, now: float) -> Transfer:
        p = self.params[(src, dst)]
        bw = float("inf") if p.bandwidth_gbps is None else p.bandwidth_gbps * 1e9 / 8
        return Transfer(duration_s=nbytes / bw + p.rtt_ms / 2000.0)
