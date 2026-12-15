"""Link models: how long it takes to move ``nbytes`` from one island to another.

A transfer over one link (one hop) takes::

    duration = queue_wait + nbytes / effective_bw + rtt/2 + jitter (+ stall + rtt on a stall)

* ``effective_bw = min(bandwidth, streams * mss / (rtt * sqrt(loss_rate)))``: the Mathis et al.
  (1997) steady-state TCP bound. Loss slows transfers down; it never loses a message, because
  TCP retransmits. With loss_rate 0 the bound is infinite.
* ``jitter`` is an additive, non-negative one-way delay: ``none``, ``normal`` (truncated at 0),
  ``lognormal`` (median, sigma) or ``pareto`` (Lomax: scale * Pareto(alpha), heavy tail).
* ``stall``: with probability ``prob`` per transfer, the connection hangs for ``duration_s``
  and is re-established (one extra RTT), counted as one retry. Stalls are how messages miss
  deadlines in this model.
* Queueing: a link serializes its transfers. A message cannot start before the previous one on
  the same directed link has finished serializing (latency and jitter overlap; bytes do not).

Every directed link has its own RNG seeded by (seed, src, dst), and draws a fixed number of
random numbers per transfer, so adding an island or changing one link never changes the samples
of another. Same seed, same calls -> identical durations.

The topology (``topology.py``) decides which links a message crosses; this module times one hop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict


@dataclass(frozen=True)
class Transfer:
    duration_s: float
    stalled: bool = False
    retries: int = 0
    lost: bool = False  # never set by the virtual model (TCP retransmits); kept for the interface
    serialize_s: float = 0.0  # time the bytes occupied the link(s), for utilization
    hops: int = 1


class JitterParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dist: Literal["none", "normal", "lognormal", "pareto"] = "none"
    mean_ms: float = 0.0  # normal
    std_ms: float = 0.0  # normal
    median_ms: float = 0.0  # lognormal
    sigma: float = 0.5  # lognormal
    scale_ms: float = 0.0  # pareto (Lomax scale)
    alpha: float = 2.5  # pareto shape; alpha <= 2 has infinite variance


class StallParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prob: float = 0.0
    duration_s: float = 40.0


class LinkParams(BaseModel):
    """One directed link. Omitted fields give an ideal link (infinite bandwidth, no latency)."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    bandwidth_gbps: float | None = None  # None = infinite
    rtt_ms: float = 0.0
    jitter: JitterParams = JitterParams()
    loss_rate: float = 0.0
    streams: int = 1  # parallel TCP streams (for the Mathis bound)
    mss_bytes: int = 1460
    stall: StallParams = StallParams()

    @classmethod
    def from_dict(cls, d: dict | None) -> "LinkParams":
        return cls.model_validate(dict(d or {}))

    def effective_bps(self) -> float:
        """Bytes per second after the Mathis loss bound."""
        bw = math.inf if self.bandwidth_gbps is None else self.bandwidth_gbps * 1e9 / 8
        if self.loss_rate > 0:
            if self.rtt_ms <= 0:
                raise ValueError("loss_rate > 0 needs rtt_ms > 0 for the Mathis bound")
            bw = min(bw, self.streams * self.mss_bytes / (self.rtt_ms / 1e3 * math.sqrt(self.loss_rate)))
        return bw

    def mean_jitter_s(self) -> float:
        j = self.jitter
        if j.dist == "normal":
            # mean of max(0, N(mu, s)) -- close enough to mu for mu >> s; exact formula below
            if j.std_ms == 0:
                return max(0.0, j.mean_ms) / 1e3
            z = j.mean_ms / j.std_ms
            pdf = math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
            cdf = 0.5 * (1 + math.erf(z / math.sqrt(2)))
            return (j.mean_ms * cdf + j.std_ms * pdf) / 1e3
        if j.dist == "lognormal":
            return j.median_ms * math.exp(j.sigma**2 / 2) / 1e3
        if j.dist == "pareto":
            return j.scale_ms / (j.alpha - 1) / 1e3 if j.alpha > 1 else math.inf
        return 0.0

    def expected_duration_s(self, nbytes: int) -> float:
        """Mean duration of one isolated transfer (no queueing), stalls included."""
        ser = nbytes / self.effective_bps()
        stall = self.stall.prob * (self.stall.duration_s + self.rtt_ms / 1e3)
        return ser + self.rtt_ms / 2e3 + self.mean_jitter_s() + stall


def sample_jitter_s(j: JitterParams, rng: np.random.Generator) -> float:
    """Draws exactly one normal-or-uniform variate regardless of the distribution chosen."""
    u = rng.standard_normal()
    if j.dist == "none":
        return 0.0
    if j.dist == "normal":
        return max(0.0, j.mean_ms + j.std_ms * u) / 1e3
    if j.dist == "lognormal":
        return j.median_ms * math.exp(j.sigma * u) / 1e3
    # pareto (Lomax) by inversion from the same normal draw: U = Phi(u)
    p = 0.5 * math.erfc(-u / math.sqrt(2))
    p = min(max(p, 1e-12), 1 - 1e-12)
    return j.scale_ms * ((1 - p) ** (-1.0 / j.alpha) - 1.0) / 1e3


@dataclass
class _LinkState:
    params: LinkParams
    rng: np.random.Generator
    free_at: float = 0.0  # when the link finishes serializing its last queued message
    busy_s: float = 0.0  # total serialization time, for utilization
    bytes: int = 0


class LinkModel:
    """Per-pair link parameters, per-link RNG streams and per-link queues.

    ``links`` in the scenario is ``{"default": {...}, "0-1": {...}, ...}``. A pair key applies to
    both directions; ``"0>1"`` applies to one direction only and wins over ``"0-1"``.
    """

    def __init__(self, links: dict, n_islands: int, seed: int):
        known = {"default"} | {f"{s}{sep}{d}" for s in range(n_islands) for d in range(n_islands)
                               for sep in "->" if s != d}
        bad = set(links) - known
        if bad:
            raise ValueError(f"unknown link keys {sorted(bad)} (use 'default', 'i-j' or 'i>j')")
        default = links.get("default")
        self.n = n_islands
        self.state: dict[tuple[int, int], _LinkState] = {}
        for s in range(n_islands):
            for d in range(n_islands):
                if s == d:
                    continue
                cfg = links.get(f"{s}>{d}", links.get(f"{s}-{d}", links.get(f"{d}-{s}", default)))
                rng = np.random.default_rng([seed, 0x11AC, s, d])
                self.state[(s, d)] = _LinkState(LinkParams.from_dict(cfg), rng)

    def params(self, src: int, dst: int) -> LinkParams:
        return self.state[(src, dst)].params

    def sample_hop(self, nbytes: int, src: int, dst: int, now: float) -> Transfer:
        """Send ``nbytes`` over the directed link src->dst, starting no earlier than ``now``.

        Returns the duration from ``now`` until the last byte is available at ``dst``. Mutates
        the link's queue. Draws exactly three random numbers.
        """
        st = self.state[(src, dst)]
        p = st.params
        u_stall = st.rng.random()
        jit = sample_jitter_s(p.jitter, st.rng)
        _ = st.rng.random()  # reserved (keeps the per-transfer draw count fixed if a field is added)
        bw = p.effective_bps()
        ser = 0.0 if math.isinf(bw) else nbytes / bw
        stalled = u_stall < p.stall.prob
        start = max(now, st.free_at)
        occupied = ser + (p.stall.duration_s + p.rtt_ms / 1e3 if stalled else 0.0)
        st.free_at = start + occupied
        st.busy_s += ser
        st.bytes += nbytes
        done = start + occupied + p.rtt_ms / 2e3 + jit
        return Transfer(done - now, stalled, int(stalled), False, ser, 1)

    def sample_transfer(self, nbytes: int, src: int, dst: int, now: float) -> Transfer:
        """Spec interface: a direct one-hop transfer (mesh). Topologies compose ``sample_hop``."""
        return self.sample_hop(nbytes, src, dst, now)

    def utilization(self, sim_time: float) -> dict[str, dict]:
        out = {}
        for (s, d), st in sorted(self.state.items()):
            if st.bytes:
                out[f"{s}>{d}"] = {"bytes": st.bytes, "busy_s": st.busy_s,
                                   "utilization": st.busy_s / sim_time if sim_time > 0 else 0.0}
        return out
