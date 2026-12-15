"""Merge policies: which pseudo-gradients an island applies at an apply point, when, and how.

Split in two, so the timeline can be computed without tensors:

* ``decide`` (tensor-free) sees delivery metadata and returns either an ``Include`` decision
  (which messages, with what weights, and the sim time the island can resume) or ``Wait``.
* ``combine`` (tensors) aggregates the decoded pseudo-gradients. The default is the weighted
  sum in the fixed (src, origin_step) order of the decision.

Deviation from the spec: ``combine`` returns the aggregated pseudo-gradient, not new global
params, because the outer optimizer (e.g. Nesterov) belongs to the outer algorithm.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Delivery:
    """One message as seen by one receiver."""

    msg_id: int
    src: int
    dst: int
    origin_step: int
    fragment: int
    nbytes: int  # bytes on the wire (0 for self-delivery)
    tokens: int  # tokens the sender processed since its previous send of this fragment
    send_time: float
    arrival_time: float
    stalled: bool = False
    retries: int = 0


@dataclass(frozen=True)
class ApplyContext:
    island: int
    apply_step: int  # receiver step after which the apply happens
    fragment: int
    origin_step: int  # the round being applied
    local_time: float  # receiver's sim time when it reached the apply point
    now: float  # current sim time: every send with send_time <= now is known
    n_islands: int
    expected_srcs: tuple[int, ...]  # islands expected to contribute to this round
    round_deliveries: tuple[Delivery, ...]  # known deliveries of this (origin, fragment) to this island
    other_pending: tuple[Delivery, ...]  # unconsumed deliveries from other rounds (late arrivals)


@dataclass(frozen=True)
class Include:
    msg_ids: tuple[int, ...]
    weights: tuple[float, ...]
    resume_time: float


@dataclass(frozen=True)
class Wait:
    until: float | None = None  # wake at this sim time; None = re-check when new messages appear


class MergePolicy(ABC):
    name = "base"
    #: True if the policy always waits for every expected island (no deadline). Then every island
    #: runs to total_steps; otherwise the run ends when the eval island finishes and islands still
    #: behind are cut off there.
    waits_for_all = True
    #: True if the policy may apply messages of earlier rounds (so late messages are not dropped early).
    uses_late = False

    @abstractmethod
    def decide(self, ctx: ApplyContext) -> Include | Wait: ...

    def combine(self, deltas: list[torch.Tensor], weights: tuple[float, ...]) -> torch.Tensor:
        out = deltas[0] * weights[0]
        for d, w in zip(deltas[1:], weights[1:]):
            out.add_(d, alpha=w)
        return out
