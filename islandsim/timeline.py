"""Phase A: build the full, deterministic event timeline of a run without touching tensors.

A discrete-event simulation over islands. Each island finishes inner steps at
``step_time / speed`` intervals, sends messages according to the algorithm's schedule,
and at apply points asks the merge policy whether to apply now or wait. Transfer times come
from the link model. Every decision depends only on (scenario, seed), so every rank computes
the same timeline. The output is a single ordered op list in which every message is sent
before it is consumed: the executor (Phase B) replays it.
"""

from __future__ import annotations

import heapq
import itertools
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable

from islandsim.algorithms.base import SendSpec
from islandsim.link import LinkModel
from islandsim.merge.base import ApplyContext, Delivery, Include, MergePolicy, Wait


@dataclass(frozen=True)
class StepOp:
    island: int
    step: int  # 1-based optimizer step just completed
    t_start: float
    t_end: float


@dataclass(frozen=True)
class SendOp:
    island: int
    msg_id: int
    fragment: int
    origin_step: int
    dsts: tuple[int, ...]  # other islands only
    nbytes: int


@dataclass(frozen=True)
class ApplyOp:
    island: int
    apply_step: int
    fragment: int
    origin_step: int
    msgs: tuple[tuple[int, int, int], ...]  # (msg_id, src, origin_step) in combine order
    weights: tuple[float, ...]
    t_ready: float  # when the island reached the apply point
    t_resume: float  # when the merged result is available (>= t_ready)


@dataclass(frozen=True)
class StepEndOp:
    """Island finished step ``step`` and all its applies; next step starts at ``t_resume``."""

    island: int
    step: int
    t_resume: float
    blocked_s: float  # time spent blocked on communication after this step


Op = StepOp | SendOp | ApplyOp | StepEndOp


@dataclass
class Timeline:
    ops: list[Op]
    deliveries: list[Delivery]
    step_end_times: list[list[float]]  # [island][k-1] = end time of step k (excl. blocking)
    resume_times: list[list[float]]  # [island][k-1] = time step k+1 starts
    consumed: dict[tuple[int, int], int] = field(default_factory=dict)  # (msg_id, dst) -> apply_step

    def ops_for(self, islands: set[int]) -> list[Op]:
        return [op for op in self.ops if op.island in islands]

    def arrival_step(self, d: Delivery) -> int:
        """Number of steps the receiver had completed when the message arrived."""
        return bisect_left(self.step_end_times[d.dst], d.arrival_time + 1e-12)

    def delivery_records(self) -> list[dict]:
        out = []
        for d in self.deliveries:
            if d.src == d.dst:
                continue
            c = self.consumed.get((d.msg_id, d.dst))
            out.append({"msg_id": d.msg_id, "src": d.src, "dst": d.dst, "fragment": d.fragment,
                        "origin_step": d.origin_step, "nbytes": d.nbytes, "send_time_s": d.send_time,
                        "arrival_time_s": d.arrival_time, "transfer_s": d.arrival_time - d.send_time,
                        "arrival_step": self.arrival_step(d), "consumed_step": c,
                        "staleness": None if c is None else c - d.origin_step, "dropped": c is None,
                        "stalled": d.stalled, "retries": d.retries})
        return out


def build_timeline(
    n_islands: int,
    total_steps: int,
    step_times: list[float],
    schedule: Callable[[int, int], list[SendSpec]],
    nbytes: Callable[[int], int],
    tokens_per_step: list[int],
    link: LinkModel,
    policy: MergePolicy,
) -> Timeline:
    ops: list[Op] = []
    deliveries: list[Delivery] = []
    inbox: list[list[Delivery]] = [[] for _ in range(n_islands)]  # unconsumed, per receiver
    consumed: dict[tuple[int, int], int] = {}
    step_end = [[] for _ in range(n_islands)]
    resume = [[] for _ in range(n_islands)]
    pending: list[list[tuple[int, int, int]]] = [[] for _ in range(n_islands)]  # (apply_step, frag, origin)
    last_send_step: dict[tuple[int, int], int] = defaultdict(int)  # (island, frag) -> step of previous send
    parked: dict[int, tuple[int, float, float]] = {}  # island -> (step, t_step_end, t_cursor)
    msg_ids, seq = itertools.count(), itertools.count()
    heap: list[tuple[float, int, str, int, int]] = []  # (time, seq, kind, island, step)

    for i in range(n_islands):
        heapq.heappush(heap, (step_times[i], next(seq), "step", i, 1))

    def run_applies(i: int, k: int, t_end: float, t_cursor: float, now: float) -> None:
        """Process island i's apply points after step k; park it if the policy says wait."""
        while True:
            due = [p for p in pending[i] if p[0] == k]
            if not due:
                break
            apply_step, frag, origin = due[0]
            round_d = tuple(d for d in inbox[i] if d.origin_step == origin and d.fragment == frag)
            other = tuple(d for d in inbox[i] if not (d.origin_step == origin and d.fragment == frag))
            ctx = ApplyContext(i, apply_step, frag, origin, t_cursor, now, n_islands,
                               tuple(range(n_islands)), round_d, other)
            dec = policy.decide(ctx)
            if isinstance(dec, Wait):
                parked[i] = (k, t_end, t_cursor)
                if dec.until is not None:
                    heapq.heappush(heap, (max(dec.until, now), next(seq), "wake", i, k))
                return
            assert isinstance(dec, Include) and dec.resume_time >= t_cursor - 1e-12
            by_id = {d.msg_id: d for d in inbox[i]}
            chosen = [by_id[m] for m in dec.msg_ids]
            ops.append(ApplyOp(i, apply_step, frag, origin, tuple((d.msg_id, d.src, d.origin_step) for d in chosen),
                               dec.weights, t_cursor, dec.resume_time))
            for d in chosen:
                consumed[(d.msg_id, i)] = apply_step
            # A round is closed once applied: its other deliveries stay in the inbox (late arrivals
            # for staleness-aware policies); sync policies never look at them.
            ids = set(dec.msg_ids)
            inbox[i] = [d for d in inbox[i] if d.msg_id not in ids]
            pending[i].remove(due[0])
            t_cursor = dec.resume_time
        parked.pop(i, None)
        resume[i].append(t_cursor)
        ops.append(StepEndOp(i, k, t_cursor, t_cursor - t_end))
        if k < total_steps:
            heapq.heappush(heap, (t_cursor + step_times[i], next(seq), "step", i, k + 1))

    while heap:
        now, _, kind, i, k = heapq.heappop(heap)
        if kind == "step":
            ops.append(StepOp(i, k, now - step_times[i], now))
            step_end[i].append(now)
            for spec in schedule(i, k):
                mid = next(msg_ids)
                nb = nbytes(spec.fragment)
                tokens = (k - last_send_step[(i, spec.fragment)]) * tokens_per_step[i]
                last_send_step[(i, spec.fragment)] = k
                dsts = tuple(j for j in range(n_islands) if j != i)
                ops.append(SendOp(i, mid, spec.fragment, k, dsts, nb))
                for j in range(n_islands):
                    if j == i:
                        d = Delivery(mid, i, i, k, spec.fragment, 0, tokens, now, now)
                    else:
                        tr = link.sample_transfer(nb, i, j, now)
                        d = Delivery(mid, i, j, k, spec.fragment, nb, tokens, now, now + tr.duration_s,
                                     tr.stalled, tr.retries)
                    deliveries.append(d)
                    inbox[j].append(d)
                    if j != i and j in parked:  # new information: let the parked island re-check
                        heapq.heappush(heap, (now, next(seq), "recheck", j, parked[j][0]))
                # Each island registers the apply point of the rounds it sends itself. Schedules are
                # step-based and shared, so every island registers the same rounds.
                if k + spec.tau <= total_steps:
                    pending[i].append((k + spec.tau, spec.fragment, k))
            run_applies(i, k, now, now, now)
        else:  # recheck / wake
            if i not in parked or parked[i][0] != k:
                continue
            _, t_end, t_cursor = parked[i]
            run_applies(i, k, t_end, t_cursor, now)

    if parked:
        raise RuntimeError(f"timeline deadlock: islands {sorted(parked)} still waiting")
    return Timeline(ops, deliveries, step_end, resume, consumed)
