"""Phase A: build the full, deterministic event timeline of a run without touching tensors.

A discrete-event simulation over islands. Each island finishes inner steps at
``step_time / (speed * slow_factor)`` intervals, sends messages according to the algorithm's
schedule (to every *active* island, through the topology), and at apply points asks the merge
policy whether to apply now or wait. Crashes take an island down; on rejoin it copies a donor's
state over the donor->joiner link. Every decision depends only on (scenario, seed), so every
rank computes the same timeline. The output is one ordered op list in which every message is
sent before it is consumed or dropped: the executor (Phase B) replays it.
"""

from __future__ import annotations

import heapq
import itertools
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable

from islandsim.algorithms.base import SendSpec
from islandsim.faults import FaultPlan
from islandsim.merge.base import ApplyContext, Delivery, Include, MergePolicy, Wait
from islandsim.topology import Topology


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
    dsts: tuple[int, ...]  # other active islands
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


@dataclass(frozen=True)
class DropOp:
    """``island`` will never apply message ``msg_id`` (late, or it crashed): receive and discard."""

    island: int
    msg_id: int
    src: int


@dataclass(frozen=True)
class CrashOp:
    island: int
    step: int  # the step it was about to start
    t: float
    lost_steps: int  # steps trained since its last send, now wasted


@dataclass(frozen=True)
class JoinOp:
    """``island`` copies ``donor``'s state (as of donor's end of ``step``) and resumes at ``step``+1."""

    island: int
    donor: int
    step: int
    msg_id: int
    nbytes: int
    t_up: float  # back up, looking for a donor
    t_join: float  # state received; next step starts here
    t_crash: float


Op = StepOp | SendOp | ApplyOp | StepEndOp | DropOp | CrashOp | JoinOp


@dataclass
class Timeline:
    ops: list[Op]
    deliveries: list[Delivery]
    step_ends: list[list[tuple[float, int]]]  # [island] -> (t_end, step), ascending
    end_time: list[float]  # when each island finished (or went quiet)
    blocked_s: list[float]
    down_s: list[float]
    consumed: dict[tuple[int, int], int] = field(default_factory=dict)  # (msg_id, dst) -> apply_step
    dropped: dict[tuple[int, int], str] = field(default_factory=dict)  # (msg_id, dst) -> reason
    tokens_by_time: list[tuple[float, int]] = field(default_factory=list)  # cumulative, all islands
    consumed_time: dict[tuple[int, int], float] = field(default_factory=dict)  # (msg_id, dst) -> sim time applied
    t_stop: float | None = None  # when the eval island finished; islands still running stop here
    stopped: list[int] = field(default_factory=list)  # islands cut off at t_stop before their last step

    def ops_for(self, islands: set[int]) -> list[Op]:
        return [op for op in self.ops
                if op.island in islands or (isinstance(op, JoinOp) and op.donor in islands)]

    def arrival_step(self, d: Delivery) -> int:
        """The receiver's step count when the message arrived."""
        se = self.step_ends[d.dst]
        idx = bisect_right([t for t, _ in se], d.arrival_time + 1e-12)
        return se[idx - 1][1] if idx else 0

    def tokens_at(self, t: float) -> int:
        idx = bisect_right([x for x, _ in self.tokens_by_time], t + 1e-12)
        return self.tokens_by_time[idx - 1][1] if idx else 0

    def delivery_records(self) -> list[dict]:
        out = []
        for d in self.deliveries:
            if d.src == d.dst:
                continue
            c = self.consumed.get((d.msg_id, d.dst))
            ct = self.consumed_time.get((d.msg_id, d.dst))
            out.append({"msg_id": d.msg_id, "src": d.src, "dst": d.dst, "fragment": d.fragment,
                        "origin_step": d.origin_step, "nbytes": d.nbytes, "tokens": d.tokens,
                        "send_time_s": d.send_time, "arrival_time_s": d.arrival_time,
                        "transfer_s": d.arrival_time - d.send_time, "arrival_step": self.arrival_step(d),
                        "consumed_step": c, "staleness": None if c is None else c - d.origin_step,
                        "staleness_s": None if ct is None else ct - d.send_time,
                        "dropped": c is None, "drop_reason": self.dropped.get((d.msg_id, d.dst)),
                        "stalled": d.stalled, "retries": d.retries})
        return out


def build_timeline(
    n_islands: int,
    total_steps: int,
    step_times: list[float],
    schedule: Callable[[int, int], list[SendSpec]],
    nbytes: Callable[[int], int],
    tokens_per_step: list[int],
    topo: Topology,
    policy: MergePolicy,
    faults: list[FaultPlan] | None = None,
    state_nbytes: int = 0,
    stop_island: int | None = 0,
) -> Timeline:
    """Simulate the run. It ends when ``stop_island`` (the eval island) has done ``total_steps``:
    islands still behind (e.g. a straggler under drop_late) stop there. ``None``: run every island
    to ``total_steps``."""
    n = n_islands
    faults = faults or [FaultPlan([], []) for _ in range(n)]
    ops: list[Op] = []
    deliveries: list[Delivery] = []
    inbox: list[list[Delivery]] = [[] for _ in range(n)]  # unconsumed, per receiver
    consumed: dict[tuple[int, int], int] = {}
    consumed_t: dict[tuple[int, int], float] = {}
    t_stop: list[float] = []
    dropped: dict[tuple[int, int], str] = {}
    step_ends: list[list[tuple[float, int]]] = [[] for _ in range(n)]
    end_time = [0.0] * n
    blocked = [0.0] * n
    down = [0.0] * n
    pending: list[list[tuple[int, int, int]]] = [[] for _ in range(n)]  # (apply_step, frag, origin)
    closed: set[tuple[int, int, int]] = set()  # (island, frag, origin) rounds already applied
    sent: dict[tuple[int, int, int], tuple[int, ...]] = {}  # (src, frag, origin) -> dsts
    last_send_step: dict[tuple[int, int], int] = defaultdict(int)  # (island, frag) -> step of last send
    last_origin = [0] * n  # latest origin step each island has sent
    status = ["active"] * n  # active | down | joining | done
    join_step = [0] * n
    cur_step = [0] * n  # steps completed
    crash_info: dict[int, tuple[float, int]] = {}  # island -> (t_crash, step)
    joining: dict[int, float] = {}  # island -> t_up
    parked: dict[int, tuple[int, float, float]] = {}  # island -> (step, t_step_end, t_cursor)
    token_events: list[tuple[float, int]] = []
    msg_ids, seq = itertools.count(), itertools.count()
    heap: list[tuple[float, int, str, int, int]] = []  # (time, seq, kind, island, step)
    drop_late_eagerly = not policy.uses_late

    def dur(i: int, k: int) -> float:
        return step_times[i] / faults[i].speed(k)

    def recheck_parked(now: float, skip: int = -1) -> None:
        for j, (kj, _, _) in list(parked.items()):
            if j != skip:
                heapq.heappush(heap, (now, next(seq), "recheck", j, kj))

    def drop(d: Delivery, reason: str) -> None:
        dropped[(d.msg_id, d.dst)] = reason
        ops.append(DropOp(d.dst, d.msg_id, d.src))

    def expected(i: int, frag: int, origin: int) -> tuple[int, ...]:
        out = []
        for j in range(n):
            dsts = sent.get((j, frag, origin))
            if j == i or (dsts is not None and i in dsts):
                out.append(j)
            elif dsts is None and status[j] == "active" and join_step[j] < origin and cur_step[j] < origin:
                out.append(j)  # will send this round later
        return tuple(out)

    def schedule_next(i: int, k: int, t: float) -> None:
        """Island i finished step k at time t (after applies): crash, finish or start step k+1."""
        if k >= total_steps:
            status[i] = "done"
            end_time[i] = t
            if i == stop_island and not t_stop:
                t_stop.append(t)
            return
        d = faults[i].pop_crash(k + 1)
        if d is not None:
            heapq.heappush(heap, (t, next(seq), "crash", i, k + 1))
            crash_info[i] = (t, d)
            return
        heapq.heappush(heap, (t + dur(i, k + 1), next(seq), "step", i, k + 1))

    def try_donate(j: int, k: int, t: float) -> None:
        """Island j is at a clean point (end of step k, nothing in flight): serve joiners."""
        if status[j] != "active" or pending[j]:
            return
        if policy.waits_for_all and k < max([last_origin[a] for a in range(n) if status[a] == "active"], default=0):
            # Another island already sent a later round without the joiner; joining before it would
            # make the global copies diverge. Wait for a donor that has caught up.
            return
        for i, t_up in sorted(joining.items()):
            if t_up > t:
                continue
            mid = next(msg_ids)
            tr = topo.link.sample_hop(state_nbytes, j, i, t)  # point-to-point, whatever the topology
            t_join = t + tr.duration_s
            t_crash = crash_info.pop(i)[0]
            ops.append(JoinOp(i, j, k, mid, state_nbytes, t_up, t_join, t_crash))
            del joining[i]
            status[i] = "active"
            join_step[i] = cur_step[i] = k
            faults[i].discard_through(k)
            for f in [f for (isl, f) in last_send_step if isl == i]:
                last_send_step[(i, f)] = k
            schedule_next(i, k, t_join)

    def run_applies(i: int, k: int, t_end: float, t_cursor: float, now: float) -> None:
        """Process island i's apply points after step k; park it if the policy says wait."""
        while True:
            due = [p for p in pending[i] if p[0] == k]
            if not due:
                break
            apply_step, frag, origin = due[0]
            round_d = tuple(d for d in inbox[i] if d.origin_step == origin and d.fragment == frag)
            other = tuple(d for d in inbox[i] if not (d.origin_step == origin and d.fragment == frag))
            ctx = ApplyContext(i, apply_step, frag, origin, t_cursor, now, n, expected(i, frag, origin),
                               round_d, other)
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
                consumed_t[(d.msg_id, i)] = dec.resume_time
            ids = set(dec.msg_ids)
            inbox[i] = [d for d in inbox[i] if d.msg_id not in ids]
            closed.add((i, frag, origin))
            if drop_late_eagerly:  # the rest of this round can never be applied
                for d in [d for d in inbox[i] if d.fragment == frag and d.origin_step == origin]:
                    drop(d, "late")
                inbox[i] = [d for d in inbox[i] if not (d.fragment == frag and d.origin_step == origin)]
            pending[i].remove(due[0])
            t_cursor = dec.resume_time
        parked.pop(i, None)
        blocked[i] += t_cursor - t_end
        ops.append(StepEndOp(i, k, t_cursor, t_cursor - t_end))
        end_time[i] = t_cursor
        try_donate(i, k, t_cursor)
        schedule_next(i, k, t_cursor)

    for i in range(n):
        schedule_next(i, 0, 0.0)

    stopped: list[int] = []
    down_until: dict[int, float] = {}

    def stop(i: int) -> None:
        """Island i is cut off at t_stop (its pending step / wait / downtime never finishes)."""
        if i in parked:
            _, t_end, _ = parked.pop(i)
            blocked[i] += t_stop[0] - t_end
        elif status[i] == "down":
            down[i] -= max(0.0, down_until[i] - t_stop[0])  # it was down only until the stop
        if status[i] != "done":
            stopped.append(i)
        status[i] = "done"
        end_time[i] = t_stop[0]
        joining.pop(i, None)

    while heap:
        now, _, kind, i, k = heapq.heappop(heap)
        if t_stop and now > t_stop[0] + 1e-12:
            if status[i] != "done":
                stop(i)
            continue
        if kind == "step":
            if status[i] != "active":
                continue
            ops.append(StepOp(i, k, now - dur(i, k), now))
            step_ends[i].append((now, k))
            cur_step[i] = k
            token_events.append((now, tokens_per_step[i]))
            for spec in schedule(i, k):
                if k + spec.tau > total_steps:  # would be applied after training ends: don't send
                    continue
                mid = next(msg_ids)
                nb = nbytes(spec.fragment)
                tokens = (k - max(last_send_step[(i, spec.fragment)], join_step[i])) * tokens_per_step[i]
                last_origin[i] = max(last_origin[i], k)
                last_send_step[(i, spec.fragment)] = k
                dsts = tuple(j for j in range(n) if j != i and status[j] == "active")
                sent[(i, spec.fragment, k)] = dsts
                ops.append(SendOp(i, mid, spec.fragment, k, dsts, nb))
                trs = topo.multicast(nb, i, dsts, now)
                for j in (i,) + dsts:
                    if j == i:
                        d = Delivery(mid, i, i, k, spec.fragment, 0, tokens, now, now)
                    else:
                        tr = trs[j]
                        d = Delivery(mid, i, j, k, spec.fragment, nb, tokens, now, now + tr.duration_s,
                                     tr.stalled, tr.retries)
                    deliveries.append(d)
                    if j != i and drop_late_eagerly and (j, spec.fragment, k) in closed:
                        drop(d, "late")
                        continue
                    inbox[j].append(d)
                pending[i].append((k + spec.tau, spec.fragment, k))
                recheck_parked(now, skip=i)
            run_applies(i, k, now, now, now)
        elif kind == "crash":
            lost = k - 1 - max([s for (isl, _), s in last_send_step.items() if isl == i] + [join_step[i]])
            ops.append(CrashOp(i, k, now, max(0, lost)))
            status[i] = "down"
            for d in inbox[i]:
                if d.src != i:
                    drop(d, "crashed")
            inbox[i] = []
            pending[i] = []
            closed.difference_update({c for c in closed if c[0] == i})
            t_c, down_steps = crash_info[i]
            crash_info[i] = (t_c, k)
            t_up = now + down_steps * step_times[i]
            down[i] += t_up - now
            down_until[i] = t_up
            heapq.heappush(heap, (t_up, next(seq), "up", i, k))
            recheck_parked(now)
        elif kind == "up":
            status[i] = "joining"
            joining[i] = now
            end_time[i] = now
        else:  # recheck / wake
            if i not in parked or parked[i][0] != k:
                continue
            _, t_end, t_cursor = parked[i]
            run_applies(i, k, t_end, t_cursor, now)

    if t_stop:
        for i in list(parked) + [j for j in range(n) if status[j] in ("down", "joining")]:
            stop(i)
    if joining:
        import warnings

        warnings.warn(f"islands {sorted(joining)} never rejoined: no donor reached a clean point "
                      "(e.g. streaming with num_fragments * tau >= H keeps a round always in flight)")
    if parked:
        raise RuntimeError(f"timeline deadlock: islands {sorted(parked)} still waiting")
    # Deliveries nobody will ever apply (e.g. to an island that finished): drop at the end.
    for d in deliveries:
        if d.src != d.dst and (d.msg_id, d.dst) not in consumed and (d.msg_id, d.dst) not in dropped:
            drop(d, "unconsumed")
    token_events.sort()
    cum, acc = [], 0
    for t, tk in token_events:
        acc += tk
        cum.append((t, acc))
    return Timeline(ops, deliveries, step_ends, end_time, blocked, down, consumed, dropped, cum, consumed_t,
                    t_stop[0] if t_stop else None, sorted(set(stopped)))
