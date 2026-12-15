import math

import pytest

from islandsim.algorithms.diloco import DiLoCo
from islandsim.link import LinkModel
from islandsim.merge import ApplyContext, Delivery, DropLate, Include, SyncWait, TokenWeighted, Wait
from islandsim.timeline import ApplyOp, StepEndOp, build_timeline
from islandsim.topology import Topology


def _d(mid, src, arrival, tokens=100, origin=10, frag=0):
    return Delivery(mid, src, 0, origin, frag, 0 if src == 0 else 1000, tokens, 0.0, arrival)


def _ctx(round_d, local=5.0, now=5.0, expected=(0, 1, 2), other=()):
    return ApplyContext(0, 10, 0, 10, local, now, 3, expected, tuple(round_d), tuple(other))


def test_drop_late_ignores_messages_past_deadline():
    """Required test 5 (drop_late)."""
    pol = DropLate(deadline_s=2.0)
    ds = [_d(0, 0, 5.0), _d(1, 1, 6.5), _d(2, 2, 9.0)]  # island 2 arrives 2 s after the deadline (7.0)
    dec = pol.decide(_ctx(ds))
    assert isinstance(dec, Include)
    assert dec.msg_ids == (0, 1) and dec.weights == pytest.approx((0.5, 0.5))
    assert dec.resume_time == pytest.approx(7.0)  # waited the full deadline for island 2
    # all on time: resume when the last one lands, no waiting for the deadline
    dec = pol.decide(_ctx([_d(0, 0, 5.0), _d(1, 1, 5.5), _d(2, 2, 6.0)]))
    assert dec.msg_ids == (0, 1, 2) and dec.resume_time == pytest.approx(6.0)
    # an expected island has not sent yet and the deadline is in the future: wait for it
    assert pol.decide(_ctx([_d(0, 0, 5.0), _d(1, 1, 5.5)])) == Wait(7.0)
    # ... once the deadline has passed, go without it
    dec = pol.decide(_ctx([_d(0, 0, 5.0), _d(1, 1, 5.5)], now=7.0))
    assert dec.msg_ids == (0, 1) and dec.resume_time == pytest.approx(7.0)


def test_token_weighted_weights_by_tokens():
    """Required test 5 (token_weighted)."""
    pol = TokenWeighted()
    dec = pol.decide(_ctx([_d(0, 0, 5.0, tokens=100), _d(1, 1, 5.2, tokens=300), _d(2, 2, 5.1, tokens=600)]))
    assert dec.msg_ids == (0, 1, 2) and dec.weights == pytest.approx((0.1, 0.3, 0.6))
    assert dec.resume_time == pytest.approx(5.2)
    assert isinstance(pol.decide(_ctx([_d(0, 0, 5.0)])), Wait)  # default deadline: wait for everyone
    late = _d(9, 2, 4.0, tokens=200, origin=5)  # an earlier round's late message, arrived already
    dec = TokenWeighted(include_late=True).decide(
        _ctx([_d(0, 0, 5.0, tokens=100), _d(1, 1, 5.0, tokens=100), _d(2, 2, 5.0, tokens=100)], other=[late]))
    assert dec.msg_ids == (0, 1, 2, 9) and dec.weights == pytest.approx((0.2, 0.2, 0.2, 0.4))


def test_sync_wait_waits_for_everyone():
    assert SyncWait().decide(_ctx([_d(0, 0, 5.0), _d(1, 1, 6.0)])) == Wait(None)
    dec = SyncWait().decide(_ctx([_d(0, 0, 5.0), _d(1, 1, 6.0), _d(2, 2, 8.0)]))
    assert dec.resume_time == 8.0 and dec.weights == pytest.approx((1 / 3,) * 3)


def _straggler(policy, steps=40):
    algo = DiLoCo(3, H=5)
    links = {"default": {"bandwidth_gbps": 1, "rtt_ms": 10}}
    return build_timeline(3, steps, [1.0, 1.0, 3.0], algo.schedule, lambda f: 1000, [100] * 3,
                          Topology("mesh", 3, LinkModel(links, 3, 0)), policy)


def test_drop_late_timeline_does_not_wait_for_straggler():
    sync = _straggler(SyncWait())
    drop = _straggler(DropLate(deadline_s=0.5))
    assert max(sync.end_time[:2]) > 100  # fast islands dragged to the straggler's pace
    assert max(drop.end_time[:2]) < 46  # fast islands wait at most the deadline per round
    fast_applies = [op for op in drop.ops if isinstance(op, ApplyOp) and op.island == 0]
    assert all(2 not in [s for _, s, _ in op.msgs] for op in fast_applies)  # straggler always late
    recs = drop.delivery_records()
    late = [r for r in recs if r["src"] == 2 and r["dst"] in (0, 1)]
    assert late and all(r["dropped"] and r["drop_reason"] == "late" for r in late)
    # the straggler still hears from the fast islands; their messages are stale by then
    st_applies = [op for op in drop.ops if isinstance(op, ApplyOp) and op.island == 2]
    assert all(len(op.msgs) == 3 for op in st_applies)


def test_infinite_deadline_equals_sync_wait():
    a, b = _straggler(SyncWait()), _straggler(DropLate(deadline_s=math.inf))
    ea = [(op.island, op.step, op.t_resume) for op in a.ops if isinstance(op, StepEndOp)]
    eb = [(op.island, op.step, op.t_resume) for op in b.ops if isinstance(op, StepEndOp)]
    assert ea == eb


def test_run_ends_when_eval_island_finishes():
    drop = _straggler(DropLate(deadline_s=0.5))
    assert drop.t_stop is not None and drop.stopped == [2]
    assert max(drop.end_time) == pytest.approx(drop.t_stop) and drop.t_stop < 46
    steps2 = max(k for _, k in drop.step_ends[2])
    assert 10 <= steps2 < 20  # the straggler got through about a third of its steps
    assert drop.tokens_by_time[-1][1] < 3 * 40 * 100
    sync = _straggler(SyncWait())
    assert sync.stopped == [] and sync.tokens_by_time[-1][1] == 3 * 40 * 100
