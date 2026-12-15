import pytest

from islandsim.algorithms.diloco import DiLoCo
from islandsim.link import LinkModel
from islandsim.topology import Topology
from islandsim.merge import SyncWait
from islandsim.timeline import ApplyOp, SendOp, StepEndOp, StepOp, build_timeline


def _tl(n=3, steps=20, H=5, times=None, links=None, nbytes=1_000_000, seed=0):
    algo = DiLoCo(n, H=H)
    return build_timeline(n, steps, times or [1.0] * n, algo.schedule, lambda f: nbytes, [100] * n,
                          Topology("mesh", n, LinkModel(links or {}, n, seed)), SyncWait())


def test_deterministic():
    """Required test 1 (deterministic link model part; jitter arrives in M3)."""
    a = _tl(links={"default": {"bandwidth_gbps": 1, "rtt_ms": 50}})
    b = _tl(links={"default": {"bandwidth_gbps": 1, "rtt_ms": 50}})
    assert a.ops == b.ops and a.deliveries == b.deliveries


def test_every_message_sent_before_consumed():
    tl = _tl(times=[1.0, 1.7, 0.6])
    sent = set()
    for op in tl.ops:
        if isinstance(op, SendOp):
            sent.add(op.msg_id)
        if isinstance(op, ApplyOp):
            assert all(m in sent or src == op.island for m, src, _ in op.msgs)


def test_ideal_links_no_blocking():
    tl = _tl()
    assert all(op.blocked_s == 0 for op in tl.ops if isinstance(op, StepEndOp))
    assert tl.end_time[0] == pytest.approx(20.0)


def test_sync_wait_blocks_for_transfer():
    """Required test 5 (sync_wait part): the clock waits for the slowest message."""
    # 1e6 bytes over 0.008 Gbps = 1 s, plus 100 ms RTT/2 -> each sync blocks 1.05 s
    tl = _tl(steps=10, H=5, links={"default": {"bandwidth_gbps": 0.008, "rtt_ms": 100}})
    syncs = [op for op in tl.ops if isinstance(op, StepEndOp) and op.island == 0 and op.step % 5 == 0]
    assert [round(o.blocked_s, 6) for o in syncs] == [1.05, 1.05]
    assert tl.end_time[0] == pytest.approx(10 + 2 * 1.05)


def test_straggler_makes_others_wait():
    tl = _tl(n=3, steps=10, H=5, times=[1.0, 1.0, 2.5])
    waits = [op.blocked_s for op in tl.ops if isinstance(op, StepEndOp) and op.island == 0 and op.step == 5]
    assert waits == [pytest.approx(7.5)]  # island 2 reaches step 5 at 12.5 s, island 0 at 5 s
    # every island applies each round with all three contributions, equal weights
    for op in tl.ops:
        if isinstance(op, ApplyOp):
            assert sorted(s for _, s, _ in op.msgs) == [0, 1, 2]
            assert op.weights == pytest.approx((1 / 3,) * 3)


def test_ops_per_island_are_in_step_order():
    tl = _tl(times=[1.0, 1.3, 0.7])
    for i in range(3):
        steps = [op.step for op in tl.ops if isinstance(op, StepOp) and op.island == i]
        assert steps == list(range(1, 21))
