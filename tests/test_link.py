import math

import numpy as np
import pytest

from islandsim.algorithms.diloco import DiLoCo
from islandsim.link import LinkModel, LinkParams
from islandsim.merge import SyncWait
from islandsim.timeline import build_timeline
from islandsim.topology import Topology

ROUGH = {"default": {"bandwidth_gbps": 1, "rtt_ms": 80, "loss_rate": 1e-4, "streams": 4,
                     "jitter": {"dist": "pareto", "scale_ms": 5, "alpha": 1.5},
                     "stall": {"prob": 0.2, "duration_s": 3}}}


def _tl(links, seed=0, n=3, steps=40, times=(1.0, 1.3, 0.8)):
    algo = DiLoCo(n, H=5)
    return build_timeline(n, steps, list(times), algo.schedule, lambda f: 2_000_000, [100] * n,
                          Topology("mesh", n, LinkModel(links, n, seed)), SyncWait())


def test_link_model_determinism():
    """Required test 1: same seed -> identical sampled durations and arrival steps."""
    a, b = _tl(ROUGH), _tl(ROUGH)
    assert a.ops == b.ops and a.deliveries == b.deliveries
    assert [a.arrival_step(d) for d in a.deliveries] == [b.arrival_step(d) for d in b.deliveries]
    assert any(d.stalled for d in a.deliveries)  # the scenario actually exercises stalls
    c = _tl(ROUGH, seed=1)
    assert [d.arrival_time for d in c.deliveries] != [d.arrival_time for d in a.deliveries]


def test_links_have_independent_streams():
    """Adding an island must not change the samples of existing links."""
    links = {"default": {"rtt_ms": 50, "jitter": {"dist": "lognormal", "median_ms": 10, "sigma": 1.0}}}
    a, b = LinkModel(links, 2, 7), LinkModel(links, 5, 7)
    xa = [a.sample_hop(1000, 0, 1, t * 10.0).duration_s for t in range(50)]
    xb = [b.sample_hop(1000, 0, 1, t * 10.0).duration_s for t in range(50)]
    assert xa == xb


@pytest.mark.parametrize("jitter", [
    {"dist": "normal", "mean_ms": 20, "std_ms": 5},
    {"dist": "lognormal", "median_ms": 10, "sigma": 0.8},
    {"dist": "pareto", "scale_ms": 10, "alpha": 3.0},
])
def test_jitter_means(jitter):
    lm = LinkModel({"default": {"jitter": jitter}}, 2, 0)
    xs = np.array([lm.sample_hop(0, 0, 1, t * 1e3).duration_s for t in range(40_000)])
    assert (xs >= 0).all()
    assert xs.mean() == pytest.approx(lm.params(0, 1).mean_jitter_s(), rel=0.05)


def test_mathis_bound():
    p = LinkParams.from_dict({"bandwidth_gbps": 10, "rtt_ms": 100, "loss_rate": 1e-4, "streams": 2})
    assert p.effective_bps() == pytest.approx(2 * 1460 / (0.1 * 0.01))  # 2.92 MB/s << 1.25 GB/s
    assert LinkParams.from_dict({"bandwidth_gbps": 1}).effective_bps() == pytest.approx(1.25e8)
    assert math.isinf(LinkParams.from_dict({}).effective_bps())


def test_queueing_and_stall():
    lm = LinkModel({"default": {"bandwidth_gbps": 0.008, "rtt_ms": 100}}, 2, 0)  # 1 MB/s
    a = lm.sample_hop(1_000_000, 0, 1, 0.0)
    b = lm.sample_hop(1_000_000, 0, 1, 0.0)  # queued behind a: starts at 1 s
    assert a.duration_s == pytest.approx(1.05) and b.duration_s == pytest.approx(2.05)
    c = lm.sample_hop(1_000_000, 1, 0, 0.0)  # the reverse direction is a separate queue
    assert c.duration_s == pytest.approx(1.05)
    st = LinkModel({"default": {"bandwidth_gbps": 0.008, "rtt_ms": 100, "stall": {"prob": 1.0, "duration_s": 5}}},
                   2, 0).sample_hop(1_000_000, 0, 1, 0.0)
    assert st.stalled and st.retries == 1 and st.duration_s == pytest.approx(1 + 5 + 0.1 + 0.05)


def test_bad_link_config_rejected():
    with pytest.raises(ValueError):
        LinkModel({"0-7": {}}, 2, 0)
    with pytest.raises(Exception):
        LinkModel({"default": {"bandwith_gbps": 1}}, 2, 0)


def test_topology_paths():
    lm = LinkModel({}, 4, 0)
    assert Topology("mesh", 4, lm).hops(100, 1, 3) == [(1, 3, 100)]
    assert Topology("star", 4, lm).hops(100, 1, 3) == [(1, 0, 100), (0, 3, 100)]
    assert Topology("star", 4, lm).hops(100, 0, 3) == [(0, 3, 100)]
    ring = Topology("ring", 4, lm).hops(100, 1, 3)
    assert len(ring) == 6 and ring[0] == (1, 2, 25) and ring[-1] == (2, 3, 25)
    assert Topology("butterfly", 4, lm).hops(100, 1, 2) == [(1, 0, 50), (1, 3, 25), (1, 3, 25), (1, 0, 50)]
    with pytest.raises(ValueError):
        Topology("butterfly", 3, LinkModel({}, 3, 0))


def test_star_is_slower_than_mesh():
    links = {"default": {"bandwidth_gbps": 1, "rtt_ms": 20}}
    mesh = Topology("mesh", 4, LinkModel(links, 4, 0)).transfer(10_000_000, 1, 2, 0.0).duration_s
    star = Topology("star", 4, LinkModel(links, 4, 0)).transfer(10_000_000, 1, 2, 0.0).duration_s
    assert star == pytest.approx(2 * mesh)


def test_multicast_traffic_matches_collectives():
    """Per round (every island sends once), ring and star carry the traffic of one all-reduce /
    one reduce-and-broadcast, not n-1 times that."""
    n, nb = 4, 4_000_000
    for kind, per_link in [("ring", 2 * (n - 1) / n * nb), ("star", None)]:
        lm = LinkModel({"default": {"bandwidth_gbps": 1}}, n, 0)
        topo = Topology(kind, n, lm)
        for s in range(n):
            out = topo.multicast(nb, s, tuple(d for d in range(n) if d != s), 0.0)
            assert sorted(out) == [d for d in range(n) if d != s]
        used = {k: st.bytes for k, st in lm.state.items() if st.bytes}
        if kind == "ring":
            assert set(used) == {(i, (i + 1) % n) for i in range(n)}
            assert all(v == pytest.approx(per_link) for v in used.values())
        else:  # every non-hub island uploads nb once; each downlink carries one full payload in total
            for s in (1, 2, 3):
                assert used[(s, 0)] == nb
            for d in (1, 2, 3):
                assert used[(0, d)] == pytest.approx(nb, rel=1e-6)


def test_mesh_multicast_is_independent_unicasts():
    lm = LinkModel({"default": {"bandwidth_gbps": 0.008, "rtt_ms": 0}}, 3, 0)
    out = Topology("mesh", 3, lm).multicast(1_000_000, 0, (1, 2), 0.0)
    assert out[1].duration_s == pytest.approx(1.0) and out[2].duration_s == pytest.approx(1.0)
