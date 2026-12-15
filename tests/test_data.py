import numpy as np
import torch

from islandsim.config.schema import DataConfig
from islandsim.data.loader import WindowSampler, eval_batches, load_source


def _windows_seen(sampler, n_batches):
    L = sampler.seq_len + 1
    seen = set()
    for _ in range(n_batches):
        x, _ = sampler.next()
        for row in x:
            # identify a window by its first tokens (tokens array is arange, so it is unique)
            seen.add(int(row[0]) // L)
    return seen


def test_islands_and_ranks_get_disjoint_windows():
    toks = np.arange(100_000)
    samplers = [WindowSampler(toks, 15, 4, seed=0, island=i, n_islands=2, rank=r, world=2)
                for i in range(2) for r in range(2)]
    sets = [_windows_seen(s, 50) for s in samplers]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not sets[i] & sets[j]


def test_sampler_deterministic_and_resumable():
    toks = np.arange(50_000)
    a = WindowSampler(toks, 31, 4, seed=3)
    b = WindowSampler(toks, 31, 4, seed=3)
    for _ in range(10):
        xa, ya = a.next()
        xb, yb = b.next()
        assert torch.equal(xa, xb) and torch.equal(ya, yb)
    st = a.state_dict()
    c = WindowSampler(toks, 31, 4, seed=3)
    c.load_state_dict(st)
    assert torch.equal(a.next()[0], c.next()[0])


def test_targets_are_shifted_inputs():
    toks = np.arange(10_000)
    x, y = WindowSampler(toks, 15, 2, seed=0).next()
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_sampler_wraps_epochs():
    s = WindowSampler(np.arange(16 * 10), 15, 4, seed=0)  # 10 windows -> 2 full batches per epoch
    for _ in range(7):
        s.next()
    assert s.epoch >= 2


def test_synthetic_source_is_deterministic_and_has_floor():
    cfg = DataConfig(kind="synthetic", vocab_size=64, synthetic_tokens=50_000, synthetic_branching=4)
    a, b = load_source(cfg), load_source(cfg)
    assert np.array_equal(a.train, b.train)
    assert 0 < a.entropy_floor_nats < np.log(4) + 1e-9
    assert a.train.max() < 64


def test_eval_batches_fixed():
    val = np.arange(10_000)
    xs = [x for x, _ in eval_batches(val, 31, 10, 4)]
    assert sum(len(x) for x in xs) == 10
    assert int(xs[0][0, 0]) == 0
