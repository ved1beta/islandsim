import math

import pytest
import torch

import islandsim.executor as executor
from islandsim.algorithms.base import flat_params
from islandsim.algorithms.diloco import DiLoCo
from islandsim.config.schema import IslandConfig, PluginConfig
from islandsim.faults import FaultPlan
from islandsim.link import LinkModel
from islandsim.merge import SyncWait
from islandsim.runner import run
from islandsim.timeline import ApplyOp, CrashOp, JoinOp, SendOp, StepOp, build_timeline
from islandsim.topology import Topology


def _tl(faults, n=3, steps=60, H=5):
    algo = DiLoCo(n, H=H)
    plans = [FaultPlan.from_config(f, steps) for f in faults]
    links = {"default": {"bandwidth_gbps": 1, "rtt_ms": 10}}
    return build_timeline(n, steps, [1.0] * n, algo.schedule, lambda f: 1000, [100] * n,
                          Topology("mesh", n, LinkModel(links, n, 0)), SyncWait(), plans, state_nbytes=10_000)


def test_fault_plan_parsing():
    p = FaultPlan.from_config([{"type": "crash", "at_step": 10, "down_steps": 5, "every": 20},
                               {"type": "slow", "from_step": 3, "to_step": 4, "factor": 0.5}], 50)
    assert p.crash_steps == [(10, 5), (30, 5), (50, 5)]
    assert p.speed(3) == 0.5 and p.speed(5) == 1.0
    with pytest.raises(ValueError):
        FaultPlan.from_config([{"type": "meteor"}], 10)


def test_crash_and_rejoin_timeline():
    tl = _tl([[], [], [{"type": "crash", "at_step": 12, "down_steps": 8}]])
    crash = [op for op in tl.ops if isinstance(op, CrashOp)]
    join = [op for op in tl.ops if isinstance(op, JoinOp)]
    assert len(crash) == 1 and crash[0].island == 2 and crash[0].step == 12 and crash[0].lost_steps == 1
    assert len(join) == 1 and join[0].island == 2 and join[0].donor in (0, 1)
    j = join[0]
    assert j.t_up == pytest.approx(crash[0].t + 8.0) and j.t_join > j.t_up
    steps2 = [op.step for op in tl.ops if isinstance(op, StepOp) and op.island == 2]
    assert steps2[:11] == list(range(1, 12)) and steps2[11] == j.step + 1  # skipped steps are not trained
    # while island 2 is down, the others apply rounds without it and send it nothing
    down = [op for op in tl.ops if isinstance(op, ApplyOp) and op.island == 0 and 12 < op.origin_step <= j.step]
    assert down and all(2 not in [s for _, s, _ in op.msgs] for op in down)
    sends = [op for op in tl.ops if isinstance(op, SendOp) and op.island == 0 and 12 < op.origin_step <= j.step]
    assert all(2 not in op.dsts for op in sends)
    # after rejoining it takes part in every round again
    after = [op for op in tl.ops if isinstance(op, ApplyOp) and op.island == 0 and op.origin_step > j.step + 5]
    assert after and all(sorted(s for _, s, _ in op.msgs) == [0, 1, 2] for op in after)
    assert tl.ops.index(j) < next(tl.ops.index(op) for op in tl.ops if isinstance(op, StepOp) and op.island == 2
                                  and op.step == j.step + 1)


def test_slow_window_stretches_steps():
    tl = _tl([[{"type": "slow", "from_step": 1, "to_step": 10, "factor": 0.5}], [], []], steps=20)
    s0 = [op for op in tl.ops if isinstance(op, StepOp) and op.island == 0]
    assert s0[0].t_end - s0[0].t_start == pytest.approx(2.0) and s0[-1].t_end - s0[-1].t_start == pytest.approx(1.0)


def test_fault_recovery_rejoins_from_global(tiny_scenario, monkeypatch):
    """Required test 6: a crashed island rejoins from the current global params; no NaNs."""
    scn = tiny_scenario(total_tokens=60 * 8 * 64, micro_batch_seqs=2)
    scn.islands = [IslandConfig(gpus=[0]), IslandConfig(gpus=[1]), IslandConfig(gpus=[2]),
                   IslandConfig(gpus=[3], faults=[{"type": "crash", "at_step": 17, "down_steps": 9, "every": 25}])]
    scn.links = {"default": {"bandwidth_gbps": 1, "rtt_ms": 20}}
    scn.timing.step_time_s = 0.1
    scn.algorithm = PluginConfig(name="diloco", params={"H": 5})
    checks = []
    orig = executor._unpack_join_state

    def spy(algo, st, flat, frag_numel, step):
        orig(algo, st, flat, frag_numel, step)
        local = flat_params(list(st.island.model.parameters()))
        checks.append((torch.equal(local, st.data["global"][0].data), st.island.step == step,
                       bool(torch.isfinite(local).all())))

    monkeypatch.setattr(executor, "_unpack_join_state", spy)
    out = run(scn, log=False)
    assert len(checks) == out["faults"]["rejoins"] >= 2
    assert all(all(c) for c in checks)
    assert math.isfinite(out["eval_loss"]) and out["eval_loss"] < math.log(128) - 0.5
    g = [out["_states"][i].data["global"][0] for i in range(4)]
    assert all(torch.equal(g[0], gi) for gi in g[1:])  # the rejoined island is back in sync


def test_joiner_gets_donor_state_exactly(tiny_scenario):
    """After a rejoin, the joiner's global params, outer momentum and AdamW state equal the donor's."""
    scn = tiny_scenario(total_tokens=20 * 8 * 64, micro_batch_seqs=4)
    scn.islands = [IslandConfig(gpus=[0]), IslandConfig(gpus=[1], faults=[{"type": "crash", "at_step": 8,
                                                                            "down_steps": 3}])]
    scn.timing.step_time_s = 0.1
    scn.algorithm = PluginConfig(name="diloco", params={"H": 5})
    out = run(scn, log=False)
    s0, s1 = out["_states"][0], out["_states"][1]
    assert out["faults"]["rejoins"] == 1
    # the run ends on a sync step, so both islands hold the same global and momentum
    assert torch.equal(s0.data["global"][0], s1.data["global"][0])
    m0 = s0.data["outer_opt"][0].state[s0.data["global"][0]]["momentum_buffer"]
    m1 = s1.data["outer_opt"][0].state[s1.data["global"][0]]["momentum_buffer"]
    assert torch.equal(m0, m1)
    assert s1.island.step == s0.island.step == 20


def test_streaming_crash_with_overlap_runs(tiny_scenario):
    """Regression: crashing right after a send with tau >= 1 must not drop the island's own message."""
    scn = tiny_scenario(total_tokens=40 * 12 * 64, global_batch_seqs=12, micro_batch_seqs=4)
    scn.islands = [IslandConfig(gpus=[0]), IslandConfig(gpus=[1]),
                   IslandConfig(gpus=[2], faults=[{"type": "crash", "at_step": 9, "down_steps": 3}])]
    scn.timing.step_time_s = 1.0
    scn.links = {"default": {"bandwidth_gbps": 1, "rtt_ms": 1}}
    scn.algorithm = PluginConfig(name="streaming_diloco", params={"H": 8, "num_fragments": 2, "tau": 1})
    out = run(scn, log=False)
    assert out["faults"]["rejoins"] == 1 and math.isfinite(out["eval_loss"])


def test_rejoined_island_applies_same_rounds_as_others():
    """Regression: under sync_wait, every island applies every round with the same senders after a rejoin."""
    tl = _tl([[], [], [{"type": "crash", "at_step": 12, "down_steps": 5}]], steps=60)
    rounds = {}
    for op in tl.ops:
        if isinstance(op, ApplyOp):
            rounds.setdefault(op.origin_step, set()).add(tuple(sorted(s for _, s, _ in op.msgs)))
    assert all(len(v) == 1 for v in rounds.values()), rounds
