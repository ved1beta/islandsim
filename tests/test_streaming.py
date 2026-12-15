import math

import pytest
import torch

from islandsim.algorithms.streaming_diloco import StreamingDiLoCo
from islandsim.config.schema import IslandConfig, PluginConfig
from islandsim.link import LinkModel
from islandsim.merge import SyncWait
from islandsim.metrics import read_metrics
from islandsim.runner import run
from islandsim.timeline import ApplyOp, SendOp, StepEndOp, build_timeline
from islandsim.topology import Topology


def _scn(tiny_scenario, name, n=2, **params):
    scn = tiny_scenario(total_tokens=30 * 8 * 64)
    scn.islands = [IslandConfig(gpus=[i]) for i in range(n)]
    scn.algorithm = PluginConfig(name=name, params=params)
    return scn


def test_streaming_degenerates_to_diloco(tiny_scenario, tmp_path):
    """Required test 3: 1 fragment, tau=0, alpha=0 == DiLoCo (bit for bit)."""
    a = run(_scn(tiny_scenario, "diloco", H=5, outer_lr=0.7), out_root=tmp_path, run_name="diloco")
    b = run(_scn(tiny_scenario, "streaming_diloco", H=5, num_fragments=1, tau=0, alpha=0.0, outer_lr=0.7),
            out_root=tmp_path, run_name="streaming")
    ca = [(m["island"], m["step"], m["loss"]) for m in read_metrics(a["run_dir"]) if m["event"] == "train"]
    cb = [(m["island"], m["step"], m["loss"]) for m in read_metrics(b["run_dir"]) if m["event"] == "train"]
    assert ca == cb
    assert a["eval_loss"] == b["eval_loss"]
    for i in range(2):
        assert torch.equal(a["_states"][i].data["global"][0], b["_states"][i].data["global"][0])


def test_fragments_strided_and_sequential():
    names = ["embed.weight"] + [f"blocks.{b}.{p}" for b in range(6) for p in ("a", "b")] + ["norm.weight", "lm_head.weight"]
    s = StreamingDiLoCo(2, H=12, num_fragments=3).fragments(names)
    blk = lambda idxs: sorted({int(names[i].split(".")[1]) for i in idxs if names[i].startswith("blocks")})  # noqa: E731
    assert [blk(f) for f in s] == [[0, 3], [1, 4], [2, 5]]
    assert 0 in s[0] and len(names) - 1 in s[2] and len(names) - 2 in s[2]
    q = StreamingDiLoCo(2, H=12, num_fragments=3, fragment_pattern="sequential").fragments(names)
    assert [blk(f) for f in q] == [[0, 1], [2, 3], [4, 5]]
    assert sorted(i for f in s for i in f) == list(range(len(names)))


def test_staggered_schedule_and_overlap():
    algo = StreamingDiLoCo(2, H=8, num_fragments=4, tau=2)
    sends = {k: [s.fragment for s in algo.schedule(0, k)] for k in range(1, 25)}
    assert {k: v for k, v in sends.items() if v} == {2: [1], 4: [2], 6: [3], 8: [0], 10: [1], 12: [2], 14: [3],
                                                      16: [0], 18: [1], 20: [2], 22: [3], 24: [0]}
    tl = build_timeline(2, 24, [1.0, 1.0], algo.schedule, lambda f: 1000, [100, 100],
                        Topology("mesh", 2, LinkModel({"default": {"bandwidth_gbps": 1, "rtt_ms": 500}}, 2, 0)),
                        SyncWait())
    for op in tl.ops:
        if isinstance(op, ApplyOp):
            assert op.apply_step == op.origin_step + 2
    # 0.25 s one-way latency is hidden behind the 2-step overlap: no blocking at all
    assert all(op.blocked_s == 0 for op in tl.ops if isinstance(op, StepEndOp))
    assert not [r for r in tl.delivery_records() if r["dropped"]]


def test_streaming_hides_latency_that_diloco_pays():
    from islandsim.algorithms.diloco import DiLoCo

    links = {"default": {"bandwidth_gbps": 0.08, "rtt_ms": 300}}  # 10 MB/s
    nb = 2_000_000  # whole model; streaming sends a quarter per fragment

    def blocked(algo, nbytes):
        tl = build_timeline(2, 200, [1.0, 1.0], algo.schedule, nbytes, [100, 100],
                            Topology("mesh", 2, LinkModel(links, 2, 0)), SyncWait())
        return sum(tl.blocked_s) / sum(tl.end_time)

    d = blocked(DiLoCo(2, H=20), lambda f: nb)
    s = blocked(StreamingDiLoCo(2, H=20, num_fragments=4, tau=1), lambda f: nb // 4)
    assert d > 0.01 and s == 0.0


def test_streaming_learns_and_mixes(tiny_scenario):
    out = run(_scn(tiny_scenario, "streaming_diloco", n=2, H=6, num_fragments=2, tau=1, alpha=0.5), log=False)
    assert math.isfinite(out["eval_loss"]) and out["eval_loss"] < math.log(128) - 0.5
    with pytest.raises(ValueError):
        StreamingDiLoCo(2, H=4, num_fragments=2, tau=4)
