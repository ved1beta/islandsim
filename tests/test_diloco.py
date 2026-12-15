import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from islandsim.config.schema import IslandConfig, PluginConfig, load_scenario
from islandsim.metrics import read_metrics
from islandsim.runner import run

ROOT = Path(__file__).resolve().parent.parent


def _diloco(scn, n=2, H=5, **params):
    scn.islands = [IslandConfig(gpus=[i]) for i in range(n)]
    scn.algorithm = PluginConfig(name="diloco", params={"H": H, **params})
    return scn


def _train_curve(run_dir, island=0):
    return [(m["step"], m["loss"]) for m in read_metrics(run_dir) if m["event"] == "train" and m.get("island", 0) == island]


def test_diloco_degenerates_to_plain_training(tiny_scenario, tmp_path):
    """Required test 2: 1 island, H=1, outer SGD lr=1, momentum 0 == plain AdamW."""
    a = run(tiny_scenario(), out_root=tmp_path, run_name="single")
    scn = _diloco(tiny_scenario(), n=1, H=1, outer_lr=1.0, outer_momentum=0.0)
    b = run(scn, out_root=tmp_path, run_name="diloco")
    ca, cb = _train_curve(a["run_dir"]), _train_curve(b["run_dir"])
    assert [s for s, _ in ca] == [s for s, _ in cb]
    for (_, la), (_, lb) in zip(ca, cb):
        assert math.isclose(la, lb, rel_tol=1e-5), (la, lb)
    assert math.isclose(a["eval_loss"], b["eval_loss"], rel_tol=1e-5)


def test_islands_share_global_model(tiny_scenario):
    out = run(_diloco(tiny_scenario(micro_batch_seqs=2), n=4, H=4), log=False)
    g = [out["_states"][i].data["global"][0] for i in range(4)]
    assert all(torch.equal(g[0], gi) for gi in g[1:])
    # after the final sync (20 steps, H=4) local params equal the global copy
    from islandsim.algorithms.base import flat_params
    assert torch.equal(flat_params(list(out["_states"][1].island.model.parameters())), g[1])


def test_diloco_learns(tiny_scenario):
    out = run(_diloco(tiny_scenario(total_tokens=60 * 8 * 64), n=2, H=5), log=False)
    assert out["eval_loss"] < math.log(128) - 1.0


def test_compressed_diloco_runs(tiny_scenario):
    scn = _diloco(tiny_scenario(), n=2, H=5)
    scn.compressor = PluginConfig(name="intk", params={"bits": 4})
    out = run(scn, log=False)
    assert math.isfinite(out["eval_loss"])
    assert out["bytes_sent"] < run(_diloco(tiny_scenario(), n=2, H=5), log=False)["bytes_sent"] / 7


def test_tiny_cpu_smoke_reproducible(tmp_path):
    """Required test 7: tiny_cpu_smoke.yaml twice -> identical loss curves."""
    scn = lambda: load_scenario(ROOT / "scenarios/tiny_cpu_smoke.yaml")  # noqa: E731
    a = run(scn(), out_root=tmp_path, run_name="a")
    b = run(scn(), out_root=tmp_path, run_name="b")
    for i in range(2):
        assert _train_curve(a["run_dir"], i) == _train_curve(b["run_dir"], i)
    ea = [m["eval_loss"] for m in read_metrics(a["run_dir"]) if m["event"] == "eval"]
    eb = [m["eval_loss"] for m in read_metrics(b["run_dir"]) if m["event"] == "eval"]
    assert ea == eb and len(ea) == 4


_DIST_SCN = """
name: dist_test
model: {size: custom, d_model: 64, n_layers: 2, n_heads: 4, ffn_dim: 128, max_seq_len: 64}
data: {kind: synthetic, vocab_size: 128, synthetic_tokens: 200000}
train: {seed: 0, total_tokens: 10240, seq_len: 64, global_batch_seqs: 8, micro_batch_seqs: 4, lr: 3.0e-3,
        warmup_steps: 5, eval_interval: 10, eval_seqs: 32, log_interval: 5, device: cpu}
islands: [{gpus: [0]}, {gpus: [1]}]
algorithm: {name: diloco, params: {H: 5}}
compressor: {name: %s}
"""


@pytest.mark.parametrize("compressor", ["identity", "intk"])
def test_torchrun_matches_single_process(tmp_path, compressor):
    """Two processes (gloo, CPU) must reproduce the single-process run bit for bit."""
    path = tmp_path / "s.yaml"
    path.write_text(_DIST_SCN % compressor)
    single = run(load_scenario(path), out_root=tmp_path, run_name="single")
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port", "29517",
           "-m", "islandsim.cli", "run", str(path), "--out", str(tmp_path), "--name", "dist"]
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    dist_final = json.loads((tmp_path / "dist/final_eval.json").read_text())
    assert dist_final["eval_loss"] == single["eval_loss"]
    assert _train_curve(tmp_path / "dist") == _train_curve(single["run_dir"])
    island1 = [(m["step"], m["loss"]) for m in read_metrics_file(tmp_path / "dist/metrics.island1.jsonl")]
    assert island1 == _train_curve(single["run_dir"], 1)


def read_metrics_file(p):
    return [json.loads(line) for line in open(p) if json.loads(line)["event"] == "train"]


def test_torchrun_multi_rank_islands(tmp_path):
    """2 islands x 2 ranks (intra-island all-reduce + broadcast of the merged delta) ~= single process.

    Not bit-identical: averaging gradients over 2 ranks sums floats in a different order.
    """
    path = tmp_path / "s.yaml"
    path.write_text((_DIST_SCN % "identity").replace("islands: [{gpus: [0]}, {gpus: [1]}]",
                                                     "islands: [{gpus: [0, 1]}, {gpus: [2, 3]}]")
                    .replace("micro_batch_seqs: 4", "micro_batch_seqs: 2"))
    single = run(load_scenario(path), out_root=tmp_path, run_name="single")
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "4", "--master_port", "29518",
           "-m", "islandsim.cli", "run", str(path), "--out", str(tmp_path), "--name", "dist4"]
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    d = json.loads((tmp_path / "dist4/final_eval.json").read_text())
    assert math.isclose(d["eval_loss"], single["eval_loss"], rel_tol=1e-4), (d["eval_loss"], single["eval_loss"])
