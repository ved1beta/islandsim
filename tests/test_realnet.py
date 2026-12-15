"""Real mode (M5): payloads over shaped local TCP must give the same model as virtual mode, and
measured transfer times must track the link model."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from islandsim.config.schema import load_scenario
from islandsim.realnet import bench
from islandsim.runner import run

ROOT = Path(__file__).resolve().parent.parent

_SCN = """
name: real_test
model: {size: custom, d_model: 64, n_layers: 2, n_heads: 4, ffn_dim: 128, max_seq_len: 64}
data: {kind: synthetic, vocab_size: 128, synthetic_tokens: 200000}
train: {seed: 0, total_tokens: 15360, seq_len: 64, global_batch_seqs: 8, micro_batch_seqs: 4, lr: 3.0e-3,
        warmup_steps: 5, eval_interval: 10, eval_seqs: 32, log_interval: 1, device: cpu}
timing: {step_time_s: 0.1}
islands: [{gpus: [0]}, {gpus: [1]}]
links: {default: {bandwidth_gbps: 0.2, rtt_ms: 30, jitter: {dist: lognormal, median_ms: 5, sigma: 0.5}}}
algorithm: {name: streaming_diloco, params: {H: 6, num_fragments: 2, tau: 1, alpha: 0.5}}
mode: %s
real_port_base: %d
"""


def test_linkbench_within_20pct():
    r = bench({"name": "t", "nbytes": 2_000_000, "link": {"bandwidth_gbps": 0.5, "rtt_ms": 40}}, 4, 29900)
    assert r["all_within_20pct"], r


def test_real_mode_matches_virtual(tmp_path):
    v = tmp_path / "v.yaml"
    v.write_text(_SCN % ("virtual", 29910))
    r = tmp_path / "r.yaml"
    r.write_text(_SCN % ("real", 29910))
    a = run(load_scenario(v), out_root=tmp_path, run_name="virtual")
    b = run(load_scenario(r), out_root=tmp_path, run_name="real")
    assert a["eval_loss"] == b["eval_loss"]  # same bytes, same ops: same model
    rt = b["real_transfers"]
    assert rt["n"] == a["n_messages"] > 0
    assert 0.8 <= rt["ratio_mean"] <= 1.5, rt  # loose: real sends are spaced by real compute, not sim time


def test_real_mode_torchrun(tmp_path):
    p = tmp_path / "r.yaml"
    p.write_text(_SCN % ("real", 29920))
    single = run(load_scenario(p), out_root=tmp_path, run_name="single")
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port", "29541",
           "-m", "islandsim.cli", "run", str(p), "--out", str(tmp_path), "--name", "dist"]
    res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr[-3000:]
    d = json.loads((tmp_path / "dist/final_eval.json").read_text())
    assert d["eval_loss"] == single["eval_loss"]
    assert d["real_transfers"]["n"] == single["real_transfers"]["n"]
