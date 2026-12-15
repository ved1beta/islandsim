"""torchrun (gloo, CPU, one process per island) must reproduce single-process runs bit for bit,
including streaming fragments, dropped messages and crash/rejoin state transfers."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from islandsim.config.schema import load_scenario
from islandsim.runner import run

ROOT = Path(__file__).resolve().parent.parent

_BASE = """
name: dist_test
model: {size: custom, d_model: 64, n_layers: 2, n_heads: 4, ffn_dim: 128, max_seq_len: 64}
data: {kind: synthetic, vocab_size: 128, synthetic_tokens: 200000}
train: {seed: 0, total_tokens: %d, seq_len: 64, global_batch_seqs: %d, micro_batch_seqs: 4, lr: 3.0e-3,
        warmup_steps: 5, eval_interval: 10, eval_seqs: 32, log_interval: 1, device: cpu}
timing: {step_time_s: 0.1}
links: {default: {bandwidth_gbps: 0.05, rtt_ms: 40, jitter: {dist: lognormal, median_ms: 20, sigma: 1.0}}}
"""

CASES = {
    "streaming": (2, """
islands: [{gpus: [0]}, {gpus: [1]}]
algorithm: {name: streaming_diloco, params: {H: 6, num_fragments: 2, tau: 1, alpha: 0.5}}
compressor: {name: intk, params: {bits: 4}}
"""),
    "churn_droplate": (3, """
islands: [{gpus: [0]}, {gpus: [1]}, {gpus: [2], speed: 0.7, faults: [{type: crash, at_step: 9, down_steps: 4, every: 14}]}]
algorithm: {name: diloco, params: {H: 4}}
merge_policy: {name: drop_late, params: {deadline_s: 0.05}}
"""),
}


def _curve(path: Path, island: int) -> list:
    rows = [json.loads(line) for line in open(path)]
    return [(r["step"], r["loss"]) for r in rows if r["event"] == "train" and r["island"] == island]


@pytest.mark.parametrize("case", list(CASES))
def test_torchrun_bit_identical(tmp_path, case):
    n, extra = CASES[case]
    path = tmp_path / "s.yaml"
    path.write_text(_BASE % (30 * 4 * n * 64, 4 * n) + extra)
    single = run(load_scenario(path), out_root=tmp_path, run_name="single")
    if case == "churn_droplate":
        assert single["faults"]["rejoins"] >= 1 and single["dropped_by_reason"].get("late", 0) > 0
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", str(n), "--master_port",
           str(29530 + len(case)), "-m", "islandsim.cli", "run", str(path), "--out", str(tmp_path), "--name", "dist"]
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    d = json.loads((tmp_path / "dist/final_eval.json").read_text())
    assert d["eval_loss"] == single["eval_loss"]
    for i in range(n):
        dist_file = tmp_path / "dist" / ("metrics.jsonl" if i == 0 else f"metrics.island{i}.jsonl")
        assert _curve(dist_file, i) == _curve(Path(single["run_dir"]) / "metrics.jsonl", i)
