import math

from islandsim.config.schema import TrainConfig
from islandsim.island import lr_at
from islandsim.metrics import read_metrics
from islandsim.runner import run_single


def test_lr_schedule_matches_hf_cosine():
    cfg = TrainConfig(total_tokens=100 * 512 * 1024, warmup_steps=10, lr=1.0)
    assert lr_at(0, cfg) == 0.0
    assert math.isclose(lr_at(5, cfg), 0.5)
    assert math.isclose(lr_at(10, cfg), 1.0)
    assert math.isclose(lr_at(55, cfg), 0.5)
    assert lr_at(100, cfg) < 1e-12


def test_tiny_loss_decreases(tiny_scenario):
    final = run_single(tiny_scenario(total_tokens=60 * 8 * 64), log=False)
    assert final["eval_loss"] < math.log(128) - 1.0  # well below uniform (4.85 nats)


def test_reproducible(tiny_scenario, tmp_path):
    """Same scenario + seed -> identical loss curves (precursor of required test 7)."""
    runs = [run_single(tiny_scenario(), out_root=tmp_path, run_name=f"r{i}") for i in range(2)]
    curves = [[(m["step"], m["loss"]) for m in read_metrics(r["run_dir"]) if m["event"] == "train"] for r in runs]
    assert curves[0] == curves[1]
    assert runs[0]["eval_loss"] == runs[1]["eval_loss"]


def test_seed_changes_result(tiny_scenario):
    a = run_single(tiny_scenario(seed=0), log=False)
    b = run_single(tiny_scenario(seed=1), log=False)
    assert a["eval_loss"] != b["eval_loss"]


def test_grad_accum_equivalence(tiny_scenario):
    """micro-batching must not change the math beyond float noise."""
    a = run_single(tiny_scenario(micro_batch_seqs=8), log=False)
    b = run_single(tiny_scenario(micro_batch_seqs=2), log=False)
    assert abs(a["eval_loss"] - b["eval_loss"]) < 1e-3
