"""Run a scenario. M1: a single island on one device (algorithm ``single``).

From M2 this dispatches to the timeline builder + executor for multi-island algorithms.
"""

from __future__ import annotations

import math
import time

import torch

from islandsim.config.schema import Scenario
from islandsim.data.loader import WindowSampler, load_source, nats_to_bpb
from islandsim.island import Island, resolve_device
from islandsim.metrics import RunLogger
from islandsim.model.llama import build_model


def step_time_s(scenario: Scenario, n_params: int, n_gpus: int, tokens_per_step: int) -> float:
    """Simulated compute time of one optimizer step (deterministic; see DESIGN.md)."""
    t = scenario.timing
    if t.step_time_s is not None:
        return t.step_time_s
    return 6 * n_params * tokens_per_step / (n_gpus * t.peak_tflops * 1e12 * t.mfu)


def set_determinism(seed: int) -> None:
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False


def run_single(scenario: Scenario, out_root: str = "runs", run_name: str | None = None, log: bool = True) -> dict:
    """Train one island for ``train.total_tokens`` and return the final metrics."""
    if scenario.algorithm.name != "single" or len(scenario.islands) != 1:
        raise NotImplementedError("multi-island algorithms arrive in M2; use algorithm: single with one island")
    tc = scenario.train
    set_determinism(tc.seed)
    device = resolve_device(tc.device)
    logger = RunLogger(out_root, scenario, run_name, enabled=log)

    src = load_source(scenario.data)
    model = build_model(scenario.model, src.vocab_size, seed=tc.seed)
    if tc.seq_len > scenario.model.max_seq_len:
        raise ValueError("train.seq_len exceeds model.max_seq_len")
    sampler = WindowSampler(src.train, tc.seq_len, tc.micro_batch_seqs, seed=tc.seed)
    island = Island(0, model, tc, sampler, device, seqs_per_step_per_rank=tc.global_batch_seqs)

    n_params = model.num_params()
    n_gpus = len(scenario.islands[0].gpus)
    st = step_time_s(scenario, n_params, n_gpus, tc.tokens_per_step)
    logger.write_meta(n_params=n_params, n_params_non_embedding=model.num_params(True), device=str(device),
                      total_steps=tc.total_steps, sim_step_time_s=st,
                      entropy_floor_nats=src.entropy_floor_nats)
    print(f"[islandsim] {scenario.name}: {n_params/1e6:.1f}M params, {tc.total_steps} steps, device={device}")

    tokens, t0, eval_loss = 0, time.time(), float("nan")
    for _ in range(tc.total_steps):
        s = island.inner_step()
        tokens += s.tokens
        if not math.isfinite(s.loss):
            logger.log("error", step=island.step, msg="non-finite loss")
            raise FloatingPointError(f"non-finite loss at step {island.step}")
        if island.step % tc.log_interval == 0 or island.step == 1:
            logger.log("train", step=island.step, tokens=tokens, loss=s.loss, lr=s.lr, grad_norm=s.grad_norm,
                       sim_time_s=island.step * st, tok_per_s_real=tokens / (time.time() - t0))
        if island.step % tc.eval_interval == 0 or island.step == tc.total_steps:
            eval_loss = island.evaluate(src.val, tc.eval_seqs)
            logger.log("eval", step=island.step, tokens=tokens, sim_time_s=island.step * st, eval_loss=eval_loss,
                       eval_bpb=nats_to_bpb(eval_loss, src.bytes_per_token))
            print(f"  step {island.step:>6}  train {s.loss:.4f}  eval {eval_loss:.4f}  "
                  f"{tokens / (time.time() - t0):,.0f} tok/s")
    final = {"eval_loss": eval_loss, "eval_bpb": nats_to_bpb(eval_loss, src.bytes_per_token), "tokens": tokens,
             "steps": island.step, "sim_time_s": island.step * st, "real_time_s": time.time() - t0,
             "entropy_floor_nats": src.entropy_floor_nats}
    logger.write_json("final_eval.json", final)
    logger.close()
    final["run_dir"] = str(logger.dir) if log else None
    return final


def run(scenario: Scenario, out_root: str = "runs", run_name: str | None = None, log: bool = True) -> dict:
    """Dispatch: ``single`` uses the minimal M1 loop; everything else uses timeline + executor."""
    if scenario.algorithm.name == "single":
        return run_single(scenario, out_root, run_name, log)
    from islandsim.executor import run_multi

    return run_multi(scenario, out_root, run_name, log)
