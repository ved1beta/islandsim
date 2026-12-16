"""Run islandsim on Modal. Volumes persist data and run directories between calls.

    export MODAL_IMAGE_BUILDER_VERSION=2025.06   # this workspace's default (2024.10) is rejected
    modal run --detach modal_app.py::prep --train-tokens 3000000000
    modal run --detach modal_app.py::train --scenario scenarios/m1_150m_1gpu.yaml --name m1_150m_1gpu
    modal run --detach modal_app.py::train_multi --scenario scenarios/ddp_baseline.yaml --name ddp_s0
    modal volume get islandsim-runs <run_name> runs/        # copy results back

Always use --detach: without it, a local network blip or laptop sleep cancels the GPU run
(this killed the first 150M run at step 1500). Spend is capped by each function's timeout.
GPU containers can be preempted; Modal then restarts the function, which moves the partial run
directory aside (``<name>.preempted-<time>``) and reruns from step 0.
"""

from __future__ import annotations

import subprocess

import modal

def _git_version() -> str:
    """Git hash of the local checkout. Only evaluated locally: containers re-import this file and have no git."""
    if not modal.is_local():
        return "container"
    h = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or "unknown"
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    return h + ("-dirty" if dirty else "")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.6", "numpy", "pydantic>=2", "pyyaml", "transformers", "huggingface_hub", "pyarrow")
    .env({"ISLANDSIM_GIT": _git_version(), "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
          "TOKENIZERS_PARALLELISM": "true"})
    .add_local_python_source("islandsim")
    .add_local_dir("scenarios", "/root/scenarios")
)
app = modal.App("islandsim", image=image)
data_vol = modal.Volume.from_name("islandsim-data", create_if_missing=True)
runs_vol = modal.Volume.from_name("islandsim-runs", create_if_missing=True)


@app.function(cpu=8, memory=16384, timeout=2 * 3600, volumes={"/data": data_vol})
def prep_remote(out: str, train_tokens: int, val_docs: int) -> None:
    from islandsim.data.prep import main

    main(["--out", out, "--train-tokens", str(train_tokens), "--val-docs", str(val_docs)])
    data_vol.commit()


@app.function(gpu="H100", timeout=90 * 60, volumes={"/data": data_vol, "/runs": runs_vol})
def train_remote(scenario: str, overrides: list[str], name: str | None) -> dict:
    from islandsim.config.schema import load_scenario
    from islandsim.runner import run_single

    try:
        return run_single(load_scenario(f"/root/{scenario}", overrides), out_root="/runs", run_name=name)
    finally:
        runs_vol.commit()


@app.function(gpu="H100:8", timeout=60 * 60, volumes={"/data": data_vol, "/runs": runs_vol})
def train_multi_remote(scenario: str, overrides: list[str], name: str, nproc: int, max_seconds: int = 0) -> None:
    import os
    import sys
    import time

    # Modal restarts preempted containers with the same input: keep the partial run for the
    # record and start over (runs are deterministic, there is no mid-run checkpoint).
    if os.path.exists(f"/runs/{name}"):
        os.rename(f"/runs/{name}", f"/runs/{name}.preempted-{int(time.time())}")

    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", str(nproc), "-m", "islandsim.cli",
           "run", f"/root/{scenario}", "--out", "/runs", "--name", name]
    for o in overrides:
        cmd += ["-o", o]
    try:
        # max_seconds > 0 stops training early (budget cap); evals written so far are kept.
        subprocess.run(cmd, check=True, cwd="/root", timeout=max_seconds or None)
    except subprocess.TimeoutExpired:
        print(f"stopped at the {max_seconds}s budget cap")
    finally:
        runs_vol.commit()


@app.function(gpu="H100:4", timeout=90 * 60, volumes={"/data": data_vol, "/runs": runs_vol})
def train_multi4_remote(scenario: str, overrides: list[str], name: str, nproc: int, max_seconds: int = 0) -> None:
    """Same as train_multi_remote on 4 GPUs (8-GPU capacity is sometimes scarce)."""
    train_multi_remote.local(scenario, overrides, name, nproc, max_seconds)


@app.local_entrypoint()
def prep(train_tokens: int = 3_000_000_000, out: str = "/data/fineweb_edu_3B", val_docs: int = 2000):
    prep_remote.remote(out, train_tokens, val_docs)


@app.local_entrypoint()
def train(scenario: str, overrides: str = "", name: str = ""):
    print(train_remote.remote(scenario, [o for o in overrides.split(",") if o], name or None))


@app.local_entrypoint()
def train_multi(scenario: str, name: str, overrides: str = "", nproc: int = 8, max_seconds: int = 0):
    """``overrides`` is split on ';' if it contains one (for values with commas), else on ','."""
    ovs = [o for o in overrides.split(";" if ";" in overrides else ",") if o]
    fn = train_multi4_remote if nproc == 4 else train_multi_remote
    fn.remote(scenario, ovs, name, nproc, max_seconds)
