"""Pydantic schemas for scenario YAML files.

A scenario fully determines a run: model, data, training hyperparameters and (from M2 on)
islands, links, algorithm, compressor and merge policy. Same scenario + same seed must give
bit-identical results in virtual mode.

Links (``link.LinkParams``) and faults (``faults.py``) are validated by their own modules when
the run is planned.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelConfig(_Strict):
    """Llama-style decoder. ``size`` picks a preset; any explicit field overrides it."""

    size: Literal["tiny", "150M", "400M", "1B", "custom"] = "tiny"
    d_model: int | None = None
    n_layers: int | None = None
    n_heads: int | None = None
    ffn_dim: int | None = None
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    tie_embeddings: bool = False
    init_std: float = 0.02


class DataConfig(_Strict):
    """Either pre-tokenized memmap shards (``kind: shards``) or a seeded synthetic source.

    The synthetic source is a sparse first-order Markov chain with a known entropy rate, so
    tests and CPU smoke runs need no download and have a known loss floor.
    """

    kind: Literal["shards", "synthetic"] = "synthetic"
    path: str | None = None  # directory with train_*.bin, val_*.bin, meta.json
    # synthetic only
    vocab_size: int = 512
    synthetic_tokens: int = 2_000_000
    synthetic_branching: int = 4

    @model_validator(mode="after")
    def _check(self) -> "DataConfig":
        if self.kind == "shards" and not self.path:
            raise ValueError("data.path is required when data.kind == 'shards'")
        return self


class TrainConfig(_Strict):
    """Inner-loop hyperparameters. Defaults follow OpenDiLoCo's pure-torch trainer."""

    seed: int = 0
    total_tokens: int
    seq_len: int = 1024
    global_batch_seqs: int = 512  # sequences per optimizer step, summed over all GPUs
    micro_batch_seqs: int = 32  # sequences per forward/backward per GPU
    lr: float = 4e-4
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    warmup_steps: int = 1000
    min_lr_ratio: float = 0.0  # OpenDiLoCo uses HF cosine-with-warmup, which decays to 0
    grad_clip: float = 1.0
    precision: Literal["auto", "fp32", "bf16"] = "auto"  # auto: bf16 autocast on CUDA, fp32 elsewhere
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    compile: bool = False
    eval_interval: int = 100  # optimizer steps
    eval_seqs: int = 256
    log_interval: int = 10

    @property
    def tokens_per_step(self) -> int:
        return self.global_batch_seqs * self.seq_len

    @property
    def total_steps(self) -> int:
        return max(1, self.total_tokens // self.tokens_per_step)


class TimingConfig(_Strict):
    """Simulated compute time per optimizer step: 6*N*tokens / (gpus * peak_flops * mfu)."""

    peak_tflops: float = 989.0  # H100 SXM dense BF16
    mfu: float = 0.40  # Streaming DiLoCo's assumption
    step_time_s: float | None = None  # explicit override


class IslandConfig(_Strict):
    gpus: list[int] = Field(default_factory=lambda: [0])
    speed: float = 1.0
    faults: list[dict[str, Any]] = Field(default_factory=list)


class PluginConfig(_Strict):
    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class Scenario(_Strict):
    name: str
    description: str = ""
    model: ModelConfig = Field(default_factory=ModelConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    train: TrainConfig
    timing: TimingConfig = Field(default_factory=TimingConfig)
    # Used from M2 on.
    islands: list[IslandConfig] = Field(default_factory=lambda: [IslandConfig()])
    links: dict[str, Any] = Field(default_factory=dict)
    topology: Literal["mesh", "star", "ring", "butterfly"] = "mesh"
    topology_hub: int = 0  # star only
    mode: Literal["virtual", "real"] = "virtual"  # real: payloads cross shaped local TCP sockets (M5)
    real_port_base: int = 29700  # real mode: island i's leader listens on real_port_base + i
    algorithm: PluginConfig = Field(default_factory=lambda: PluginConfig(name="single"))
    compressor: PluginConfig = Field(default_factory=lambda: PluginConfig(name="identity"))
    merge_policy: PluginConfig = Field(default_factory=lambda: PluginConfig(name="sync_wait"))


def _set_dotted(d: dict, key: str, value: Any) -> None:
    parts = key.split(".")
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = value


def load_scenario(path: str | Path, overrides: list[str] | None = None) -> Scenario:
    """Load a scenario YAML, applying ``key.sub=value`` overrides (values parsed as YAML)."""
    raw = yaml.safe_load(Path(path).read_text())
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        _set_dotted(raw, key.strip(), yaml.safe_load(val))
    return Scenario.model_validate(raw)
