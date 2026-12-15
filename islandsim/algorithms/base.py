"""Outer-algorithm plugins.

Each algorithm has a tensor-free schedule part (used to build the timeline) and a tensor part
(used by the executor). Compression and transport happen between ``outgoing`` and
``on_receive`` and are invisible to the algorithm.

Adapted from the spec's ``outgoing(island, step) -> list[Message]`` /
``on_receive(island, step, messages)``: the algorithm produces and consumes one flat fp32
pseudo-gradient per fragment, and the executor wraps it into messages.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import torch

from islandsim.island import Island


@dataclass(frozen=True)
class SendSpec:
    """After finishing ``step``, send ``fragment``; every island applies the round after its own
    step ``step + tau``."""

    fragment: int
    tau: int = 0


@dataclass
class IslandState:
    """Per-island algorithm state (global param copies, outer optimizer, ...)."""

    island: Island
    data: dict = field(default_factory=dict)


def flat_params(params: list[torch.nn.Parameter]) -> torch.Tensor:
    return torch.cat([p.detach().float().reshape(-1) for p in params])


def copy_flat_into(flat: torch.Tensor, params: list[torch.nn.Parameter]) -> None:
    o = 0
    for p in params:
        n = p.numel()
        p.data.copy_(flat[o : o + n].view_as(p))
        o += n


class OuterAlgorithm(ABC):
    name = "base"

    def __init__(self, n_islands: int):
        self.n_islands = n_islands

    # ---- schedule part (tensor-free) ----
    def fragments(self, param_names: list[str]) -> list[list[int]]:
        """Parameter indices (into ``model.parameters()`` order) for each fragment."""
        return [list(range(len(param_names)))]

    @abstractmethod
    def schedule(self, island: int, step: int) -> list[SendSpec]: ...

    # ---- tensor part ----
    def init_island(self, state: IslandState, frags: list[list[int]]) -> None: ...

    def on_inner_step(self, state: IslandState, step: int) -> None: ...

    def outgoing(self, state: IslandState, fragment: int) -> torch.Tensor:
        raise NotImplementedError

    def on_receive(self, state: IslandState, fragment: int, origin_step: int, delta: torch.Tensor) -> None:
        raise NotImplementedError

    # ---- rejoin after a crash: copy a donor's outer state (flat fp32, fixed size) ----
    def state_numel(self, frag_numel: list[int]) -> int:
        return 0

    def export_state(self, state: IslandState) -> torch.Tensor:
        return torch.zeros(0)

    def import_state(self, state: IslandState, flat: torch.Tensor) -> None:
        """Load a donor's outer state and set the local params to the global params."""

    def global_params(self, state: IslandState) -> list[torch.Tensor] | None:
        """Flat global copies per fragment for evaluation, or None to evaluate the local model."""
        return None
