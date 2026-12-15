"""Compressor plugins. Wire format: one flat ``uint8`` tensor whose size depends only on numel.

Data-independent sizes are required: the timeline is computed before any tensor exists.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class Compressor(ABC):
    """Encode a flat fp32 tensor into bytes and back, with optional per-island error feedback."""

    name = "base"

    def __init__(self, error_feedback: bool = False):
        self.error_feedback = error_feedback

    @abstractmethod
    def nbytes(self, numel: int) -> int:
        """Exact payload size in bytes for a tensor with ``numel`` elements (data-independent)."""

    @abstractmethod
    def _encode(self, x: torch.Tensor, gen: torch.Generator | None) -> torch.Tensor:
        """Flat fp32 tensor -> flat uint8 payload of exactly ``nbytes(x.numel())`` bytes."""

    @abstractmethod
    def decode(self, payload: torch.Tensor, numel: int) -> torch.Tensor:
        """uint8 payload -> flat fp32 tensor with ``numel`` elements."""

    def encode(self, x: torch.Tensor, state: dict, gen: torch.Generator | None = None) -> tuple[torch.Tensor, int]:
        """Encode ``x``; with error feedback, add the stored residual first and keep the new one.

        ``state`` is this island's (per-fragment) compressor state and is mutated in place.
        """
        x = x.float().reshape(-1)
        if self.error_feedback:
            if "residual" in state:
                x = x + state["residual"]
            payload = self._encode(x, gen)
            state["residual"] = x - self.decode(payload, x.numel())
        else:
            payload = self._encode(x, gen)
        assert payload.dtype == torch.uint8 and payload.numel() == self.nbytes(x.numel())
        return payload, payload.numel()
