"""Lossless fp32 and lossy fp16 / bf16 casts."""

from __future__ import annotations

import torch

from islandsim.compress.base import Compressor

_DTYPES = {"identity": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


class CastCompressor(Compressor):
    def __init__(self, name: str = "identity", error_feedback: bool = False):
        super().__init__(error_feedback)
        self.name, self.dtype = name, _DTYPES[name]
        self.itemsize = torch.empty((), dtype=self.dtype).element_size()

    def nbytes(self, numel: int) -> int:
        return numel * self.itemsize

    def _encode(self, x, gen):
        return x.to(self.dtype).contiguous().view(torch.uint8)

    def decode(self, payload, numel):
        return payload.view(self.dtype)[:numel].float()
