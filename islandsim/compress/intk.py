"""Uniform k-bit block quantization with stochastic (or nearest) rounding.

Layout: ``[fp32 scale per block][codes packed 8/k per byte]``. For k >= 2 the grid is the
symmetric integers ``-qmax..qmax`` with ``qmax = 2**(k-1) - 1`` and scale ``absmax / qmax``
(so k=2 is ternary). k=1 is the scaled-sign compressor ``sign(x) * mean|x|`` per block
(deterministic; the standard EF-signSGD choice). Supported k: 1, 2, 4, 8.

Finding (tests/test_compress.py): stochastic rounding is unbiased but, at <= 2 bits, its error
exceeds the signal, so error feedback is not contractive and the residual grows (2-bit
stochastic: residual RMS ~5.6x the input after 200 steps; 1-bit stochastic at absmax scale
diverges geometrically). Nearest rounding and >= 4 bits stay bounded. We warn on that combo.
"""

from __future__ import annotations

import warnings

import math

import torch

from islandsim.compress.base import Compressor


class IntKCompressor(Compressor):
    name = "intk"

    def __init__(self, bits: int = 8, block_size: int = 256, stochastic: bool = True, error_feedback: bool = True):
        super().__init__(error_feedback)
        if bits not in (1, 2, 4, 8):
            raise ValueError("intk supports bits in {1, 2, 4, 8}")
        if block_size * bits % 8:
            raise ValueError("block_size * bits must be a multiple of 8")
        self.bits, self.block, self.stochastic = bits, block_size, stochastic
        self.qmax = 1 if bits == 1 else 2 ** (bits - 1) - 1
        if bits == 2 and stochastic and error_feedback:
            warnings.warn("intk: 2-bit stochastic rounding + error feedback lets the residual grow; "
                          "consider stochastic=False", stacklevel=2)

    def _nblocks(self, numel: int) -> int:
        return math.ceil(numel / self.block)

    def nbytes(self, numel: int) -> int:
        nb = self._nblocks(numel)
        return nb * 4 + nb * self.block * self.bits // 8

    def _encode(self, x, gen):
        n, nb = x.numel(), self._nblocks(x.numel())
        xb = torch.nn.functional.pad(x, (0, nb * self.block - n)).view(nb, self.block)
        absmax = xb.abs().amax(1, keepdim=True)
        safe = torch.where(absmax > 0, absmax, torch.ones_like(absmax))
        u = torch.rand(xb.shape, generator=gen, device=x.device) if (self.stochastic and self.bits > 1) else None
        if self.bits == 1:  # scaled sign; stochastic flag does not apply
            codes, scale = (xb >= 0).to(torch.uint8), xb.abs().mean(1, keepdim=True)
        else:
            y = xb / safe * self.qmax
            q = torch.floor(y + u) if u is not None else torch.round(y)
            codes = (q.clamp(-self.qmax, self.qmax) + self.qmax).to(torch.uint8)
            scale = absmax / self.qmax
        per = 8 // self.bits
        codes = codes.view(-1, per).to(torch.int32)
        shifts = torch.arange(per, device=x.device, dtype=torch.int32) * self.bits
        packed = (codes << shifts).sum(1).to(torch.uint8)
        return torch.cat([scale.float().reshape(-1).contiguous().view(torch.uint8), packed])

    def decode(self, payload, numel):
        nb = self._nblocks(numel)
        scale = payload[: nb * 4].view(torch.float32).view(nb, 1)
        packed = payload[nb * 4 :].to(torch.int32)
        per = 8 // self.bits
        shifts = torch.arange(per, device=payload.device, dtype=torch.int32) * self.bits
        codes = ((packed[:, None] >> shifts) & (2**self.bits - 1)).reshape(nb, self.block).float()
        vals = (codes * 2 - 1) if self.bits == 1 else (codes - self.qmax)
        return (vals * scale).reshape(-1)[:numel]
