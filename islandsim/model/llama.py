"""Minimal Llama-style decoder: RMSNorm, RoPE, SwiGLU, no biases, SDPA attention."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from islandsim.config.schema import ModelConfig

# (d_model, n_layers, n_heads, ffn_dim). Counts with untied 32k-vocab embeddings:
# tiny ~23M, 150M ~148M, 400M ~393M, 1B ~1.0B (checked in tests/test_model.py).
PRESETS: dict[str, tuple[int, int, int, int]] = {
    "tiny": (256, 8, 4, 704),
    "150M": (768, 12, 12, 2560),
    "400M": (1024, 24, 16, 3072),
    "1B": (2048, 16, 16, 6144),
}


@dataclass(frozen=True)
class LlamaArgs:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    ffn_dim: int
    max_seq_len: int
    rope_theta: float
    tie_embeddings: bool
    init_std: float

    @classmethod
    def from_config(cls, cfg: ModelConfig, vocab_size: int) -> "LlamaArgs":
        base = PRESETS.get(cfg.size, (None, None, None, None))
        d, n_l, n_h, ffn = (
            cfg.d_model or base[0],
            cfg.n_layers or base[1],
            cfg.n_heads or base[2],
            cfg.ffn_dim or base[3],
        )
        if None in (d, n_l, n_h, ffn):
            raise ValueError("size=custom requires d_model, n_layers, n_heads and ffn_dim")
        if d % n_h:
            raise ValueError(f"d_model {d} not divisible by n_heads {n_h}")
        return cls(vocab_size, d, n_l, n_h, ffn, cfg.max_seq_len, cfg.rope_theta, cfg.tie_embeddings, cfg.init_std)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


def rope_cache(seq_len: int, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    freqs = torch.outer(torch.arange(seq_len, dtype=torch.float32), inv)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, Dh); rotate interleaved halves (GPT-NeoX / HF Llama layout)
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    cos, sin = cos[None, None].to(x.dtype), sin[None, None].to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class Attention(nn.Module):
    def __init__(self, a: LlamaArgs):
        super().__init__()
        self.n_heads, self.head_dim = a.n_heads, a.d_model // a.n_heads
        self.qkv = nn.Linear(a.d_model, 3 * a.d_model, bias=False)
        self.out = nn.Linear(a.d_model, a.d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, T, C))


class SwiGLU(nn.Module):
    def __init__(self, a: LlamaArgs):
        super().__init__()
        self.gate_up = nn.Linear(a.d_model, 2 * a.ffn_dim, bias=False)
        self.down = nn.Linear(a.ffn_dim, a.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class Block(nn.Module):
    def __init__(self, a: LlamaArgs):
        super().__init__()
        self.attn_norm, self.attn = RMSNorm(a.d_model), Attention(a)
        self.mlp_norm, self.mlp = RMSNorm(a.d_model), SwiGLU(a)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        return x + self.mlp(self.mlp_norm(x))


class Llama(nn.Module):
    def __init__(self, a: LlamaArgs):
        super().__init__()
        self.args = a
        self.embed = nn.Embedding(a.vocab_size, a.d_model)
        self.blocks = nn.ModuleList(Block(a) for _ in range(a.n_layers))
        self.norm = RMSNorm(a.d_model)
        self.lm_head = nn.Linear(a.d_model, a.vocab_size, bias=False)
        if a.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        cos, sin = rope_cache(a.max_seq_len, a.d_model // a.n_heads, a.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """GPT-2 style init: N(0, std); residual output projections scaled by 1/sqrt(2L)."""
        std = self.args.init_std
        for name, p in self.named_parameters():
            if p.dim() == 1:
                nn.init.ones_(p)
            elif name.endswith(("attn.out.weight", "mlp.down.weight")):
                nn.init.normal_(p, 0.0, std / math.sqrt(2 * self.args.n_layers))
            else:
                nn.init.normal_(p, 0.0, std)

    def num_params(self, exclude_embeddings: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        return n - self.embed.weight.numel() if exclude_embeddings else n

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        T = idx.shape[1]
        if T > self.args.max_seq_len:
            raise ValueError(f"sequence length {T} > max_seq_len {self.args.max_seq_len}")
        x = self.embed(idx)
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        for blk in self.blocks:
            x = blk(x, cos, sin)
        logits = self.lm_head(self.norm(x))
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


def build_model(cfg: ModelConfig, vocab_size: int, seed: int) -> Llama:
    """Build a model with a deterministic init that depends only on ``seed``."""
    g_state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    model = Llama(LlamaArgs.from_config(cfg, vocab_size))
    torch.random.set_rng_state(g_state)
    return model
