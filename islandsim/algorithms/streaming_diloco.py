"""Streaming DiLoCo (Douillard et al. 2025, arXiv 2501.18512, Algorithm 2).

* The model is split into ``num_fragments`` fragments of transformer blocks. ``strided``
  (the paper's better choice) puts block b in fragment b % F; ``sequential`` puts contiguous
  blocks together. The token embedding goes with fragment 0, the final norm and LM head with
  fragment F-1 (the paper does not say where non-block parameters go).
* Fragment p syncs at steps t with (t - t_p) mod H == 0, t_p = p*H // F (staggered).
* Overlap: the round sent after step t is applied after step t + tau, while training continues.
* The outer step starts from the fragment's global params at its previous sync, not from the
  current local params: theta~ = OuterOpt(global_p, avg delta).
* Mixing: local_p <- alpha * local_p + (1 - alpha) * theta~ ; global_p <- theta~.

With one fragment, tau = 0 and alpha = 0 this is exactly DiLoCo (required test 3).
Defaults follow the paper: H=100, tau=1, alpha=0.5, outer lr 0.4, momentum 0.9 (Nesterov).
"""

from __future__ import annotations

import re

from islandsim.algorithms.base import SendSpec, copy_flat_into, flat_params
from islandsim.algorithms.diloco import DiLoCo

_BLOCK = re.compile(r"(?:^|\.)blocks\.(\d+)\.")


class StreamingDiLoCo(DiLoCo):
    name = "streaming_diloco"

    def __init__(self, n_islands: int, H: int = 100, num_fragments: int = 4, tau: int = 1, alpha: float = 0.5,
                 outer_lr: float = 0.4, outer_momentum: float = 0.9, nesterov: bool = True,
                 fragment_pattern: str = "strided"):
        super().__init__(n_islands, H, outer_lr, outer_momentum, nesterov)
        if num_fragments < 1 or num_fragments > H:
            raise ValueError("need 1 <= num_fragments <= H")
        if not 0 <= tau < H:
            raise ValueError("need 0 <= tau < H (a fragment's next send would precede its apply)")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if fragment_pattern not in ("strided", "sequential"):
            raise ValueError("fragment_pattern: strided | sequential")
        self.F, self.tau, self.alpha, self.pattern = num_fragments, tau, alpha, fragment_pattern
        self.offsets = [p * H // num_fragments for p in range(num_fragments)]

    def fragments(self, param_names):
        blocks = [int(m.group(1)) if (m := _BLOCK.search(n)) else None for n in param_names]
        n_layers = 1 + max((b for b in blocks if b is not None), default=-1)
        if n_layers < self.F:
            raise ValueError(f"{self.F} fragments but only {n_layers} transformer blocks")
        frags: list[list[int]] = [[] for _ in range(self.F)]
        seen_block = False
        for idx, b in enumerate(blocks):
            if b is None:
                frags[0 if not seen_block else self.F - 1].append(idx)
            else:
                seen_block = True
                p = b % self.F if self.pattern == "strided" else b * self.F // n_layers
                frags[p].append(idx)
        return frags

    def schedule(self, island, step):
        return [SendSpec(p, self.tau) for p, tp in enumerate(self.offsets)
                if step >= max(tp, 1) and (step - tp) % self.H == 0]

    def on_receive(self, state, fragment, origin_step, delta):
        new_global = self._outer_step(state, fragment, delta)
        params = self._frag_params(state, fragment)
        if self.alpha == 0.0:
            copy_flat_into(new_global, params)
        else:
            mixed = flat_params(params).mul_(self.alpha).add_(new_global, alpha=1.0 - self.alpha)
            copy_flat_into(mixed, params)
