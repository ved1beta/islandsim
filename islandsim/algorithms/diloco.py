"""DiLoCo (Douillard et al. 2023), following OpenDiLoCo's pure-torch outer step:

    delta  = global - local            (pseudo-gradient, fp32)
    avg    = merge(deltas from islands) (all-reduce AVG under sync_wait)
    global = OuterSGD(global, grad=avg) (Nesterov, lr 0.7, momentum 0.9)
    local  = global
"""

from __future__ import annotations

import torch

from islandsim.algorithms.base import IslandState, OuterAlgorithm, SendSpec, copy_flat_into, flat_params


class DiLoCo(OuterAlgorithm):
    name = "diloco"

    def __init__(self, n_islands: int, H: int = 50, outer_lr: float = 0.7, outer_momentum: float = 0.9,
                 nesterov: bool = True):
        super().__init__(n_islands)
        if H < 1:
            raise ValueError("H must be >= 1")
        self.H, self.outer_lr, self.outer_momentum = H, outer_lr, outer_momentum
        self.nesterov = nesterov and outer_momentum > 0  # torch rejects nesterov with momentum 0

    def schedule(self, island, step):
        return [SendSpec(0, 0)] if step % self.H == 0 else []

    def _frag_params(self, state, fragment):
        params = list(state.island.model.parameters())
        return [params[i] for i in state.data["frags"][fragment]]

    def init_island(self, state, frags):
        state.data["frags"] = frags
        state.data["global"], state.data["outer_opt"] = [], []
        for f in range(len(frags)):
            g = torch.nn.Parameter(flat_params(self._frag_params(state, f)), requires_grad=False)
            state.data["global"].append(g)
            state.data["outer_opt"].append(
                torch.optim.SGD([g], lr=self.outer_lr, momentum=self.outer_momentum, nesterov=self.nesterov))

    def outgoing(self, state, fragment):
        return state.data["global"][fragment].data - flat_params(self._frag_params(state, fragment))

    def _outer_step(self, state, fragment, delta) -> torch.Tensor:
        g, opt = state.data["global"][fragment], state.data["outer_opt"][fragment]
        g.grad = delta
        opt.step()
        g.grad = None
        return g.data

    def on_receive(self, state, fragment, origin_step, delta):
        copy_flat_into(self._outer_step(state, fragment, delta), self._frag_params(state, fragment))

    def global_params(self, state):
        return [g.data for g in state.data["global"]]

    # ---- rejoin: [global, momentum] per fragment. A missing momentum buffer is exported as zeros,
    # which is equivalent: torch SGD's first step sets buf = grad, and 0.9*0 + grad == grad.
    def state_numel(self, frag_numel):
        return 2 * sum(frag_numel)

    def export_state(self, state):
        parts = []
        for g, opt in zip(state.data["global"], state.data["outer_opt"]):
            buf = opt.state.get(g, {}).get("momentum_buffer") if self.outer_momentum > 0 else None
            parts += [g.data.reshape(-1), (buf if buf is not None else torch.zeros_like(g.data)).reshape(-1)]
        return torch.cat(parts)

    def import_state(self, state, flat):
        o = 0
        for f, (g, opt) in enumerate(zip(state.data["global"], state.data["outer_opt"])):
            n = g.numel()
            g.data.copy_(flat[o:o + n])
            if self.outer_momentum > 0:
                opt.state[g]["momentum_buffer"] = flat[o + n:o + 2 * n].to(g.device).clone()
            o += 2 * n
            copy_flat_into(g.data, self._frag_params(state, f))
