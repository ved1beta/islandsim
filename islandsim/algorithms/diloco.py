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

    def on_receive(self, state, fragment, origin_step, delta):
        g, opt = state.data["global"][fragment], state.data["outer_opt"][fragment]
        g.grad = delta
        opt.step()
        g.grad = None
        copy_flat_into(g.data, self._frag_params(state, fragment))

    def global_params(self, state):
        return [g.data for g in state.data["global"]]
