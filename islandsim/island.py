"""One island: its model replica, inner optimizer, LR schedule and local step loop.

An island knows nothing about time, links or other islands. Outer algorithms (M2+) read and
write ``island.model`` parameters between inner steps.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.distributed as dist

from islandsim.config.schema import TrainConfig
from islandsim.data.loader import WindowSampler, eval_batches
from islandsim.model.llama import Llama


def resolve_device(pref: str) -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")  # MPS is opt-in: its kernels are not bit-deterministic across runs


def autocast_ctx(device: torch.device, precision: str):
    use_bf16 = precision == "bf16" or (precision == "auto" and device.type == "cuda")
    return torch.autocast(device.type, dtype=torch.bfloat16) if use_bf16 else nullcontext()


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Linear warmup, then cosine decay to ``min_lr_ratio * lr`` at ``total_steps``.

    ``step`` is the number of optimizer steps already taken (0-based), matching HF's
    ``get_cosine_schedule_with_warmup`` that OpenDiLoCo uses.
    """
    if step < cfg.warmup_steps:
        return cfg.lr * step / max(1, cfg.warmup_steps)
    progress = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.total_steps - cfg.warmup_steps))
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


@dataclass
class StepStats:
    loss: float
    tokens: int
    lr: float
    grad_norm: float


class Island:
    """A data-parallel group of ranks training one model replica with AdamW.

    In M1 there is one rank per island. ``dp_group`` (M2) is the island's intra-island process
    group; gradients are averaged over it after accumulation.
    """

    def __init__(
        self,
        island_id: int,
        model: Llama,
        cfg: TrainConfig,
        sampler: WindowSampler,
        device: torch.device,
        seqs_per_step_per_rank: int,
        dp_group: dist.ProcessGroup | None = None,
    ):
        if seqs_per_step_per_rank % cfg.micro_batch_seqs:
            raise ValueError(
                f"per-rank batch {seqs_per_step_per_rank} not divisible by micro_batch_seqs {cfg.micro_batch_seqs}"
            )
        self.id, self.cfg, self.sampler, self.device, self.dp_group = island_id, cfg, sampler, device, dp_group
        self.model = model.to(device)
        self.grad_accum = seqs_per_step_per_rank // cfg.micro_batch_seqs
        self.tokens_per_step_per_rank = seqs_per_step_per_rank * cfg.seq_len
        # Weight decay on every parameter, norms included, exactly as OpenDiLoCo does.
        self.opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            betas=cfg.betas,
            fused=device.type == "cuda",
        )
        self.step = 0  # optimizer steps taken
        self._fwd = torch.compile(self.model) if cfg.compile else self.model

    def inner_step(self) -> StepStats:
        lr = lr_at(self.step, self.cfg)
        for g in self.opt.param_groups:
            g["lr"] = lr
        self.model.train()
        loss_sum = torch.zeros((), device=self.device)
        for _ in range(self.grad_accum):
            x, y = self.sampler.next()
            x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
            with autocast_ctx(self.device, self.cfg.precision):
                _, loss = self._fwd(x, y)
            (loss / self.grad_accum).backward()
            loss_sum += loss.detach()
        if self.dp_group is not None:
            for p in self.model.parameters():
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, group=self.dp_group)
            dist.all_reduce(loss_sum, op=dist.ReduceOp.AVG, group=self.dp_group)
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.step += 1
        world = 1 if self.dp_group is None else dist.get_world_size(self.dp_group)
        return StepStats(float(loss_sum) / self.grad_accum, self.tokens_per_step_per_rank * world, lr, float(gn))

    # ---- rejoin: inner AdamW state as one flat fp32 tensor [exp_avg..., exp_avg_sq..., step] ----
    def inner_state_numel(self) -> int:
        return 2 * sum(p.numel() for p in self.model.parameters()) + 1

    @torch.no_grad()
    def export_inner(self) -> torch.Tensor:
        params = list(self.model.parameters())
        avg, sq, step = [], [], 0.0
        for p in params:
            st = self.opt.state.get(p, {})
            avg.append(st["exp_avg"].reshape(-1).float() if "exp_avg" in st else torch.zeros(p.numel(), device=p.device))
            sq.append(st["exp_avg_sq"].reshape(-1).float() if "exp_avg_sq" in st else torch.zeros(p.numel(), device=p.device))
            if "step" in st:
                step = float(st["step"])
        return torch.cat(avg + sq + [torch.tensor([step], device=params[0].device)])

    @torch.no_grad()
    def import_inner(self, flat: torch.Tensor, step: int) -> None:
        """Load a donor's AdamW moments and set the LR-schedule position to ``step``."""
        params = list(self.model.parameters())
        n_tot = sum(p.numel() for p in params)
        adam_step = float(flat[-1])
        fused = bool(self.opt.param_groups[0].get("fused"))
        o = 0
        for p in params:
            n = p.numel()
            self.opt.state[p] = {
                "step": torch.tensor(adam_step, dtype=torch.float32, device=p.device if fused else "cpu"),
                "exp_avg": flat[o:o + n].view_as(p).to(p.device, p.dtype).clone(),
                "exp_avg_sq": flat[n_tot + o:n_tot + o + n].view_as(p).to(p.device, p.dtype).clone(),
            }
            o += n
        self.step = step

    @torch.no_grad()
    def evaluate(self, val, n_seqs: int) -> float:
        """Mean per-token loss (nats) on the fixed held-out windows."""
        self.model.eval()
        tot, n = 0.0, 0
        for x, y in eval_batches(val, self.cfg.seq_len, n_seqs, self.cfg.micro_batch_seqs):
            x, y = x.to(self.device), y.to(self.device)
            with autocast_ctx(self.device, self.cfg.precision):
                _, loss = self._fwd(x, y)
            tot += float(loss) * y.numel()
            n += y.numel()
        self.model.train()
        return tot / n
