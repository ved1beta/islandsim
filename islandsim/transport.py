"""Byte transports between island leaders (virtual mode). Timing never comes from here.

* ``LocalMailbox``: all islands live in one process (tiny/CPU runs and tests).
* ``GlooP2P``: one process per GPU; leaders exchange payloads point-to-point over gloo with
  CPU tensors, matched by tag = msg_id. Correctness first: v0 is not optimized.
"""

from __future__ import annotations

import torch
import torch.distributed as dist


class LocalMailbox:
    def __init__(self):
        self._box: dict[int, list] = {}  # msg_id -> [payload, receivers left]

    def send(self, msg_id: int, payload: torch.Tensor, src: int, dsts: tuple[int, ...]) -> None:
        if dsts:
            self._box[msg_id] = [payload, len(dsts)]

    def recv(self, msg_id: int, src: int, dst: int, nbytes: int, device: torch.device) -> torch.Tensor:
        entry = self._box[msg_id]
        entry[1] -= 1
        if entry[1] == 0:
            del self._box[msg_id]
        return entry[0].to(device)

    def finish(self) -> None:
        self._box.clear()


class GlooP2P:
    def __init__(self, leader_rank: dict[int, int], group: dist.ProcessGroup):
        self.leader_rank, self.group = leader_rank, group
        self._inflight: list[tuple[dist.Work, torch.Tensor]] = []

    def send(self, msg_id: int, payload: torch.Tensor, src: int, dsts: tuple[int, ...]) -> None:
        if not dsts:
            return
        cpu = payload.detach().to("cpu").contiguous()
        for d in dsts:
            self._inflight.append((dist.isend(cpu, dst=self.leader_rank[d], group=self.group, tag=msg_id), cpu))
        self._inflight = [(w, t) for w, t in self._inflight if not w.is_completed()]

    def recv(self, msg_id: int, src: int, dst: int, nbytes: int, device: torch.device) -> torch.Tensor:
        buf = torch.empty(nbytes, dtype=torch.uint8)
        dist.recv(buf, src=self.leader_rank[src], group=self.group, tag=msg_id)
        return buf.to(device)

    def finish(self) -> None:
        for w, _ in self._inflight:
            w.wait()
        self._inflight.clear()
