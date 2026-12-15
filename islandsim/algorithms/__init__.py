from islandsim.algorithms.base import IslandState, OuterAlgorithm, SendSpec
from islandsim.algorithms.ddp import DDP
from islandsim.algorithms.diloco import DiLoCo
from islandsim.algorithms.streaming_diloco import StreamingDiLoCo


def build_algorithm(name: str, params: dict, n_islands: int) -> OuterAlgorithm:
    if name in ("ddp", "single"):
        return DDP(n_islands, **params)
    if name == "diloco":
        return DiLoCo(n_islands, **params)
    if name == "streaming_diloco":
        return StreamingDiLoCo(n_islands, **params)
    raise ValueError(f"unknown algorithm {name!r}")


__all__ = ["IslandState", "OuterAlgorithm", "SendSpec", "build_algorithm"]
