from islandsim.algorithms.base import IslandState, OuterAlgorithm, SendSpec
from islandsim.algorithms.ddp import DDP
from islandsim.algorithms.diloco import DiLoCo


def build_algorithm(name: str, params: dict, n_islands: int) -> OuterAlgorithm:
    if name in ("ddp", "single"):
        return DDP(n_islands, **params)
    if name == "diloco":
        return DiLoCo(n_islands, **params)
    if name == "streaming_diloco":
        raise NotImplementedError("streaming_diloco arrives in M4")
    raise ValueError(f"unknown algorithm {name!r}")


__all__ = ["IslandState", "OuterAlgorithm", "SendSpec", "build_algorithm"]
