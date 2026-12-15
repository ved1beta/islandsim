from islandsim.compress.base import Compressor
from islandsim.compress.cast import CastCompressor
from islandsim.compress.intk import IntKCompressor


def build_compressor(name: str, params: dict) -> Compressor:
    if name in ("identity", "fp16", "bf16"):
        return CastCompressor(name, **params)
    if name == "intk":
        return IntKCompressor(**params)
    raise ValueError(f"unknown compressor {name!r}")


__all__ = ["Compressor", "CastCompressor", "IntKCompressor", "build_compressor"]
