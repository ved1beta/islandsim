from islandsim.algorithms.base import OuterAlgorithm


class DDP(OuterAlgorithm):
    """Baseline: one island spanning all GPUs, plain data parallel, no outer loop.

    Gradients are averaged every step inside the island (``Island.dp_group``). ``single`` is the
    same thing with one GPU.
    """

    name = "ddp"

    def __init__(self, n_islands: int):
        if n_islands != 1:
            raise ValueError("ddp needs exactly one island (list all GPUs in it)")
        super().__init__(n_islands)

    def schedule(self, island, step):
        return []
