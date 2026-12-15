import math

from islandsim.merge.base import ApplyContext, Delivery, Include, MergePolicy, Wait


def _deadline_round(ctx: ApplyContext, deadline_s: float) -> tuple[list[Delivery], float] | Wait:
    """Messages of this round that arrive by ``local_time + deadline_s``, and the resume time.

    Waits (up to the deadline) while an expected island has not sent yet. The island's own
    message is always on time.
    """
    deadline = ctx.local_time + deadline_s
    known = {d.src: d for d in ctx.round_deliveries}
    if any(s not in known for s in ctx.expected_srcs) and ctx.now < deadline:
        return Wait(None if math.isinf(deadline) else deadline)
    inc = sorted((known[s] for s in ctx.expected_srcs if s in known and known[s].arrival_time <= deadline),
                 key=lambda d: d.src)
    if len(inc) == len(ctx.expected_srcs):
        resume = max([ctx.local_time] + [d.arrival_time for d in inc])
    else:
        resume = deadline  # waited the full deadline for the missing ones
    return inc, resume


class DropLate(MergePolicy):
    """Wait at most ``deadline_s`` (simulated seconds after reaching the apply point) for this
    round's messages; apply the ones that made it, equally weighted, and drop the rest.

    ``deadline_s: 0`` never blocks; ``deadline_s: .inf`` is sync_wait.
    """

    name = "drop_late"

    def __init__(self, deadline_s: float = 0.0):
        if deadline_s < 0:
            raise ValueError("deadline_s must be >= 0")
        self.deadline_s = float(deadline_s)
        self.waits_for_all = math.isinf(self.deadline_s)

    def decide(self, ctx):
        r = _deadline_round(ctx, self.deadline_s)
        if isinstance(r, Wait):
            return r
        inc, resume = r
        return Include(tuple(d.msg_id for d in inc), tuple(1.0 / len(inc) for _ in inc), resume)
