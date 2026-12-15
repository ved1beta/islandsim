import math

from islandsim.merge.base import Include, MergePolicy, Wait
from islandsim.merge.drop_late import _deadline_round


class TokenWeighted(MergePolicy):
    """Weight each pseudo-gradient by the tokens its island processed since its previous send.

    Same deadline rule as drop_late (default: wait for everyone). With ``include_late``, late
    messages of *earlier* rounds of the same fragment that have arrived by the resume time are
    folded in too (stale contributions), still weighted by tokens. Weights sum to 1.
    """

    name = "token_weighted"

    def __init__(self, deadline_s: float = math.inf, include_late: bool = False):
        self.deadline_s = float(deadline_s)
        self.include_late = include_late
        self.uses_late = include_late
        self.waits_for_all = math.isinf(self.deadline_s)

    def decide(self, ctx):
        r = _deadline_round(ctx, self.deadline_s)
        if isinstance(r, Wait):
            return r
        inc, resume = r
        if self.include_late:
            late = sorted((d for d in ctx.other_pending if d.fragment == ctx.fragment
                           and d.origin_step < ctx.origin_step and d.arrival_time <= resume),
                          key=lambda d: (d.origin_step, d.src))
            inc = inc + late
        tot = sum(d.tokens for d in inc)
        if tot <= 0:
            w = tuple(1.0 / len(inc) for _ in inc)
        else:
            w = tuple(d.tokens / tot for d in inc)
        return Include(tuple(d.msg_id for d in inc), w, resume)
