from islandsim.merge.base import ApplyContext, Include, MergePolicy, Wait


class SyncWait(MergePolicy):
    """Block until every expected island's message for this round has arrived; equal weights.

    This is DiLoCo's all-reduce semantics: the quality upper bound and the goodput lower bound.
    """

    name = "sync_wait"

    def decide(self, ctx: ApplyContext):
        got = {d.src: d for d in ctx.round_deliveries}
        if any(s not in got for s in ctx.expected_srcs):
            return Wait(None)
        ds = sorted((got[s] for s in ctx.expected_srcs), key=lambda d: d.src)
        resume = max([ctx.local_time] + [d.arrival_time for d in ds])
        return Include(tuple(d.msg_id for d in ds), tuple(1.0 / len(ds) for _ in ds), resume)
