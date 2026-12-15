from islandsim.merge.base import ApplyContext, Delivery, Include, MergePolicy, Wait
from islandsim.merge.sync_wait import SyncWait


def build_merge_policy(name: str, params: dict) -> MergePolicy:
    if name == "sync_wait":
        return SyncWait(**params)
    if name in ("drop_late", "token_weighted"):
        raise NotImplementedError(f"merge policy {name!r} arrives in M3")
    raise ValueError(f"unknown merge policy {name!r}")


__all__ = ["ApplyContext", "Delivery", "Include", "MergePolicy", "Wait", "SyncWait", "build_merge_policy"]
