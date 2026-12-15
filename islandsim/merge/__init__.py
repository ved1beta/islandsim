from islandsim.merge.base import ApplyContext, Delivery, Include, MergePolicy, Wait
from islandsim.merge.drop_late import DropLate
from islandsim.merge.sync_wait import SyncWait
from islandsim.merge.token_weighted import TokenWeighted

_POLICIES = {"sync_wait": SyncWait, "drop_late": DropLate, "token_weighted": TokenWeighted}


def build_merge_policy(name: str, params: dict) -> MergePolicy:
    if name not in _POLICIES:
        raise ValueError(f"unknown merge policy {name!r} (choose from {sorted(_POLICIES)})")
    return _POLICIES[name](**params)


__all__ = ["ApplyContext", "Delivery", "Include", "MergePolicy", "Wait", "SyncWait", "DropLate", "TokenWeighted",
           "build_merge_policy"]
