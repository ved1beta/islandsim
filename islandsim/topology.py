"""Topologies decide which links a message crosses. They change timing only, never merge semantics.

Every island still receives every other island's message and merges it itself (see DESIGN.md
§3); the topology says how long that takes:

* ``mesh``: one direct hop src->dst.
* ``star``: through a hub island (``hub``, default 0), store-and-forward of the full payload:
  src->hub->dst. Messages to or from the hub take one hop.
* ``ring``: charged as a ring all-reduce started by the sender: 2(n-1) sequential hops along
  the ring (src, src+1, ...), each carrying nbytes/n.
* ``butterfly``: charged as recursive halving/doubling: log2(n) hops of nbytes/2, nbytes/4, ...
  to partners src^1, src^2, ..., then the same hops in reverse. Needs n a power of two.

Ring and butterfly are approximations: each message is charged a full collective along the
sender's links, but links are shared queues, so contention between concurrent messages shows up.
"""

from __future__ import annotations

from islandsim.link import LinkModel, Transfer


class Topology:
    def __init__(self, kind: str, n_islands: int, link: LinkModel, hub: int = 0):
        if kind == "butterfly" and n_islands & (n_islands - 1):
            raise ValueError(f"butterfly topology needs a power-of-two island count, got {n_islands}")
        if kind not in ("mesh", "star", "ring", "butterfly"):
            raise ValueError(f"unknown topology {kind!r}")
        if not 0 <= hub < n_islands:
            raise ValueError(f"hub {hub} out of range")
        self.kind, self.n, self.link, self.hub = kind, n_islands, link, hub

    def hops(self, nbytes: int, src: int, dst: int) -> list[tuple[int, int, int]]:
        """(from, to, bytes) hops for one message, in order."""
        n = self.n
        if self.kind == "mesh":
            return [(src, dst, nbytes)]
        if self.kind == "star":
            if self.hub in (src, dst):
                return [(src, dst, nbytes)]
            return [(src, self.hub, nbytes), (self.hub, dst, nbytes)]
        if self.kind == "ring":
            chunk = -(-nbytes // n)
            return [((src + h) % n, (src + h + 1) % n, chunk) for h in range(2 * (n - 1))]
        # butterfly
        rounds = n.bit_length() - 1
        down = [(src, src ^ (1 << r), max(1, nbytes >> (r + 1))) for r in range(rounds)]
        return down + down[::-1]

    def transfer(self, nbytes: int, src: int, dst: int, now: float) -> Transfer:
        t = now
        stalled, retries, ser = False, 0, 0.0
        hops = self.hops(nbytes, src, dst)
        for a, b, nb in hops:
            tr = self.link.sample_hop(nb, a, b, t)
            t += tr.duration_s
            stalled |= tr.stalled
            retries += tr.retries
            ser += tr.serialize_s
        return Transfer(t - now, stalled, retries, False, ser, len(hops))
