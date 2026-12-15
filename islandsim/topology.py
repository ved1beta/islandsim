"""Topologies decide which links a message crosses. They change timing only, never merge semantics.

Every island still receives every other island's message and merges it itself (see DESIGN.md
§3). A send is timed once as a multicast to all its destinations:

* ``mesh``: a direct unicast src->d to every destination, each on its own link queue.
* ``star``: a hub (``topology_hub``, default 0) acting as a reduce-and-broadcast server: the
  sender uploads the full payload to the hub (src->hub), and the hub forwards 1/(n-1) of it to
  each other island (hub->d). Over a round the n-1 forwarded shares add up to one full payload
  per downlink, which is what a hub that broadcasts the reduced result sends.
* ``ring``: the sender's share of a ring all-reduce: 2(n-1) sequential hops along the ring
  (src, src+1, ...), each nbytes/n; every destination has it when the last hop lands.
  Summed over the n senders of a round, each ring link carries 2(n-1)/n x nbytes, the same
  traffic as one ring all-reduce.
* ``butterfly``: the sender's share of recursive halving/doubling: hops to src^1, src^2, ...
  of nbytes/2, nbytes/4, ..., then the same hops in reverse. Needs n a power of two.

These are approximations: collectives are charged per sender rather than as one joint
operation, but links are shared FIFO queues, so concurrent sends do contend.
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
        if self.kind == "ring":  # independent of dst: the whole collective path from src
            chunk = -(-nbytes // n)
            return [((src + h) % n, (src + h + 1) % n, chunk) for h in range(2 * (n - 1))]
        # butterfly
        rounds = n.bit_length() - 1
        down = [(src, src ^ (1 << r), max(1, nbytes >> (r + 1))) for r in range(rounds)]
        return down + down[::-1]

    def transfer(self, nbytes: int, src: int, dst: int, now: float) -> Transfer:
        """A single unicast along ``hops`` (used for state transfers to a rejoining island)."""
        return self._path(self.hops(nbytes, src, dst), now)

    def _path(self, hops: list[tuple[int, int, int]], now: float) -> Transfer:
        t = now
        stalled, retries, ser = False, 0, 0.0
        for a, b, nb in hops:
            tr = self.link.sample_hop(nb, a, b, t)
            t += tr.duration_s
            stalled |= tr.stalled
            retries += tr.retries
            ser += tr.serialize_s
        return Transfer(t - now, stalled, retries, False, ser, len(hops))

    def multicast(self, nbytes: int, src: int, dsts: tuple[int, ...], now: float) -> dict[int, Transfer]:
        """Time one send to all ``dsts`` (see the module docstring)."""
        if not dsts:
            return {}
        if self.kind == "mesh":
            return {d: self.link.sample_hop(nbytes, src, d, now) for d in dsts}
        if self.kind == "star":
            share = max(1, -(-nbytes // max(1, self.n - 1)))
            out = {}
            if src == self.hub:
                up = Transfer(0.0, hops=0)
            else:
                up = self.link.sample_hop(nbytes, src, self.hub, now)
                if self.hub in dsts:
                    out[self.hub] = up
            for d in dsts:
                if d == self.hub:
                    continue
                down = self.link.sample_hop(share, self.hub, d, now + up.duration_s)
                out[d] = Transfer(up.duration_s + down.duration_s, up.stalled or down.stalled,
                                  up.retries + down.retries, False, up.serialize_s + down.serialize_s, up.hops + 1)
            return out
        tr = self._path(self.hops(nbytes, src, src), now)  # ring / butterfly: the sender's collective share
        return {d: tr for d in dsts}
