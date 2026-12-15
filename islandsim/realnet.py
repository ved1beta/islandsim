"""Real mode (M5, minimal): payload bytes cross local TCP sockets between island leaders.

``TcpTransport`` has the same interface as the virtual transports (``send``, ``recv``,
``finish``), so nothing above the link layer knows which mode it runs in. Each directed link is
one TCP connection driven by a sender thread that reproduces the link model's behaviour with
real bytes:

* FIFO per link (one message at a time on the wire, as in the model's link queue);
* a stall, if drawn, holds the connection for ``stall.duration_s`` + one RTT before sending;
* bytes are paced by a token bucket at the link's effective bandwidth (Mathis bound included);
* the receiver holds a fully received message for ``rtt/2 + jitter`` before releasing it
  (a delay line: latency and jitter overlap with the next message's bytes, as in the model).

Jitter and stall draws come from a ``LinkModel`` with the run's seed, so the k-th message on a
link draws the same jitter and stall as in the virtual timeline. What differs is everything the
model leaves out: syscalls, Python pacing granularity, loopback TCP behaviour, and the real
(not simulated) spacing between sends. The virtual timeline still decides the op order and every
merge decision; real mode measures, it does not steer (see DESIGN.md).

``islandsim linkbench`` sends test messages over one shaped link and compares the measured
durations with the link model's: the M5 checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import socket
import statistics
import struct
import threading
import time

import numpy as np
import torch

from islandsim.link import LinkModel

_HDR = struct.Struct("!qiiqdd")  # msg_id, src, dst, nbytes, t_enqueue, delay_s
_CHUNK = 1 << 16


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], min(n - got, 1 << 20))
        if k == 0:
            raise ConnectionError("peer closed")
        got += k
    return bytes(buf)


class _Sender(threading.Thread):
    def __init__(self, transport: "TcpTransport", src: int, dst: int):
        super().__init__(daemon=True, name=f"islandsim-send-{src}>{dst}")
        self.t, self.src, self.dst = transport, src, dst
        self.q: queue.Queue = queue.Queue()
        self.sock = None
        self.error: BaseException | None = None

    def _connect(self) -> socket.socket:
        port = self.t.port_base + self.dst
        for _ in range(600):
            try:
                s = socket.create_connection(("127.0.0.1", port), timeout=5)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.settimeout(None)
                return s
            except OSError:
                time.sleep(0.05)
        raise ConnectionError(f"cannot reach island {self.dst} on port {port}")

    def run(self) -> None:
        try:
            self.sock = self._connect()
            while True:
                item = self.q.get()
                if item is None:
                    return
                msg_id, data, t_enq = item
                st = self.t.link.state[(self.src, self.dst)]
                p = st.params
                # Same three draws per transfer, same order as LinkModel.sample_hop.
                u_stall = st.rng.random()
                from islandsim.link import sample_jitter_s

                jit = sample_jitter_s(p.jitter, st.rng)
                st.rng.random()
                if u_stall < p.stall.prob:
                    time.sleep(p.stall.duration_s + p.rtt_ms / 1e3)
                delay = p.rtt_ms / 2e3 + jit
                self.sock.sendall(_HDR.pack(msg_id, self.src, self.dst, len(data), t_enq, delay))
                rate = p.effective_bps()
                t0 = time.monotonic()
                mv = memoryview(data)
                # ~1 ms of bytes per chunk: fine-grained pacing without per-chunk overhead at high rates
                chunk = _CHUNK if math.isinf(rate) else int(min(1 << 22, max(_CHUNK, rate * 1e-3)))
                for off in range(0, len(data), chunk):
                    if not math.isinf(rate):  # a chunk leaves once the bucket holds enough tokens for it
                        lag = t0 + (off + min(chunk, len(data) - off)) / rate - time.monotonic()
                        if lag > 0:
                            time.sleep(lag)
                    self.sock.sendall(mv[off:off + chunk])
        except BaseException as e:  # surfaced in finish()/recv()
            self.error = e


class TcpTransport:
    """Shaped TCP between island leaders on 127.0.0.1 (port_base + island)."""

    def __init__(self, my_islands: list[int], n_islands: int, links: dict, port_base: int, seed: int):
        self.my, self.n, self.port_base = list(my_islands), n_islands, port_base
        self.link = LinkModel(links, n_islands, seed)
        self.cv = threading.Condition()
        self.box: dict[tuple[int, int], tuple[bytes, float, float, int]] = {}  # (msg_id, dst) -> data, avail, t_enq, src
        self.records: list[dict] = []
        self.senders: dict[tuple[int, int], _Sender] = {}
        self.servers: list[socket.socket] = []
        self.threads: list[threading.Thread] = []
        self.closing = False
        for i in self.my:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", port_base + i))
            srv.listen(n_islands)
            self.servers.append(srv)
            th = threading.Thread(target=self._accept, args=(srv,), daemon=True, name=f"islandsim-accept-{i}")
            th.start()
            self.threads.append(th)

    def _accept(self, srv: socket.socket) -> None:
        while not self.closing:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            th = threading.Thread(target=self._serve, args=(conn,), daemon=True)
            th.start()
            self.threads.append(th)

    def _serve(self, conn: socket.socket) -> None:
        try:
            while True:
                hdr = _recv_exact(conn, _HDR.size)
                msg_id, src, dst, nbytes, t_enq, delay = _HDR.unpack(hdr)
                data = _recv_exact(conn, nbytes)
                avail = time.monotonic() + delay
                with self.cv:
                    self.box[(msg_id, dst)] = (data, avail, t_enq, src)
                    self.cv.notify_all()
        except (ConnectionError, OSError):
            return
        finally:
            conn.close()

    def _sender(self, src: int, dst: int) -> _Sender:
        s = self.senders.get((src, dst))
        if s is None:
            s = self.senders[(src, dst)] = _Sender(self, src, dst)
            s.start()
        return s

    def send(self, msg_id: int, payload: torch.Tensor, src: int, dsts: tuple[int, ...]) -> None:
        if not dsts:
            return
        data = payload.detach().to("cpu").contiguous().numpy().tobytes()
        t = time.monotonic()
        for d in dsts:
            self._sender(src, d).q.put((msg_id, data, t))

    def recv(self, msg_id: int, src: int, dst: int, nbytes: int, device: torch.device) -> torch.Tensor:
        key = (msg_id, dst)
        with self.cv:
            while key not in self.box:
                for s in self.senders.values():
                    if s.error:
                        raise RuntimeError(f"sender {s.name} failed") from s.error
                self.cv.wait(timeout=1.0)
            data, avail, t_enq, s_src = self.box.pop(key)
        lag = avail - time.monotonic()
        if lag > 0:
            time.sleep(lag)
        assert len(data) == nbytes and s_src == src, (len(data), nbytes, s_src, src)
        self.records.append({"msg_id": msg_id, "src": src, "dst": dst, "nbytes": nbytes,
                             "measured_s": avail - t_enq})
        return torch.from_numpy(np.frombuffer(data, dtype=np.uint8).copy()).to(device)

    def measured(self) -> list[dict]:
        return list(self.records)

    def finish(self) -> None:
        for s in self.senders.values():
            s.q.put(None)
        for s in self.senders.values():
            s.join(timeout=600)
            if s.error:
                raise RuntimeError(f"sender {s.name} failed") from s.error
            if s.sock is not None:
                s.sock.close()
        self.closing = True
        for srv in self.servers:
            srv.close()


# ------------------------------------------------------------------------------------------
# linkbench: measured transfers vs the link model (M5 checkpoint)
# ------------------------------------------------------------------------------------------

BENCH_CONFIGS = [
    {"name": "1G_20ms_10MB", "nbytes": 10_000_000, "link": {"bandwidth_gbps": 1, "rtt_ms": 20}},
    {"name": "100M_150ms_5MB_jitter", "nbytes": 5_000_000,
     "link": {"bandwidth_gbps": 0.1, "rtt_ms": 150, "jitter": {"dist": "lognormal", "median_ms": 10, "sigma": 0.8}}},
    {"name": "5G_50ms_100MB", "nbytes": 100_000_000, "link": {"bandwidth_gbps": 5, "rtt_ms": 50}},
    {"name": "500M_80ms_loss1e-5_x4_20MB", "nbytes": 20_000_000,
     "link": {"bandwidth_gbps": 0.5, "rtt_ms": 80, "loss_rate": 1e-5, "streams": 4}},
    {"name": "1G_30ms_stall50%_1MB", "nbytes": 1_000_000,
     "link": {"bandwidth_gbps": 1, "rtt_ms": 30, "stall": {"prob": 0.5, "duration_s": 0.5}}},
    {"name": "25G_150ms_200MB", "nbytes": 200_000_000, "link": {"bandwidth_gbps": 25, "rtt_ms": 150}},
]


def bench(cfg: dict, count: int, port_base: int, seed: int = 0) -> dict:
    links = {"default": cfg["link"]}
    model = LinkModel(links, 2, seed)
    tr = TcpTransport([0, 1], 2, links, port_base, seed)
    payload = torch.randint(0, 256, (cfg["nbytes"],), dtype=torch.uint8)
    rows = []
    t_model = 0.0
    try:
        for k in range(count):  # one message at a time: no queueing in either
            mt = model.sample_hop(cfg["nbytes"], 0, 1, t_model)
            t_model += mt.duration_s + 1000.0
            tr.send(k, payload, 0, (1,))
            out = tr.recv(k, 0, 1, cfg["nbytes"], torch.device("cpu"))
            assert torch.equal(out, payload)
            rows.append({"model_s": mt.duration_s, "measured_s": tr.records[-1]["measured_s"], "stalled": mt.stalled})
    finally:
        tr.finish()
    ratios = [r["measured_s"] / r["model_s"] for r in rows]
    return {"name": cfg["name"], "nbytes": cfg["nbytes"], "count": count,
            "model_mean_s": statistics.fmean(r["model_s"] for r in rows),
            "measured_mean_s": statistics.fmean(r["measured_s"] for r in rows),
            "ratio_mean": statistics.fmean(ratios), "ratio_min": min(ratios), "ratio_max": max(ratios),
            "all_within_20pct": all(abs(r - 1) <= 0.2 for r in ratios), "rows": rows}


def linkbench_main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="islandsim linkbench")
    ap.add_argument("--count", type=int, default=5)
    ap.add_argument("--port-base", type=int, default=29800)
    ap.add_argument("--only", default=None, help="comma-separated config names")
    ap.add_argument("--out", default=None, help="write results JSON here")
    args = ap.parse_args(argv)
    cfgs = [c for c in BENCH_CONFIGS if not args.only or c["name"] in args.only.split(",")]
    results = []
    print("| config | bytes | model mean (s) | measured mean (s) | measured/model mean [min, max] | all within 20% |")
    print("|---|---|---|---|---|---|")
    for j, c in enumerate(cfgs):
        r = bench(c, args.count, args.port_base + 10 * j)
        results.append(r)
        print(f"| {r['name']} | {r['nbytes'] / 1e6:.0f} MB | {r['model_mean_s']:.4f} | {r['measured_mean_s']:.4f} "
              f"| {r['ratio_mean']:.3f} [{r['ratio_min']:.3f}, {r['ratio_max']:.3f}] | {r['all_within_20pct']} |",
              flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
