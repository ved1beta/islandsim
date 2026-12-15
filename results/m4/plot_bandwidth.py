"""Plot communication-blocked fraction vs link bandwidth (results/m4/m4_bandwidth_dry + tau_dry)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).parent
fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
for name, label, style in [("diloco", "DiLoCo H=100", "o-"), ("streaming", "Streaming, tau=1", "s-"),
                           ("streaming_int4", "Streaming, tau=1, int4", "^-")]:
    pts = []
    for d in (root / "m4_bandwidth_dry").glob(f"{name}-bandwidth_gbps*"):
        if d.name.split("-bandwidth")[0] != name:
            continue
        f = json.loads((d / "final_eval.json").read_text())
        pts.append((float(d.name.split("gbps")[1]), 100 * f["comm_blocked_frac"]))
    pts.sort()
    ax.plot([p[0] for p in pts], [p[1] for p in pts], style, ms=4, lw=1.6, label=label)
tau = sorted((int(d.name.split("tau")[1].split("_")[0]), 100 * json.loads((d / "final_eval.json").read_text())["comm_blocked_frac"])
             for d in (root / "tau_dry").glob("streaming_tau*_bw1"))
for t, v in tau:
    if t > 1:
        ax.plot([1], [v], "D", ms=5, color="#7a5195")
        ax.annotate(f"tau={t}", (1, v), textcoords="offset points", xytext=(6, -3), fontsize=7)
ax.set_xscale("log")
ax.set_xlabel("link bandwidth (Gbit/s), RTT 150 ms")
ax.set_ylabel("simulated time blocked on communication (%)")
ax.set_title("150M, 2 islands x 4 GPUs, sync_wait (timeline only)", fontsize=9)
ax.grid(alpha=0.3)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(root / "comm_vs_bandwidth.png")
