"""Illustrations for tweets 1, 2, 6, 8 and one image per tweet in results/figures/tweets/.
Run from repo root after make_figures.py."""
import json, shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

OUT = Path("results/figures/tweets"); OUT.mkdir(exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, MUTED, LINE = "#191919", "#666666", "#bbbbbb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": LINE, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})
W, H = 8, 4.5  # 16:9


def save(fig, n):
    fig.savefig(OUT / f"tweet{n}.png", dpi=200, facecolor="white")
    plt.close(fig)


# Tweet 1: four islands on the internet scenario's links -------------------------------------
fig, ax = plt.subplots(figsize=(W, H)); ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.axis("off")
pos = {0: (3.2, 6.6, "US-East"), 1: (3.2, 2.2, "US-West"), 2: (12.8, 6.6, "EU"), 3: (12.8, 2.2, "Asia")}
links = {(0, 1): (0.935, 40), (0, 2): (0.400, 90), (0, 3): (0.127, 250), (1, 2): (0.600, 140),
         (1, 3): (0.200, 180), (2, 3): (0.300, 160)}
for (a, b), (bw, rtt) in links.items():
    (x1, y1, _), (x2, y2, _) = pos[a], pos[b]
    ax.plot([x1, x2], [y1, y2], color=BLUE, lw=0.8 + 4 * bw, alpha=0.55, zorder=1, solid_capstyle="round")
    f = 0.34 if (a, b) in ((0, 3), (1, 2)) else 0.5
    mx, my = x1 + f * (x2 - x1), y1 + f * (y2 - y1)
    ax.text(mx, my, f"{bw * 1000:.0f} Mbps · {rtt} ms", ha="center", va="center", fontsize=8,
            color=TEXT, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none"), zorder=3)
for i, (x, y, name) in pos.items():
    ax.add_patch(FancyBboxPatch((x - 1.5, y - 0.95), 3.0, 1.9, boxstyle="round,pad=0.1,rounding_size=0.3",
                                fc="#eef4fc", ec=BLUE, lw=1.5, zorder=2))
    for g in range(2):
        ax.add_patch(FancyBboxPatch((x - 1.05 + g * 1.15, y - 0.55), 0.95, 0.7, boxstyle="round,pad=0.02",
                                    fc=BLUE, ec="white", zorder=3))
        ax.text(x - 0.575 + g * 1.15, y - 0.2, "H100", ha="center", va="center", color="white", fontsize=7, zorder=4)
    ax.text(x, y + 0.55, f"island {i} · {name}", ha="center", va="center", fontsize=8.5, color=TEXT, zorder=4)
ax.text(8, 8.6, "islandsim", ha="center", fontsize=20, weight="bold", color=TEXT)
ax.text(8, 7.95, "train for real on one box, simulate the WAN between islands", ha="center", fontsize=10, color=MUTED)
ax.text(8, 0.25, "the 4-island internet scenario (line width ~ bandwidth; per-pair values illustrative)",
        ha="center", fontsize=7.5, color=MUTED)
save(fig, 1)

# Tweet 2: two-phase design --------------------------------------------------------------------
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0.2, 0.40, 0.76, 0.40])
step = 1.0; Hs = 4
segs = {0: [], 1: []}
t = {0: 0.0, 1: 0.0}; speed = {0: 1.0, 1: 1.35}
waits, sends = [], []
for r in range(3):
    for i in (0, 1):
        for k in range(Hs):
            segs[i].append((t[i], speed[i] * step)); t[i] += speed[i] * step
    sync = max(t.values()) + 0.6  # transfer time
    for i in (0, 1):
        sends.append((t[i], i)); waits.append((i, t[i], sync - t[i])); t[i] = sync
for i in (0, 1):
    y = 1 - i
    ax.broken_barh(segs[i], (y - 0.3, 0.6), facecolors=BLUE, edgecolors="white", lw=1.5)
for i, s, d in waits:
    ax.broken_barh([(s, d)], (1 - i - 0.3, 0.6), facecolors="#e6e6e6", edgecolors="white", lw=1.5, hatch="///")
for s, i in sends:
    ax.annotate("", (s + 0.55, 0.5), (s, 1 - i), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.4))
ax.set_yticks([1, 0], ["island 0", "island 1 (slower)"]); ax.set_xticks([])
ax.set_xlabel(""); ax.spines["left"].set_visible(False)
fig.text(0.08, 0.9, "Phase A: a discrete-event timeline, no tensors", fontsize=11, color=TEXT)
ax.text(0, -0.75, "simulated time →     ■ inner step   ▨ blocked on network   → pseudo-gradient send", fontsize=8.5, color=MUTED)
for c, x, msg in [(BLUE, 0, "Phase B: real PyTorch replays the op list in order (1 process, or 1 per island under torchrun)"),
                  (AQUA, 0, "change the network → only the clock changes; same seed → bit-identical models")]:
    pass
fig.text(0.08, 0.22, "Phase B: real PyTorch replays the same op list, in order", fontsize=11, color=TEXT)
fig.text(0.08, 0.15, "single process or one process per island under torchrun; both give bit-identical weights",
         fontsize=9, color=MUTED)
fig.text(0.08, 0.06, "→ change the network and only the clock moves: sync_wait runs on ideal, internet and straggler links\n"
         "   end at the same loss to every printed digit", fontsize=9, color=MUTED)
fig.text(0.96, 0.92, "schematic", ha="right", fontsize=8, color=MUTED, style="italic")
save(fig, 2)

# Tweet 6: bytes vs loss, two small panels ---------------------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, H), gridspec_kw=dict(wspace=0.45))
names = ["fp32", "int4 + error\nfeedback"]
for ax, vals, fmt, title, lim in [(a1, [67.2, 8.7], "{:.1f} GB", "bytes sent over the WAN: 7.8× fewer", 80),
                                  (a2, [2.8870, 2.8872], "{:.4f}", "final held-out loss: +0.0002", None)]:
    b = ax.bar(names, vals, color=[BLUE, AQUA], width=0.55, edgecolor="white", lw=2)
    for r, v in zip(b, vals):
        ax.text(r.get_x() + r.get_width() / 2, v * (1.02 if lim else 1.0) + (0 if lim else 0.004), fmt.format(v),
                ha="center", va="bottom", fontsize=10, color=TEXT)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    if lim: ax.set_ylim(0, lim)
    else: ax.set_ylim(2.80, 2.92)
    ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
fig.suptitle("Streaming DiLoCo, 150M, 2.99B tokens, 25 Gbps / 150 ms", x=0.08, ha="left", fontsize=10, color=MUTED)
fig.subplots_adjust(left=0.1, right=0.97, top=0.82, bottom=0.14)
a2.text(0, -0.2, "y-axis starts at 2.80", transform=a2.transAxes, fontsize=7.5, color=MUTED)
save(fig, 6)

# Tweet 8: merge policies for a slow island -------------------------------------------------------
tiny = {k: json.loads(Path("results/m3/m3_tiny_cpu", k, "final_eval.json").read_text())["eval_loss"]
        for k in ["straggler_sync", "straggler_droplate", "straggler_tokw_late"]}
sim = {k: json.loads(Path("results/m3/m3_dry_150m", k, "final_eval.json").read_text())["sim_time_s"]
       for k in ["straggler_sync", "straggler_droplate_5s"]}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, H), gridspec_kw=dict(wspace=0.55))
labels = ["wait for it\n(sync_wait)", "drop late\nupdates", "fold late updates\nback in"]
lv = [tiny["straggler_sync"], tiny["straggler_droplate"], tiny["straggler_tokw_late"]]
b = a1.bar(labels, lv, color=[BLUE, AQUA, ORANGE], width=0.6, edgecolor="white", lw=2)
for r, v in zip(b, lv):
    d = 100 * (v / lv[0] - 1)
    a1.text(r.get_x() + r.get_width() / 2, v + 0.004, f"{v:.3f}" + ("" if r is b[0] else f"\n({d:+.1f}%)"),
            ha="center", va="bottom", fontsize=9, color=TEXT)
a1.set_ylim(1.10, 1.30); a1.set_title("final loss, toy CPU model", loc="left", fontsize=11, color=TEXT)
a1.tick_params(axis="x", labelsize=8)
a1.text(0, -0.28, "y-axis starts at 1.10", transform=a1.transAxes, fontsize=7.5, color=MUTED)
tv = [sim["straggler_sync"], sim["straggler_droplate_5s"]]
b = a2.bar(labels[:2], tv, color=[BLUE, AQUA], width=0.55, edgecolor="white", lw=2)
for r, v in zip(b, tv):
    a2.text(r.get_x() + r.get_width() / 2, v + 30, f"{v:,.0f} s", ha="center", va="bottom", fontsize=9, color=TEXT)
a2.set_ylim(0, 2500); a2.set_title("simulated wall clock, 150M", loc="left", fontsize=11, color=TEXT)
a2.tick_params(axis="x", labelsize=8)
for a in (a1, a2): a.grid(axis="y", color="#e6e6e6"); a.set_axisbelow(True)
fig.suptitle("One island runs at 0.4× speed. What do you do with its late updates?", x=0.08, ha="left",
             fontsize=11, color=TEXT)
fig.subplots_adjust(left=0.1, right=0.97, top=0.82, bottom=0.2)
save(fig, 8)

for n, src in [(3, "1_lr_story"), (4, "2_comm_by_scenario"), (5, "3_bandwidth_sweep"), (7, "4_real_vs_model")]:
    shutil.copy(f"results/figures/{src}.png", OUT / f"tweet{n}.png")
print(sorted(p.name for p in OUT.iterdir()), tiny, sim)
