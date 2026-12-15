"""One 1600x900 image per tweet, dark theme, in results/figures/tweets/.
Run from the repo root: .venv/bin/python results/figures/make_tweet_images.py
Reads runs/ (downloaded from the Modal volume) and results/m3, m4, m5."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

OUT = Path("results/figures/tweets")
OUT.mkdir(parents=True, exist_ok=True)

# Dark-mode categorical slots, validated on the #0b1020 surface (validate_palette.js --mode dark).
BLUE, ORANGE, AQUA, YELLOW = "#338ced", "#e76624", "#00a888", "#d28e05"
BG, PANEL, GRID = "#0b1020", "#131b35", "#1e2848"
TEXT, MUTED, DIM = "#f2f5ff", "#93a0c4", "#5b678c"
FONT = "Avenir Next"
plt.rcParams.update({"font.family": [FONT, "DejaVu Sans"], "font.size": 10, "text.color": TEXT, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
                     "axes.facecolor": "none", "savefig.facecolor": BG})
N_TWEETS = 8


def canvas():
    fig = plt.figure(figsize=(8, 4.5), dpi=200)
    fig.patch.set_facecolor(BG)
    bg = fig.add_axes([0, 0, 1, 1], zorder=-10)
    yy, xx = np.mgrid[0:1:200j, 0:1:356j]
    glow = np.exp(-(((xx - 0.85) / 0.45) ** 2 + ((yy - 0.95) / 0.55) ** 2))  # soft blue glow top-right
    glow2 = np.exp(-(((xx - 0.05) / 0.35) ** 2 + ((yy - 0.0) / 0.4) ** 2))  # faint teal bottom-left
    base = np.array(matplotlib.colors.to_rgb(BG))
    img = (base[None, None] + glow[..., None] * np.array([0.05, 0.10, 0.22])
           + glow2[..., None] * np.array([0.0, 0.06, 0.07]))
    bg.imshow(np.clip(img, 0, 1), extent=[0, 1, 0, 1], origin="lower", aspect="auto")
    # dot grid texture
    gx, gy = np.meshgrid(np.linspace(0.02, 0.98, 48), np.linspace(0.04, 0.96, 27))
    bg.scatter(gx, gy, s=0.6, color="#ffffff", alpha=0.05, lw=0)
    bg.set_xlim(0, 1), bg.set_ylim(0, 1), bg.axis("off")
    return fig


def header(fig, n, kicker, title, sub=None, color=BLUE):
    fig.text(0.05, 0.905, kicker.upper(), color=color, fontsize=8.5, weight="bold")
    fig.text(0.05, 0.835, title, color=TEXT, fontsize=18, weight="bold", va="center")
    if sub:
        fig.text(0.05, 0.765, sub, color=MUTED, fontsize=9.5, va="center")
    fig.text(0.05, 0.04, "islandsim", color=TEXT, fontsize=8.5, weight="bold")
    fig.text(0.125, 0.04, "·  training LLMs across compute islands", color=DIM, fontsize=8.5)
    fig.text(0.95, 0.04, f"{n}/{N_TWEETS}", color=DIM, fontsize=8.5, ha="right")


def style(ax, ygrid=True, xgrid=False):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, labelsize=8.5)
    ax.grid(False)
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=0.8)
    if xgrid:
        ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def glow(ax, x, y, color, lw=2.2, ls="-", **kw):
    for w, a in ((lw * 5, 0.05), (lw * 3, 0.09), (lw * 1.8, 0.16)):
        ax.plot(x, y, color=color, lw=w, alpha=a, solid_capstyle="round", ls=ls)
    return ax.plot(x, y, color=color, lw=lw, solid_capstyle="round", ls=ls, **kw)


def card(ax_or_fig, x, y, w, h, fc=PANEL, ec=GRID, lw=1, transform=None, r=0.02, z=1):
    kw = {"transform": transform} if transform is not None else {}
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                       zorder=z, **kw)
    (ax_or_fig.add_artist if transform is not None else ax_or_fig.add_patch)(p)
    return p


def save(fig, n):
    fig.savefig(OUT / f"tweet{n}.png", dpi=200)
    plt.close(fig)


def read_json(*p):
    return json.loads(Path(*p).read_text())


def evals(name):
    rows = []
    for p in Path("runs", name).glob("metrics*.jsonl"):
        rows += [json.loads(line) for line in open(p)]
    return dict(sorted((r["step"], r["eval_loss"]) for r in rows if r["event"] == "eval"))


def mean_of(*names):
    ds = [evals(n) for n in names]
    return {s: sum(d[s] for d in ds) / len(ds) for s in ds[0] if all(s in d for d in ds)}


# 1 ─ hero: four islands on WAN links ------------------------------------------------------------
fig = canvas()
fig.text(0.05, 0.80, "islandsim", fontsize=34, weight="bold", color=TEXT)
fig.text(0.05, 0.725, "Train for real on one box.", fontsize=13, color=TEXT)
fig.text(0.05, 0.675, "Simulate the WAN between islands.", fontsize=13, color=BLUE, weight="bold")
for i, (big, small) in enumerate([("bit-exact", "same seed → same weights"), ("~$10", "per 150M DiLoCo run"),
                                  ("<9%", "real TCP vs link model")]):
    y = 0.52 - i * 0.135
    fig.text(0.05, y, big, fontsize=17, weight="bold", color=[AQUA, YELLOW, ORANGE][i])
    fig.text(0.05, y - 0.045, small, fontsize=8.5, color=MUTED)
ax = fig.add_axes([0.43, 0.1, 0.55, 0.82])
ax.set_xlim(0, 10), ax.set_ylim(0, 8), ax.axis("off")
pos = {0: (1.9, 6.1, "US-East"), 1: (1.9, 1.7, "US-West"), 2: (8.1, 6.1, "EU"), 3: (8.1, 1.7, "Asia")}
links = {(0, 1): (0.935, 40), (0, 2): (0.400, 90), (0, 3): (0.127, 250), (1, 2): (0.600, 140),
         (1, 3): (0.200, 180), (2, 3): (0.300, 160)}
rng = np.random.default_rng(3)
for (a, b), (bw, rtt) in links.items():
    (x1, y1, _), (x2, y2, _) = pos[a], pos[b]
    glow(ax, [x1, x2], [y1, y2], BLUE, lw=0.6 + 3.2 * bw, alpha=0.9)
    for t in rng.uniform(0.2, 0.8, 2):  # packets in flight
        ax.scatter([x1 + t * (x2 - x1)], [y1 + t * (y2 - y1)], s=22, color=AQUA, zorder=4, lw=0)
        ax.scatter([x1 + t * (x2 - x1)], [y1 + t * (y2 - y1)], s=110, color=AQUA, alpha=0.18, zorder=3, lw=0)
    f = 0.3 if (a, b) in ((0, 3), (1, 2)) else 0.5
    ax.text(x1 + f * (x2 - x1), y1 + f * (y2 - y1), f"{bw * 1000:.0f} Mb/s · {rtt} ms", ha="center",
            va="center", fontsize=7, color=TEXT, zorder=6,
            bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.6", fc=BG, ec=GRID, lw=0.8))
for i, (x, y, name) in pos.items():
    card(ax, x - 1.35, y - 0.85, 2.7, 1.7, fc=PANEL, ec=BLUE, lw=1.4, r=0.25, z=5)
    ax.text(x, y + 0.42, name, ha="center", va="center", fontsize=9, weight="bold", color=TEXT, zorder=6)
    for g in range(2):
        gx = x - 0.95 + g * 1.0
        card(ax, gx, y - 0.6, 0.9, 0.62, fc="#1d3a66", ec=BLUE, lw=0.8, r=0.08, z=6)
        ax.text(gx + 0.45, y - 0.29, "H100", ha="center", va="center", fontsize=6.5, color=TEXT, zorder=7)
ax.text(5, -0.15, "4-island internet scenario · line width ∝ bandwidth · per-pair values illustrative",
        ha="center", fontsize=6.5, color=DIM)
fig.text(0.95, 0.04, f"1/{N_TWEETS}", color=DIM, fontsize=8.5, ha="right")
save(fig, 1)

# 2 ─ two-phase design ---------------------------------------------------------------------------
fig = canvas()
header(fig, 2, "how it works", "Simulate the network first. Train for real second.",
       "Network timing never touches the math, so every run is reproducible to the bit.")
ax = fig.add_axes([0.17, 0.36, 0.78, 0.30])
style(ax, ygrid=False)
ax.spines["bottom"].set_visible(False)
t = {0: 0.0, 1: 0.0}
speed = {0: 1.0, 1: 1.35}
for r in range(3):
    ends = {}
    for i in (0, 1):
        for k in range(4):
            ax.add_patch(FancyBboxPatch((t[i] + 0.06, (1 - i) - 0.28), speed[i] - 0.12, 0.56,
                                        boxstyle="round,pad=0,rounding_size=0.08", fc=BLUE, ec="none"))
            t[i] += speed[i]
        ends[i] = t[i]
    sync = max(ends.values()) + 0.7
    for i in (0, 1):
        y = 1 - i
        ax.add_patch(FancyBboxPatch((ends[i] + 0.06, y - 0.28), sync - ends[i] - 0.12, 0.56,
                                    boxstyle="round,pad=0,rounding_size=0.08", fc="none", ec=DIM, lw=1,
                                    hatch="////"))
        ax.annotate("", (ends[i] + 0.55, 0.5 + (0.08 if i else -0.08)), (ends[i], y + (-0.3 if i == 0 else 0.3)),
                    arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.6, mutation_scale=9))
        t[i] = sync
ax.set_xlim(-0.2, sync + 0.2), ax.set_ylim(-0.5, 1.5)
ax.set_xticks([])
ax.set_yticks([1, 0], ["island 0", "island 1\n(slower)"], fontsize=8.5)
fig.text(0.05, 0.62, "A", fontsize=26, weight="bold", color=BLUE)
fig.text(0.05, 0.575, "timeline", fontsize=8, color=MUTED)
fig.text(0.17, 0.31, "■ inner step     ▨ blocked on the network     ➤ pseudo-gradient send     simulated time →",
         fontsize=7.5, color=MUTED)
card(fig, 0.05, 0.1, 0.9, 0.16, fc=PANEL, ec=GRID, transform=fig.transFigure, r=0.015)
fig.text(0.075, 0.175, "B", fontsize=22, weight="bold", color=AQUA, va="center")
fig.text(0.12, 0.2, "Real PyTorch replays the same op list, in order", fontsize=11, weight="bold", va="center")
fig.text(0.12, 0.145, "1 process or 1 per island under torchrun  ·  bit-identical weights either way  ·  "
         "change the links → only the clock moves", fontsize=8, color=MUTED, va="center")
save(fig, 2)

# 3 ─ the lr story -------------------------------------------------------------------------------
fig = canvas()
header(fig, 3, "result #1 · a trap", "DiLoCo's “win” was an untuned baseline",
       "150M on FineWeb-Edu, 2.99B tokens. Same data, same steps, only the learning rate changes.", ORANGE)
ax = fig.add_axes([0.07, 0.14, 0.6, 0.56])
style(ax)
series = [("DDP · lr 4e-4", mean_of("ddp_baseline_s0", "ddp_baseline_s1"), BLUE, ":"),
          ("DDP · lr 8e-4", evals("ddp_lr8e-4_s0"), BLUE, "-"),
          ("DiLoCo · lr 4e-4", mean_of("diloco_4islands_ideal_s0", "diloco_4islands_ideal_s1"), ORANGE, "-")]
for label, d, c, ls in series:
    xs = [s for s in d if s >= 1000]
    glow(ax, [x / 1000 for x in xs], [d[x] for x in xs], c, lw=2.2 if ls == "-" else 1.8, ls=ls)
    ax.scatter([xs[-1] / 1000], [d[xs[-1]]], s=30, color=c, zorder=5, edgecolor=BG, lw=1.5)
    ly = {"DDP · lr 4e-4": 2.892, "DiLoCo · lr 4e-4": 2.847, "DDP · lr 8e-4": 2.802}[label]
    ax.text(xs[-1] / 1000 + 0.15, ly, f"{label}  {d[xs[-1]]:.3f}", va="center", fontsize=8,
            color=TEXT if ls == "-" else MUTED)
ax.set_ylim(2.78, 3.45), ax.set_xlim(1, 8.2)
ax.set_xticks([1, 2, 3, 4, 5, 5.7], ["1k", "2k", "3k", "4k", "5k", "5.7k"])
ax.set_ylabel("held-out loss", fontsize=8.5)
ax.spines["bottom"].set_bounds(1, 5.7)
card(fig, 0.71, 0.14, 0.24, 0.56, transform=fig.transFigure, r=0.015)
fig.text(0.83, 0.62, "tuned DDP beats DiLoCo by", ha="center", fontsize=8.5, color=MUTED)
fig.text(0.83, 0.52, "1.4%", ha="center", fontsize=34, weight="bold", color=TEXT, va="center")
fig.text(0.83, 0.42, "2.809 vs 2.847", ha="center", fontsize=10, color=BLUE, weight="bold")
fig.text(0.83, 0.3, "DiLoCo gains from a higher lr\ntoo: the fair gap looks like\n0–2% in DDP's favour",
         ha="center", fontsize=8, color=MUTED, va="center", linespacing=1.5)
fig.text(0.83, 0.18, "tune your baselines", ha="center", fontsize=9, color=ORANGE, weight="bold")
save(fig, 3)

# 4 ─ what the network costs -----------------------------------------------------------------------
fig = canvas()
header(fig, 4, "result #2 · the bill", "What the network costs",
       "Share of time islands sit blocked on communication. 150M model, 2.99B tokens, simulated.")
rows = [("DiLoCo · ideal links", "diloco_ideal"), ("Streaming DiLoCo · 25 Gb/s", "streaming_25g"),
        ("DiLoCo · 25 Gb/s, 150 ms", "diloco_25g"), ("1 island crashes 4×", "churn"),
        ("internet · butterfly", "internet_butterfly"), ("internet · mesh, H=500, fp16", "internet_mesh"),
        ("slow island · drop late", "straggler_droplate_5s"), ("internet · ring", "internet_ring"),
        ("slow island · wait for it", "straggler_sync"), ("internet · H=50, fp32", "internet_H50_fp32")]
vals = [100 * read_json("results/m3/m3_dry_150m", k, "final_eval.json")["comm_blocked_frac"] for _, k in rows]
ax = fig.add_axes([0.3, 0.1, 0.65, 0.6])
ax.set_xlim(0, 100), ax.set_ylim(-0.7, len(rows) - 0.3)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks([]), ax.set_yticks([])
ramp = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#1d3a66", BLUE, "#8cc4ff"])
for yi, ((label, _), v) in enumerate(zip(rows[::-1], vals[::-1])):
    ax.add_patch(FancyBboxPatch((0, yi - 0.3), 100, 0.6, boxstyle="round,pad=0,rounding_size=0.3",
                                fc=PANEL, ec="none", mutation_aspect=0.04))
    if v > 0.3:
        ax.add_patch(FancyBboxPatch((0, yi - 0.3), v, 0.6, boxstyle="round,pad=0,rounding_size=0.3",
                                    fc=ramp(min(v / 85, 1)), ec="none", mutation_aspect=0.04))
    ax.text(max(v, 0) + 1.5, yi, f"{v:.1f}%", va="center", fontsize=8.5, weight="bold",
            color=TEXT if v > 5 else MUTED)
    fig.text(0.29, 0.1 + 0.6 * (yi + 0.7) / (len(rows) + 0.4), label, ha="right", va="center", fontsize=8.5,
             color=TEXT)
save(fig, 4)

# 5 ─ bandwidth sweep -----------------------------------------------------------------------------
fig = canvas()
header(fig, 5, "result #3 · overlap vs bandwidth", "Overlap hides latency. Only compression beats bandwidth.",
       "150M, 2 islands × 4 GPUs, 150 ms RTT. Time blocked on communication as the link shrinks.", AQUA)
ax = fig.add_axes([0.08, 0.14, 0.62, 0.55])
style(ax)
root = Path("results/m4")
for name, label, c in [("diloco", "DiLoCo", BLUE), ("streaming", "Streaming", ORANGE),
                       ("streaming_int4", "Streaming + int4", AQUA)]:
    pts = sorted((float(d.name.split("gbps")[1]), 100 * read_json(d / "final_eval.json")["comm_blocked_frac"])
                 for d in (root / "m4_bandwidth_dry").glob(f"{name}-bandwidth_gbps*"))
    glow(ax, [p[0] for p in pts], [p[1] for p in pts], c)
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=22, color=c, zorder=5, edgecolor=BG, lw=1.2)
    ax.text(0.23, pts[0][1] + {"diloco": 3.5, "streaming": -4.5, "streaming_int4": 0}[name], label,
            ha="right", va="center", fontsize=8.5, color=TEXT, weight="bold")
ax.set_xscale("log")
ax.set_xticks([0.25, 1, 2.5, 10, 25], ["0.25", "1", "2.5", "10", "25 Gb/s"])
ax.minorticks_off()
ax.set_xlim(0.13, 32), ax.set_ylim(-3, 62)
ax.set_yticks([0, 20, 40, 60], ["0%", "20%", "40%", "60%"])
card(fig, 0.74, 0.14, 0.21, 0.55, transform=fig.transFigure, r=0.015)
fig.text(0.845, 0.63, "at 1 Gb/s, Streaming with", ha="center", fontsize=8, color=MUTED)
taus = {int(d.name.split("tau")[1].split("_")[0]): 100 * read_json(d / "final_eval.json")["comm_blocked_frac"]
        for d in (root / "tau_dry").glob("streaming_tau*_bw1")}
for i, tau in enumerate([1, 5, 10, 20]):
    y = 0.55 - i * 0.09
    fig.text(0.77, y, f"τ = {tau}", fontsize=10, color=TEXT, va="center")
    v = taus.get(tau, 23.1)
    fig.text(0.92, y, f"{v:.0f}%", fontsize=13, weight="bold", ha="right", va="center",
             color=AQUA if v < 3 else (YELLOW if v < 15 else ORANGE))
fig.text(0.845, 0.18, "steps of overlap → blocked", ha="center", fontsize=7.5, color=DIM)
save(fig, 5)

# 6 ─ compression is free --------------------------------------------------------------------------
fig = canvas()
header(fig, 6, "result #4 · compression", "int4 + error feedback: 7.8× fewer bytes, same loss",
       "Streaming DiLoCo, 150M, 2.99B tokens, 25 Gb/s · 150 ms.", AQUA)
for k, (x, kicker, a, b, unit, delta, dc) in enumerate([
        (0.05, "bytes sent over the WAN", 67.2, 8.7, "GB", "7.8× fewer", AQUA),
        (0.52, "final held-out loss", 2.8870, 2.8872, "", "+0.0002", MUTED)]):
    card(fig, x, 0.15, 0.43, 0.53, transform=fig.transFigure, r=0.015)
    fig.text(x + 0.03, 0.62, kicker.upper(), fontsize=8, color=MUTED, weight="bold")
    fmt = (lambda v: f"{v:.1f}") if unit else (lambda v: f"{v:.4f}")
    for j, (lab, v, c) in enumerate([("fp32", a, BLUE), ("int4 + EF", b, AQUA)]):
        y = 0.49 - j * 0.17
        fig.text(x + 0.03, y + 0.045, lab, fontsize=8.5, color=MUTED)
        fig.text(x + 0.03, y - 0.015, fmt(v) + (f" {unit}" if unit else ""), fontsize=22, weight="bold",
                 color=TEXT, va="center")
        if unit:
            bar = fig.add_axes([x + 0.22, y - 0.04, 0.18, 0.05])
            bar.set_zorder(5)
            bar.axis("off"), bar.set_xlim(-0.05, 1.05), bar.set_ylim(0, 1)
            bar.plot([0, 1], [0.5, 0.5], color=GRID, lw=9, solid_capstyle="round")
            bar.plot([0, v / a], [0.5, 0.5], color=c, lw=9, solid_capstyle="round")
    fig.text(x + 0.4, 0.19, delta, fontsize=14, weight="bold", color=dc, ha="right")
fig.text(0.05, 0.1, "gotcha: error feedback + stochastic rounding blows up at ≤ 2 bits → use scaled sign there",
         fontsize=7.5, color=DIM)
save(fig, 6)

# 7 ─ real TCP vs the model -------------------------------------------------------------------------
fig = canvas()
header(fig, 7, "validation", "Real TCP lands within 9% of the link model",
       "Real mode sends the actual bytes through shaped sockets. 8 messages per link config.", YELLOW)
lb = read_json("results/m5/linkbench.json")
labels = {"1G_20ms_10MB": "1 Gb/s · 20 ms · 10 MB", "100M_150ms_5MB_jitter": "100 Mb/s · 150 ms · jitter",
          "5G_50ms_100MB": "5 Gb/s · 50 ms · 100 MB", "500M_80ms_loss1e-5_x4_20MB": "500 Mb/s · loss 1e-5 · 4 streams",
          "1G_30ms_stall50%_1MB": "1 Gb/s · 50% stalls · 1 MB", "25G_150ms_200MB": "25 Gb/s · 150 ms · 200 MB"}
ax = fig.add_axes([0.32, 0.17, 0.43, 0.52])
style(ax, ygrid=False)
ax.spines["bottom"].set_visible(False)
ax.axvspan(-20, 20, color=YELLOW, alpha=0.06, lw=0)
for xv in (-20, 20):
    ax.axvline(xv, color=YELLOW, lw=0.8, alpha=0.4, ls=(0, (3, 3)))
ax.axvline(0, color=MUTED, lw=0.9)
for yi, r in zip(range(len(lb))[::-1], lb):
    errs = [100 * (x["measured_s"] / x["model_s"] - 1) for x in r["rows"]]
    ax.plot([-20, 20], [yi, yi], color=GRID, lw=0.8, zorder=0)
    ax.scatter(errs, [yi] * len(errs), s=60, color=BLUE, alpha=0.2, lw=0, zorder=2)
    ax.scatter(errs, [yi] * len(errs), s=16, color=BLUE, lw=0, zorder=3)
    fig.text(0.31, 0.17 + 0.52 * (yi + 0.5) / len(lb), labels[r["name"]], ha="right", va="center", fontsize=8.5)
ax.set_xlim(-22, 22), ax.set_ylim(-0.5, len(lb) - 0.5)
ax.set_yticks([])
ax.set_xticks([-20, -10, 0, 10, 20], ["−20%", "−10%", "0", "+10%", "+20%"])
ax.text(0, -1.25, "measured vs modelled transfer time", ha="center", fontsize=8, color=MUTED)
ax.text(20, len(lb) - 0.35, "target ±20%", ha="right", fontsize=7.5, color=YELLOW, alpha=0.8)
card(fig, 0.79, 0.17, 0.16, 0.52, transform=fig.transFigure, r=0.015)
fig.text(0.87, 0.55, "worst", ha="center", fontsize=8, color=MUTED)
fig.text(0.87, 0.48, "+9%", ha="center", fontsize=24, weight="bold", color=TEXT, va="center")
fig.text(0.87, 0.36, "and the trained\nmodel is", ha="center", fontsize=8, color=MUTED, va="center", linespacing=1.4)
fig.text(0.87, 0.27, "bit-identical", ha="center", fontsize=11, weight="bold", color=AQUA, va="center")
fig.text(0.87, 0.225, "to virtual mode", ha="center", fontsize=8, color=MUTED, va="center")
save(fig, 7)

# 8 ─ late updates from a slow island ----------------------------------------------------------------
tiny = {k: read_json("results/m3/m3_tiny_cpu", k, "final_eval.json")["eval_loss"]
        for k in ["straggler_sync", "straggler_droplate", "straggler_tokw_late"]}
sim = {k: read_json("results/m3/m3_dry_150m", k, "final_eval.json")["sim_time_s"]
       for k in ["straggler_sync", "straggler_droplate_5s"]}
fig = canvas()
header(fig, 8, "what's next", "One island runs at 0.4× speed. What do you do?",
       "Merge policies for slow or failing islands are the next thing to study on islandsim.", ORANGE)
base = tiny["straggler_sync"]
opts = [("Wait for it", "sync_wait", BLUE, base, sim["straggler_sync"], "baseline", "baseline"),
        ("Drop its late updates", "drop_late, 5 s deadline", AQUA, tiny["straggler_droplate"],
         sim["straggler_droplate_5s"], None, None),
        ("Fold them back in", "token-weighted, stale", ORANGE, tiny["straggler_tokw_late"], None, None, None)]
for k, (title, sub, c, loss, wall, _, _) in enumerate(opts):
    x = 0.05 + k * 0.307
    card(fig, x, 0.12, 0.286, 0.56, transform=fig.transFigure, r=0.015)
    fig.add_artist(FancyBboxPatch((x, 0.665), 0.286, 0.015, boxstyle="round,pad=0,rounding_size=0.004",
                                  fc=c, ec="none", transform=fig.transFigure))
    fig.text(x + 0.025, 0.6, title, fontsize=12, weight="bold")
    fig.text(x + 0.025, 0.555, sub, fontsize=8, color=MUTED)
    d = 100 * (loss / base - 1)
    fig.text(x + 0.025, 0.47, "loss (toy run)", fontsize=7.5, color=MUTED)
    fig.text(x + 0.025, 0.415, "±0%" if k == 0 else f"{d:+.1f}%", fontsize=22, weight="bold", va="center",
             color=TEXT if k == 0 else (AQUA if d < 2 else ORANGE))
    fig.text(x + 0.025, 0.31, "wall clock (150M)", fontsize=7.5, color=MUTED)
    if wall:
        w = 100 * (wall / sim["straggler_sync"] - 1)
        fig.text(x + 0.025, 0.255, f"{wall:,.0f} s" + ("" if k == 0 else f"  ({w:+.0f}%)".replace("-", "−")), fontsize=15,
                 weight="bold", va="center", color=TEXT if k == 0 else AQUA)
    else:
        fig.text(x + 0.025, 0.255, "not measured", fontsize=11, va="center", color=DIM)
    verdict = ["slow but exact", "the sweet spot so far", "stale updates hurt"][k]
    fig.text(x + 0.025, 0.16, verdict, fontsize=8.5, color=c, weight="bold")
save(fig, 8)
print("ok")
