"""Figures for the islandsim write-up. Run from the repo root: .venv/bin/python results/figures/make_figures.py
Reads runs/ (downloaded from the Modal volume) and results/m3, m4, m5."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/figures")
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, MUTED = "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "lines.linewidth": 2})


def evals(name):
    rows = []
    for p in Path("runs", name).glob("metrics*.jsonl"):
        rows += [json.loads(line) for line in open(p)]
    return dict(sorted((r["step"], r["eval_loss"]) for r in rows if r["event"] == "eval"))


def mean_of(*names):
    ds = [evals(n) for n in names]
    return {s: sum(d[s] for d in ds) / len(ds) for s in ds[0] if all(s in d for d in ds)}


# 1. The learning-rate story -------------------------------------------------------------
series = [
    ("DDP, lr 4e-4 (2 seeds)", mean_of("ddp_baseline_s0", "ddp_baseline_s1"), BLUE, ":"),
    ("DDP, lr 8e-4", evals("ddp_lr8e-4_s0"), BLUE, "--"),
    ("DDP, lr 1.6e-3 (preempted at 4.5k)", evals("ddp_lr1.6e-3_s0"), BLUE, "-"),
    ("DiLoCo 4x2, lr 4e-4 (2 seeds)", mean_of("diloco_4islands_ideal_s0", "diloco_4islands_ideal_s1"), ORANGE, ":"),
    ("DiLoCo 4x2, lr 8e-4 (stopped at 2k)", evals("diloco4_lr8e-4_s0"), ORANGE, "--"),
]
fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
for label, d, c, ls in series:
    xs = [s for s in d if s >= 1000]
    ax.plot([x / 1000 for x in xs], [d[x] for x in xs], color=c, ls=ls, label=label)
    ax.plot([xs[-1] / 1000], [d[xs[-1]]], "o", color=c, ms=4)
ax.set_xlabel("optimizer step (thousands)  -  512 x 1024 tokens per step, 2.99B tokens at 5.7k")
ax.set_ylabel("held-out loss (nats/token)")
ax.set_title("150M on FineWeb-Edu: DiLoCo's 'win' over DDP was an untuned DDP learning rate",
             fontsize=9.5, color=TEXT, loc="left")
ax.legend(frameon=False, fontsize=7.5)
ax.annotate("DiLoCo 4e-4: 2.847", (5.7, 2.8466), xytext=(4.75, 2.93), fontsize=7.5, color=TEXT,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.annotate("DDP 8e-4: 2.809", (5.7, 2.8085), xytext=(4.75, 2.77), fontsize=7.5, color=TEXT,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.set_ylim(2.75, 3.6)
fig.tight_layout()
fig.savefig(OUT / "1_lr_story.png")
plt.close(fig)

# 2. Communication-blocked time across scenarios (150M timelines) -------------------------
rows = [("DiLoCo 4x2, ideal links", "diloco_ideal"), ("DiLoCo 2x4, 25 Gbps / 150 ms", "diloco_25g"),
        ("Streaming DiLoCo, same link", "streaming_25g"), ("churn: 1 island crashes 4x", "churn"),
        ("internet, butterfly", "internet_butterfly"), ("internet, mesh (H=500, fp16)", "internet_mesh"),
        ("straggler 0.4x, drop_late 5 s", "straggler_droplate_5s"), ("internet, ring", "internet_ring"),
        ("straggler 0.4x, sync_wait", "straggler_sync"), ("internet, H=50, fp32", "internet_H50_fp32")]
vals = [100 * json.loads(Path("results/m3/m3_dry_150m", k, "final_eval.json").read_text())["comm_blocked_frac"]
        for _, k in rows]
fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=200)
y = list(range(len(rows)))[::-1]
ax.barh(y, vals, color=BLUE, height=0.6)
for yi, v in zip(y, vals):
    ax.text(v + 1, yi, f"{v:.1f}%", va="center", fontsize=7.5, color=TEXT)
ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
ax.set_xlabel("share of island time spent blocked on communication (simulated)")
ax.set_xlim(0, 100)
ax.grid(axis="y", visible=False)
ax.set_title("Same 150M model, same 2.99B tokens: what the network costs", fontsize=9.5, color=TEXT, loc="left")
fig.tight_layout()
fig.savefig(OUT / "2_comm_by_scenario.png")
plt.close(fig)

# 3. Bandwidth sweep: DiLoCo vs Streaming ---------------------------------------------------
root = Path("results/m4")
fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
for name, label, c, mk in [("diloco", "DiLoCo, H=100", BLUE, "o"), ("streaming", "Streaming DiLoCo, tau=1", ORANGE, "s"),
                           ("streaming_int4", "Streaming DiLoCo, tau=1, int4", AQUA, "^")]:
    pts = sorted((float(d.name.split("gbps")[1]), 100 * json.loads((d / "final_eval.json").read_text())["comm_blocked_frac"])
                 for d in (root / "m4_bandwidth_dry").glob(f"{name}-bandwidth_gbps*"))
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, marker=mk, ms=5, label=label)
for d in sorted((root / "tau_dry").glob("streaming_tau*_bw1")):
    t = int(d.name.split("tau")[1].split("_")[0])
    if t in (5, 10, 20):
        v = 100 * json.loads((d / "final_eval.json").read_text())["comm_blocked_frac"]
        ax.plot([1], [v], "D", color=YELLOW, ms=5)
        ax.annotate(f"Streaming, tau={t}", (1, v), xytext=(7, -3), textcoords="offset points", fontsize=7, color=TEXT)
ax.set_xscale("log")
ax.set_xticks([0.25, 1, 2.5, 10, 25], ["0.25", "1", "2.5", "10", "25"])
ax.set_xlabel("link bandwidth (Gbit/s), 150 ms RTT")
ax.set_ylabel("time blocked on communication (%)")
ax.set_title("150M, 2 islands x 4 GPUs: overlap hides latency, only compression beats bandwidth",
             fontsize=9.5, color=TEXT, loc="left")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "3_bandwidth_sweep.png")
plt.close(fig)

# 4. Real TCP vs the link model -----------------------------------------------------------------
lb = json.loads(Path("results/m5/linkbench.json").read_text())
labels = {"1G_20ms_10MB": "1 Gbps, 20 ms, 10 MB", "100M_150ms_5MB_jitter": "100 Mbps, 150 ms, jitter, 5 MB",
          "5G_50ms_100MB": "5 Gbps, 50 ms, 100 MB", "500M_80ms_loss1e-5_x4_20MB": "500 Mbps, 80 ms, loss 1e-5, 20 MB",
          "1G_30ms_stall50%_1MB": "1 Gbps, 30 ms, 50% stalls, 1 MB", "25G_150ms_200MB": "25 Gbps, 150 ms, 200 MB"}
fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
ax.axvspan(-20, 20, color="#eef4fc", zorder=0)
for yi, r in zip(range(len(lb))[::-1], lb):
    errs = [100 * (x["measured_s"] / x["model_s"] - 1) for x in r["rows"]]
    ax.plot(errs, [yi] * len(errs), "o", color=BLUE, ms=5, alpha=0.7, mec="white", mew=1)
ax.set_yticks(list(range(len(lb)))[::-1], [labels[r["name"]] for r in lb], fontsize=8)
ax.axvline(0, color=MUTED, lw=0.8)
ax.set_xlim(-20, 20)
ax.set_xlabel("measured vs modeled transfer time (%), 8 messages each; shaded = +/-20% target")
ax.grid(axis="y", visible=False)
ax.set_title("Real mode: shaped TCP on loopback lands within 9% of the model", fontsize=9.5, color=TEXT, loc="left")
fig.tight_layout()
fig.savefig(OUT / "4_real_vs_model.png")
plt.close(fig)
print("ok")
