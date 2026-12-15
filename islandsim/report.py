"""``islandsim report <run_dir> [<run_dir> ...] --out <dir>``: plots and a summary table.

Produces, for any mix of training runs and dry runs (timeline only):

* ``report.md``: summary table (final eval loss, bits/byte, sim time, goodput vs the first run and
  vs ideal DDP, communication-blocked fraction, bytes, drops, staleness, faults), eval loss by
  step, communication details (per-link utilization) and fault recovery.
* ``loss_vs_tokens.png``, ``loss_vs_simtime.png`` (training runs only),
* ``comm_fraction.png``: simulated time blocked on communication, per run,
* ``staleness_hist.png``: staleness (apply step - origin step) of applied messages, per run.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_run(run_dir: Path) -> dict:
    rows = []
    for p in sorted(run_dir.glob("metrics*.jsonl")):
        rows += _jsonl(p)
    final = json.loads((run_dir / "final_eval.json").read_text()) if (run_dir / "final_eval.json").exists() else {}
    meta = json.loads((run_dir / "run_meta.json").read_text()) if (run_dir / "run_meta.json").exists() else {}
    evals = sorted((r for r in rows if r["event"] == "eval"), key=lambda r: r["step"])
    return {"name": run_dir.name, "dir": run_dir, "evals": evals, "final": final, "meta": meta,
            "events": [r for r in rows if r["event"] in ("crash", "rejoin")],
            "deliveries": _jsonl(run_dir / "deliveries.jsonl")}


def _f(x, fmt="{:.4f}", none="-"):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return none
    return fmt.format(x)


def summary_table(runs: list[dict], baseline: dict | None = None) -> str:
    base = baseline or runs[0]
    bt = base["final"].get("sim_time_s")
    bl = base["final"].get("eval_loss")
    bl = None if bl is None or (isinstance(bl, float) and math.isnan(bl)) else bl
    hdr = ("| run | final eval loss | vs first | bits/byte | tokens | sim time (s) | goodput vs first "
           "| goodput vs ideal DDP | comm-blocked | bytes sent | dropped | staleness mean/max | crashes "
           "| real time (min) |\n" + "|---" * 14 + "|")
    lines = [hdr]
    for r in runs:
        f = r["final"]
        el = f.get("eval_loss")
        rel = f"{(el / bl - 1) * 100:+.2f}%" if bl and el is not None and not math.isnan(el) else "-"
        good = f"{bt / f['sim_time_s']:.3f}" if bt and f.get("sim_time_s") else "-"
        stal = (f"{_f(f.get('staleness_mean'), '{:.2f}')}/{_f(f.get('staleness_max'), '{}')}"
                if f.get("staleness_mean") is not None else "-")
        lines.append(
            f"| {r['name']} | {_f(el)} | {rel} | {_f(f.get('eval_bpb'))} | {f.get('tokens', 0) / 1e9:.3f}B "
            f"| {f.get('sim_time_s', 0):,.0f} | {good} | {_f(f.get('goodput_vs_ddp_ideal'), '{:.3f}')} "
            f"| {f.get('comm_blocked_frac', 0) * 100:.1f}% | {f.get('bytes_sent', 0) / 1e9:.1f} GB "
            f"| {f.get('late_or_dropped', 0)} | {stal} | {f.get('faults', {}).get('crashes', 0)} "
            f"| {_f(f.get('real_time_s', 0) / 60 if 'real_time_s' in f else None, '{:.1f}')} |")
    return "\n".join(lines)


def eval_table(runs: list[dict]) -> str:
    runs = [r for r in runs if r["evals"]]
    if not runs:
        return "(no training runs)"
    steps = sorted({e["step"] for r in runs for e in r["evals"]})
    lines = ["| step | " + " | ".join(r["name"] for r in runs) + " |", "|---" * (len(runs) + 1) + "|"]
    for s in steps:
        vals = []
        for r in runs:
            e = next((e for e in r["evals"] if e["step"] == s), None)
            vals.append(f"{e['eval_loss']:.4f}" if e else "")
        lines.append(f"| {s} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def comm_table(runs: list[dict]) -> str:
    lines = ["| run | sends | bytes/send | transfer p50 / p95 / max (s) | stalled | busiest link (utilization) "
             "| speedup vs DDP over the same WAN |", "|---" * 7 + "|"]
    for r in runs:
        f = r["final"]
        util = f.get("link_utilization") or {}
        busiest = max(util.items(), key=lambda kv: kv[1]["utilization"], default=None)
        bl = f"{busiest[0]} ({busiest[1]['utilization'] * 100:.1f}%)" if busiest else "-"
        lines.append(f"| {r['name']} | {f.get('n_sends', '-')} | {_f(f.get('bytes_per_send', 0) / 1e6, '{:.1f}')} MB "
                     f"| {_f(f.get('transfer_s_p50'), '{:.3f}')} / {_f(f.get('transfer_s_p95'), '{:.3f}')} / "
                     f"{_f(f.get('transfer_s_max'), '{:.3f}')} | {f.get('stalled_messages', 0)} | {bl} "
                     f"| {_f(f.get('speedup_vs_ddp_over_wan'), '{:.2f}x')} |")
    return "\n".join(lines)


def fault_table(runs: list[dict]) -> str:
    lines = ["| run | island | crash at (s) | down (s) | waiting for donor + state transfer (s) | resumed at step "
             "| donor |", "|---" * 7 + "|"]
    n = 0
    for r in runs:
        for rec in (r["final"].get("faults") or {}).get("recovery", []):
            n += 1
            lines.append(f"| {r['name']} | {rec['island']} | {rec['t_crash']:,.1f} | {rec['down_s']:,.1f} "
                         f"| {rec['join_wait_s']:,.2f} | {rec['resumed_at_step']} | {rec['donor']} |")
    return "\n".join(lines) if n else "(no faults)"


def plots(runs: list[dict], out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    trained = [r for r in runs if r["evals"]]
    if trained:
        for xkey, xlabel, fname in [("tokens", "tokens (B)", "loss_vs_tokens.png"),
                                    ("sim_time_s", "simulated wall clock (h)", "loss_vs_simtime.png")]:
            fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
            for r in trained:
                xs = [e[xkey] / (1e9 if xkey == "tokens" else 3600) for e in r["evals"]]
                ax.plot(xs, [e["eval_loss"] for e in r["evals"]], marker="o", ms=3, lw=1.6, label=r["name"])
            ax.set_xlabel(xlabel)
            ax.set_ylabel("held-out loss (nats/token)")
            ax.grid(alpha=0.3)
            ax.legend(frameon=False, fontsize=7)
            lo = min(e["eval_loss"] for r in trained for e in r["evals"])
            ax.set_ylim(lo - 0.05, lo + 1.2)
            fig.tight_layout()
            p = out / fname
            fig.savefig(p)
            plt.close(fig)
            paths.append(p)

    fig, ax = plt.subplots(figsize=(6.4, 0.45 * len(runs) + 1.2), dpi=150)
    names = [r["name"] for r in runs][::-1]
    vals = [r["final"].get("comm_blocked_frac", 0) * 100 for r in runs][::-1]
    ax.barh(names, vals, color="#4a6fa5")
    for y, v in enumerate(vals):
        ax.text(v, y, f" {v:.1f}%", va="center", fontsize=7)
    ax.set_xlabel("simulated time blocked on communication (% of island-time)")
    ax.set_xlim(0, max(vals + [1]) * 1.2)
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    p = out / "comm_fraction.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)

    with_st = [r for r in runs if any(d.get("staleness") is not None for d in r["deliveries"])]
    if with_st:
        fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
        smax = max(d["staleness"] for r in with_st for d in r["deliveries"] if d.get("staleness") is not None)
        width = 0.8 / len(with_st)
        for j, r in enumerate(with_st):
            c = Counter(d["staleness"] for d in r["deliveries"] if d.get("staleness") is not None)
            tot = sum(c.values())
            xs = sorted(c)
            ax.bar([x + j * width for x in xs], [c[x] / tot for x in xs], width=width, label=r["name"])
        ax.set_xlabel("staleness of applied messages (receiver steps since the sender's step)")
        ax.set_ylabel("fraction of applied messages")
        ax.set_yscale("log")
        if smax > 30:
            ax.set_xscale("symlog")
        ax.legend(frameon=False, fontsize=7)
        fig.tight_layout()
        p = out / "staleness_hist.png"
        fig.savefig(p)
        plt.close(fig)
        paths.append(p)
    return paths


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="islandsim report")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None, help="output dir (default: first run dir)")
    args = ap.parse_args(argv)
    runs = [load_run(Path(r)) for r in args.runs]
    out = Path(args.out or args.runs[0])
    out.mkdir(parents=True, exist_ok=True)
    text = ("## Summary\n\n" + summary_table(runs) + "\n\n## Eval loss by step\n\n" + eval_table(runs)
            + "\n\n## Communication\n\n" + comm_table(runs) + "\n\n## Faults\n\n" + fault_table(runs) + "\n")
    (out / "report.md").write_text(text)
    paths = plots(runs, out)
    print(text)
    print("plots:", *map(str, paths))


if __name__ == "__main__":
    main()
