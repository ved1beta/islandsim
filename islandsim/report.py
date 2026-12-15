"""``islandsim report <run_dir> [<run_dir> ...] --out <dir>``: plots and a summary table.

M2 version: eval loss vs tokens, eval loss vs simulated wall clock, and a markdown table of
final eval loss, bits per byte, simulated time, goodput vs the first run, communication-blocked
fraction and bytes sent. Staleness histograms and per-link utilization arrive with M3.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from islandsim.metrics import read_metrics


def load_run(run_dir: Path) -> dict:
    rows = read_metrics(run_dir)
    final = json.loads((run_dir / "final_eval.json").read_text()) if (run_dir / "final_eval.json").exists() else {}
    meta = json.loads((run_dir / "run_meta.json").read_text())
    return {"name": run_dir.name, "evals": [r for r in rows if r["event"] == "eval"], "final": final, "meta": meta}


def summary_table(runs: list[dict], baseline: dict | None = None) -> str:
    base = baseline or runs[0]
    bt = base["final"].get("sim_time_s")
    bl = base["final"].get("eval_loss")
    hdr = ("| run | final eval loss | vs baseline | bits/byte | tokens | sim time (s) | goodput vs baseline "
           "| comm-blocked | bytes sent | real time (min) |\n|---|---|---|---|---|---|---|---|---|---|")
    lines = [hdr]
    for r in runs:
        f = r["final"]
        rel = f"{(f['eval_loss'] / bl - 1) * 100:+.2f}%" if bl else "-"
        good = f"{bt / f['sim_time_s']:.3f}" if bt and f.get("sim_time_s") else "-"
        lines.append(
            f"| {r['name']} | {f.get('eval_loss', float('nan')):.4f} | {rel} | {f.get('eval_bpb') or float('nan'):.4f} "
            f"| {f.get('tokens', 0) / 1e9:.2f}B | {f.get('sim_time_s', 0):,.0f} | {good} "
            f"| {f.get('comm_blocked_frac', 0) * 100:.1f}% | {f.get('bytes_sent', 0) / 1e9:.1f} GB "
            f"| {f.get('real_time_s', 0) / 60:.1f} |")
    return "\n".join(lines)


def eval_table(runs: list[dict]) -> str:
    steps = sorted({e["step"] for r in runs for e in r["evals"]})
    lines = ["| step | " + " | ".join(r["name"] for r in runs) + " |", "|---" * (len(runs) + 1) + "|"]
    for s in steps:
        vals = []
        for r in runs:
            e = next((e for e in r["evals"] if e["step"] == s), None)
            vals.append(f"{e['eval_loss']:.4f}" if e else "")
        lines.append(f"| {s} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def plots(runs: list[dict], out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    for xkey, xlabel, fname in [("tokens", "tokens (B)", "loss_vs_tokens.png"),
                                ("sim_time_s", "simulated wall clock (h)", "loss_vs_simtime.png")]:
        fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
        for r in runs:
            xs = [e[xkey] / (1e9 if xkey == "tokens" else 3600) for e in r["evals"]]
            ax.plot(xs, [e["eval_loss"] for e in r["evals"]], marker="o", ms=3, lw=1.6, label=r["name"])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("held-out loss (nats/token)")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
        lo = min(e["eval_loss"] for r in runs for e in r["evals"])
        ax.set_ylim(lo - 0.05, lo + 1.2)
        fig.tight_layout()
        p = out / fname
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
    text = "## Summary\n\n" + summary_table(runs) + "\n\n## Eval loss by step\n\n" + eval_table(runs) + "\n"
    (out / "report.md").write_text(text)
    paths = plots(runs, out)
    print(text)
    print("plots:", *map(str, paths))


if __name__ == "__main__":
    main()
