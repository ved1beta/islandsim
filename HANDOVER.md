# Handover

State of islandsim as of 2026-12-16, and what to pick up next.

## What exists

All six spec milestones are done:

| milestone | what it is | notes |
|---|---|---|
| M0 | design | `DESIGN.md` |
| M1 | single-island trainer | 150M Llama-style model on FineWeb-Edu |
| M2 | DDP + DiLoCo in virtual mode | `results/m2/RESULTS.md` |
| M3 | links, topologies, faults, merge policies, scenarios | `results/m3/RESULTS.md` |
| M4 | Streaming DiLoCo + int-k compression with error feedback | `results/m4/RESULTS.md` |
| M5 | real mode: shaped TCP between islands | `results/m5/RESULTS.md` |

There are 116 tests (`pytest -q`, CPU only, about 2.5 min). They cover bit-identity under torchrun and real-mode TCP. Every run is deterministic given its seed.

How it works, in one line: a tensor-free discrete-event timeline (`islandsim/timeline.py`) decides when every step, send, apply, drop, crash and rejoin happens; the executor (`islandsim/executor.py`) replays it with real tensors. The network changes only the clock, never the math. Full detail is in `DESIGN.md`.

## Results so far (150M, 2.99B tokens, one pass)

| comparison | result | caveat |
|---|---|---|
| DiLoCo 4×2 (H=50) vs DDP, both lr 4e-4 | DiLoCo 0.77% better (2 seeds each) | DDP was untuned |
| DDP vs DiLoCo 4×2 (H=50), both at lr 8e-4 | **DDP 0.7% better** (2.8085 vs 2.8286) | 1 seed. DDP at 1.6e-3 may be better still; DiLoCo at 1.6e-3 not run |
| DiLoCo vs Streaming DiLoCo, 25 Gbps / 150 ms | Tuned Streaming (outer lr 0.7, α 0.25, 8 fragments): **0.7% better** (2.8363 vs 2.8553) and blocked 0% vs 1.8% | At the old defaults (outer lr 0.4, α 0.5, 4 fragments) Streaming was 1.1% worse. Tuning came from a free CPU sweep (`results/m4/STREAMING_TUNE.md`). 1 seed |
| Streaming fp32 vs Streaming int4 + error feedback | 7.8× fewer bytes (67.3 → 8.7 GB), same loss: 2.8879 vs 2.8881 at step 4,000 on the tuned settings; 2.8870 vs 2.8872 at the end on the old defaults | 1 seed. The tuned int4 run was capped at step ~4,300 by budget |
| Time blocked on communication, by scenario (timeline only) | ideal 0%, 25 Gbps 1.8%, internet mesh 20.5%, ring 36.2%, slow island 45%, internet H=50 fp32 84.7% | simulated |
| Slow island at 0.4× speed: wait vs drop late vs fold late updates back in | loss ±0% / +0.8% / +8.7% (toy CPU model); wall clock 2,100 s → 1,410 s with drop_late (150M timeline) | the loss numbers are from the toy model, not 150M |
| Real TCP vs link model | within 9% on all 6 configs; trained model bit-identical to virtual mode | loopback only |

DDP at lr 1.6e-3 reached 2.812 at step 4,500 before it was preempted (DiLoCo at lr 4e-4 was at 2.871 there).

## Open items

1. **Baselines are settled enough to build on** (done 2026-12-16): DiLoCo is 0.7% behind DDP at matched lr, and tuned Streaming beats DiLoCo. Use the tuned Streaming settings (outer lr 0.7, α 0.25, 8 fragments) for everything built on Streaming. Still open, if budget allows: DDP and DiLoCo at lr 1.6e-3, a second seed, (int4 on the tuned settings is done, to step 4,000).
2. **α convention:** in islandsim α is the weight kept on the local params. Moving toward DiLoCo means α → 0, not α → 1.
3. **Pick a research direction.** Recommended first: **merge policies for slow or failing islands.**
   - It has the strongest early signal (dropping late updates: −33% wall clock for +0.8% loss).
   - It is cheap: mostly CPU and timeline-only dry runs.
   - Candidates to beat both waiting and dropping: staleness-weighted merges, partial folding of late updates.
   - Runner-up: low-bit compression (how far below int4 can error feedback go? It blows up with stochastic rounding at ≤ 2 bits; scaled sign is the fallback).
4. **Decide scope:** does this replace or run alongside the speculative-decoding × RL plan? That decides how much GPU budget goes here.

## Running things

Commands from the repo root:

```bash
uv venv --python 3.12 && uv pip install -e ".[data,report,dev]"
```

```bash
.venv/bin/islandsim run scenarios/tiny_cpu_smoke.yaml
```

```bash
.venv/bin/islandsim run scenarios/diloco_4islands_straggler.yaml --dry-run
```

```bash
.venv/bin/islandsim sweep sweeps/m3_tiny_cpu.yaml
```

```bash
.venv/bin/python -m pytest -q
```

- `--dry-run` computes only the timeline: timing, comm-blocked fraction, staleness, bytes. It needs no GPU, and every 150M number marked "simulated" or "timeline only" above came from it.
- Override any config value with `-o key=value`, e.g. `-o algorithm.params.H=100`.
- `islandsim report runs/a runs/b --out runs/cmp` writes tables and plots comparing runs.

### GPU runs on Modal

- The $120 Modal credit is used up (the last ~$7 went to the tuned int4 run on 2026-12-16).
- `train_multi --max-seconds N` stops training after N seconds of real time and still saves the evals so far (budget cap).
- Volumes: `islandsim-data` (tokenized FineWeb-Edu shards) and `islandsim-runs` (run outputs).
- Always launch detached, with the image builder pinned:

```bash
export MODAL_IMAGE_BUILDER_VERSION=2025.06; .venv/bin/modal run --detach modal_app.py::train_multi --nproc 4 --scenario scenarios/diloco_4islands_ideal.yaml --name <run_name> --overrides "<key=value;key=value>"
```

- Fetch a finished run: `.venv/bin/modal volume get islandsim-runs <run_name> runs/`

Gotchas:

- **The workspace limit is 10 GPUs at once.** 8-GPU jobs queue behind each other, so prefer the 4-GPU function (`--nproc 4`). It does the same math with a different rank count per island.
- **H100 containers get preempted.** A restarted run starts from step 0. `modal_app.py` moves the old run directory aside as `<name>.preempted-<timestamp>`.
- **A network blip during launch can cancel a detached run before it starts.** Check `modal app list` after launching.
- Overrides on the command line are separated by `;` when values contain commas.
- 4-GPU runs used `timing.step_time_s=0.14736816453112234` so their simulated clock matches the 8-GPU runs.

## Where things are

| path | contents |
|---|---|
| `islandsim/` | the package (timeline, executor, link and topology models, faults, merge policies, algorithms, real-mode transport) |
| `scenarios/` | YAML scenarios (ideal, 25 Gbps, internet, straggler, churn, streaming, CPU smoke tests) |
| `sweeps/` | sweep definitions used for the M3/M4 results |
| `results/m2`–`m5/` | result notes, reports and plots for each milestone |
| `results/figures/` | figure scripts, tweet images (`tweets/`, `tweets_v2/`), `TWEETS.md`, `TEASER.md` |
| `docs/overview.png` | the overview image at the top of the README |
| `runs/` (not in git) | downloaded run directories; re-fetch from the `islandsim-runs` volume |

## Known limitations

- Failure detection is perfect, and a crashed island rejoins from a donor's state over the direct link.
- Link queues are FIFO in call order rather than start-time order, which slightly overestimates contention for star/ring/butterfly.
- Real mode runs over loopback only; it validates the shaping, not a real WAN.
- Several headline results rest on a single seed (Streaming, int4, all lr ≠ 4e-4 runs).
- In the overview image, the islands are labelled "GPU cluster (simulated)"; the islands train for real and only the links are simulated.
