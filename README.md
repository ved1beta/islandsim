# islandsim

Simulate LLM training across **compute islands**: GPU clusters joined by slow, unreliable WAN
links. Islands train for real on one machine; communication timing comes from a seeded link
model, so runs are cheap and bit-reproducible. See [DESIGN.md](DESIGN.md).

Status: **M1** (single-island trainer). DiLoCo, links, faults and merge policies land in M2–M4.

## Install

```bash
uv venv --python 3.12 && uv pip install -e ".[data,report,dev]"
```

## Data prep

```bash
# FineWeb-Edu sample-10BT -> uint16 shards + meta.json (val = first 2000 docs)
islandsim prep-data --out data/fineweb_edu_3B --train-tokens 3000000000
```

No data is needed for tests or `scenarios/m1_tiny_cpu.yaml`: they use a seeded synthetic Markov
chain with a known entropy floor.

## Run

```bash
islandsim run scenarios/m1_tiny_cpu.yaml                 # ~1 min on CPU
islandsim run scenarios/m1_150m_1gpu.yaml -o data.path=/data/fineweb_edu_3B
islandsim run <scenario> -o train.seed=1 -o train.lr=3e-4  # dotted overrides
```

Each run writes `runs/<name>/` with `config.resolved.yaml`, `run_meta.json` (git hash,
versions, deviations), `metrics.jsonl` and `final_eval.json`.

## Tests

```bash
pytest -q     # CPU only, a few seconds
```

## Extending *(from M2)*

Algorithms, compressors and merge policies are small plugin classes; see DESIGN.md §2 for the
interfaces. This section gets worked examples once M2 lands.
