# islandsim

![islandsim overview](docs/overview.png)

Simulate LLM training across **compute islands**: GPU clusters joined by slow, unreliable WAN
links. Islands train for real (on one machine, or one GPU each under `torchrun`); communication
*timing* comes from a seeded link model, so runs are cheap and bit-reproducible. See
[DESIGN.md](DESIGN.md) for the event loop, the timing model and its limits.

Implemented: DDP baseline, DiLoCo, Streaming DiLoCo; identity / fp16 / bf16 / int-k (stochastic
rounding + error feedback) compressors; sync_wait / drop_late / token_weighted merge policies;
links with bandwidth, RTT, jitter, Mathis loss bound, stalls and per-link queues; mesh / star /
ring / butterfly topologies; crash-and-rejoin and slowdown faults; a minimal real mode with
shaped TCP between island leaders. Results: [results/m2](results/m2/RESULTS.md),
[results/m3](results/m3/RESULTS.md), [results/m4](results/m4/RESULTS.md), [results/m5](results/m5/RESULTS.md).

## Install

```bash
uv venv --python 3.12 && uv pip install -e ".[data,report,dev]"
```

## Data prep

```bash
# FineWeb-Edu sample-10BT -> uint16 shards + meta.json (val = first 2000 docs)
islandsim prep-data --out data/fineweb_edu_3B --train-tokens 3000000000
```

Tests, `tiny_cpu_smoke.yaml` and `m1_tiny_cpu.yaml` need no data: they use a seeded synthetic
Markov chain with a known entropy floor.

## Run

```bash
islandsim run scenarios/tiny_cpu_smoke.yaml                   # 2 islands, DiLoCo, CPU, ~1 min
islandsim run <scenario> -o train.seed=1 -o algorithm.params.H=100   # dotted overrides (YAML values)
islandsim run <scenario> --dry-run                            # timeline only: timing, comm, staleness
torchrun --nproc_per_node 8 -m islandsim.cli run scenarios/diloco_4islands_ideal.yaml   # one GPU per rank
islandsim sweep sweeps/m3_dry_150m.yaml                       # several runs + one report
islandsim report runs/a runs/b --out runs/cmp                 # tables + plots
islandsim linkbench                                           # real TCP transfers vs the link model
```

On Modal (8xH100): `modal run --detach modal_app.py::train_multi --scenario <yaml> --name <run>`;
see the docstring in `modal_app.py`.

Each run writes `runs/<name>/`: `config.resolved.yaml`, `run_meta.json` (git hash, versions,
deviations), `metrics.jsonl` (+ `metrics.island<i>.jsonl` from other island leaders under
torchrun), `deliveries.jsonl` (every message: send/arrival time and step, staleness, drops) and
`final_eval.json` (loss, bits/byte, simulated time, goodput, communication, faults).

### Scenarios

| scenario | what it models |
|---|---|
| `ddp_baseline.yaml` | 150M, 8 GPUs as one data-parallel job (the reference) |
| `diloco_4islands_ideal.yaml` | 4 islands x 2 GPUs, DiLoCo H=50, infinite bandwidth, zero latency |
| `diloco_2islands_25gbps_150ms.yaml` | 2 x 4 GPUs over 25 Gbps / 150 ms, DiLoCo H=100 |
| `streaming_diloco_2islands_25gbps.yaml` | same link, Streaming DiLoCo (4 fragments, tau=1, alpha=0.5) |
| `diloco_4islands_internet.yaml` | 4 sites, 127-935 Mbit/s, 40-250 ms, loss, stalls; H=500, fp16 |
| `diloco_4islands_straggler.yaml` | one island at 0.4x speed |
| `diloco_4islands_churn.yaml` | one island crashes every 1500 steps, down for 300, rejoins from a donor |
| `tiny_cpu_smoke.yaml` | tiny model, 2 islands, CPU, < 5 min |

The 150M scenarios read `/data/fineweb_edu_3B` (the Modal volume); override `data.path` locally.
`sweeps/m3_tiny_cpu.yaml` runs every scenario end to end at tiny scale on CPU.

### Scenario file reference

```yaml
islands:                       # one entry per island
  - {gpus: [0, 1], speed: 1.0, faults: [{type: crash, at_step: 500, down_steps: 300, every: 1500},
                                         {type: slow, from_step: 100, to_step: 200, factor: 0.5}]}
links:                         # "default", "i-j" (both directions) or "i>j" (one direction)
  default:
    bandwidth_gbps: 10         # omit for infinite
    rtt_ms: 50
    jitter: {dist: lognormal, median_ms: 2, sigma: 0.5}   # none | normal(mean_ms,std_ms) | lognormal | pareto(scale_ms,alpha)
    loss_rate: 1.0e-5          # Mathis bound with `streams` TCP streams and `mss_bytes`
    streams: 8
    stall: {prob: 0.01, duration_s: 30}
topology: mesh                 # mesh | star (topology_hub) | ring | butterfly
algorithm: {name: diloco, params: {H: 50, outer_lr: 0.7, outer_momentum: 0.9}}
compressor: {name: intk, params: {bits: 4, block_size: 256, stochastic: true, error_feedback: true}}
merge_policy: {name: drop_late, params: {deadline_s: 5}}
mode: virtual                  # or real: payloads over shaped local TCP (real_port_base: 29700)
timing: {peak_tflops: 989, mfu: 0.4}   # or step_time_s: 0.15
```

## Tests

```bash
pytest -q     # CPU only, ~2 min; includes torchrun (gloo) bit-identity and real-mode TCP tests
```

The seven required tests: 1 `test_link.py::test_link_model_determinism`,
2 `test_diloco.py::test_diloco_degenerates_to_plain_training`,
3 `test_streaming.py::test_streaming_degenerates_to_diloco`,
4 `test_compress.py` (error feedback lossless over time),
5 `test_merge.py` + `test_timeline.py::test_sync_wait_blocks_for_transfer`,
6 `test_faults.py::test_fault_recovery_rejoins_from_global`,
7 `test_diloco.py::test_tiny_cpu_smoke_reproducible`.

## Extending

Every plugin has a tensor-free half (used to build the timeline before any tensor exists) and a
tensor half (used when the timeline is replayed). Register new classes in the package's
`build_*` function.

**Outer algorithm** (`islandsim/algorithms/`): subclass `OuterAlgorithm`.

```python
class MyAlgo(OuterAlgorithm):
    name = "my_algo"
    def fragments(self, param_names):        # which params travel together (default: one fragment)
        ...
    def schedule(self, island, step):        # tensor-free: what to send after `step`
        return [SendSpec(fragment=0, tau=0)] if step % 50 == 0 else []
    def init_island(self, state, frags): ... # per-island state in state.data
    def outgoing(self, state, fragment):     # flat fp32 tensor to send (e.g. a pseudo-gradient)
        ...
    def on_receive(self, state, fragment, origin_step, delta):   # merged tensor from the policy
        ...
    def global_params(self, state):          # what to evaluate (None = the local model)
        ...
    # optional, for crash/rejoin: state_numel / export_state / import_state
```

**Compressor** (`islandsim/compress/`): subclass `Compressor`; `nbytes(numel)` must be exact and
data-independent; `_encode(x, gen) -> uint8 tensor` and `decode(payload, numel) -> fp32`. Error
feedback (`error_feedback=True`) is handled by the base class; use it only with contractive
compressors (DESIGN.md §9).

**Merge policy** (`islandsim/merge/`): subclass `MergePolicy`. `decide(ctx)` sees delivery
metadata only (sources, origin step, tokens, send/arrival times, the expected senders, late
messages of earlier rounds) and returns `Include(msg_ids, weights, resume_time)` or
`Wait(until)`. `combine(deltas, weights)` aggregates tensors (weighted sum by default). Set
`waits_for_all = False` for deadline policies and `uses_late = True` if it may apply earlier
rounds' late messages.

**Link / topology**: `LinkModel.sample_hop` times one hop; `Topology.multicast` decides the hops
for one send. Both are tensor-free and must draw a fixed number of random numbers per call.
