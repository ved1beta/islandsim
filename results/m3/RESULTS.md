# M3 results: link model, scenarios, faults, merge policies

Checkpoint: *all scenarios run, and the report shows the communication fraction and staleness
changing sensibly across scenarios.*

Two parts:

1. **150M timelines (dry runs)**: every scenario at full scale (148M params, 5700 steps, 2.99B
   tokens), timeline only. Communication, staleness, drops and fault recovery depend only on
   the timeline, so these numbers are exact for the 150M runs. `sweeps/m3_dry_150m.yaml`,
   output in `m3_dry_150m/`, about 1 s per scenario on a laptop.
2. **End to end at tiny scale** (`sweeps/m3_tiny_cpu.yaml`, output in `m3_tiny_cpu/`): every
   scenario trains for real (6.7M-param model, synthetic data, CPU, about 1 min each), including
   rejoin state transfers, drops and late merges. Step time is pinned to the 150M value
   (0.147 s), but payloads are the tiny model's (27 MB fp32), so its communication fractions are
   smaller than the 150M ones.

## 1. 150M timelines

| scenario | sim time (s) | goodput vs ideal DDP | comm-blocked | bytes sent | dropped | staleness (steps, mean/max) | notes |
|---|---|---|---|---|---|---|---|
| DDP, 8 GPUs | 840 | 1.000 | 0.0% | 0 | 0 | - | reference |
| DiLoCo 4x2 ideal | 840 | 1.000 | 0.0% | 811 GB | 0 | 0 / 0 | M2 setup |
| DiLoCo 2x4, 25 Gbps / 150 ms, H=100 | 855 | 0.982 | 1.8% | 68 GB | 0 | 0 / 0 | 0.27 s per sync, every 14.7 s |
| Streaming 2x4, same link | 840 | 1.000 | 0.0% | 67 GB | 0 | 1 / 1 | transfer hidden by tau=1 |
| internet, mesh (H=500, fp16) | 1,062 | 0.791 | 20.5% | 39 GB | 0 | 0 / 0 | p95 transfer 20 s, 1 stall (34 s) |
| internet, star | 1,068 | 0.786 | 21.1% | 39 GB | 0 | 0 / 0 | |
| internet, ring | 1,321 | 0.636 | 36.2% | 39 GB | 0 | 0 / 0 | 6 sequential hops each pay RTT/2 |
| internet, butterfly | 1,006 | 0.835 | 16.0% | 39 GB | 0 | 0 / 0 | avoids the 127 Mbit/s 0-3 link for big chunks |
| internet, H=50, fp32 | 5,498 | 0.153 | 84.7% | 811 GB | 0 | 0 / 0 | why OpenDiLoCo used H=500 + fp16 |
| straggler (0.4x), sync_wait | 2,100 | 0.400 | 45.0% | 811 GB | 0 | 0 / 0 | fast islands idle 60% of the time |
| straggler, drop_late 5 s | 1,410 | 0.596 | 30.3% | 744 GB | 342 | 0 / 0 | straggler cut off at step 3,827; 2.74B tokens |
| straggler, token_weighted + late, 5 s | 1,410 | 0.596 | 30.3% | 744 GB | 114 | 193 / 1,900 | late messages applied up to 465 s old |
| churn (island 3 down 4x) | 905 | 0.928 | 6.6% | 726 GB | 0 | 0 / 0 | 2.84B tokens; 196 steps of work lost |

Churn recovery, each of the 4 crashes: 44.2 s down (300 step-times), then 2.0 s to get a
donor's state (2.4 GB over 10 Gbps) and resume at the donor's step.

What changes sensibly:

- **Communication fraction tracks bandwidth / payload / H.** 25 Gbps costs DiLoCo 1.8%;
  internet links cost 20%; the same links with H=50 and fp32 cost 85%. "DDP over the same WAN"
  (all-reducing bf16 gradients every step over the slowest link) would take 176x longer than
  DiLoCo on the internet scenario and 2.6x longer on 25 Gbps.
- **Topology only moves timing.** On the internet links, butterfly (16%) < mesh (21%) ≈ star
  (21%) < ring (36%). The ring pays 2(n−1) = 6 sequential RTT/2 latencies and its slowest link
  on every send.
- **Staleness appears only where something is asynchronous.**
  - It is 0 under sync_wait.
  - It is exactly tau = 1 for Streaming.
  - With token_weighted + late merges it grows to 1,900 steps (465 s): the 0.4x straggler drifts
    further behind the fast islands every round.
- **Deadlines trade wall clock against tokens.** drop_late cuts the straggler scenario from
  2,100 s to 1,410 s, at the cost of 8% of the tokens; all 228 of the straggler's messages to
  the fast islands were dropped as late. A 5 s deadline per round is still long against
  7.4 s of compute: shorter deadlines would be the next thing to sweep (Direction 3).

Plots: `m3_dry_150m/comm_fraction.png`, `m3_dry_150m/staleness_hist.png`.

## 2. End to end, tiny model on CPU

| run | final eval loss | vs DDP | sim time (s) | comm-blocked | dropped | staleness mean/max | crashes |
|---|---|---|---|---|---|---|---|
| ddp | 1.1587 | | 29 | 0.0% | 0 | - | 0 |
| diloco_ideal | 1.1464 | -1.06% | 29 | 0.0% | 0 | 0 / 0 | 0 |
| diloco_25g | 1.1352 | -2.03% | 30 | 1.1% | 0 | 0 / 0 | 0 |
| streaming_25g | 1.1463 | -1.07% | 29 | 0.0% | 0 | 1 / 1 | 0 |
| streaming_25g_int4 | 1.1464 | -1.06% | 29 | 0.0% | 0 | 1 / 1 | 0 |
| internet | 1.1464 | -1.06% | 34 | 11.8% | 0 | 0 / 0 | 0 |
| straggler_sync | 1.1464 | -1.06% | 74 | 45.0% | 0 | 0 / 0 | 0 |
| straggler_droplate (2 s) | 1.1553 | -0.29% | 37 | 16.0% | 12 | 0 / 0 | 0 |
| straggler_tokw_late (2 s) | 1.2466 | +7.58% | 37 | 16.0% | 6 | 12.5 / 100 | 0 |
| churn | 1.1584 | -0.03% | 30 | 1.1% | 0 | 0 / 0 | 2 |

(Entropy floor of the synthetic data: 1.092 nats. 200 steps, global batch 32 x 128 tokens.)

- Every scenario trains to a finite loss; the churn run rejoins twice and ends in sync.
- `diloco_ideal`, `internet` and `straggler_sync` end at **the same loss to every printed
  digit** (1.1464): under sync_wait, links and stragglers change only the clock, never the
  math. That is the separation the simulator is built on.
- Applying stale pseudo-gradients (`token_weighted` with `include_late`) hurts: +7.6% vs DDP.
  Dropping them (`drop_late`) costs only 0.8% vs sync at half the wall clock. Tiny model and
  one seed: indicative, not a result.
- The 2-island runs have a per-island batch of 16 instead of 8, so they are not comparable
  with the 4-island ones at this scale.

Plots: `m3_tiny_cpu/loss_vs_tokens.png`, `loss_vs_simtime.png`, `comm_fraction.png`,
`staleness_hist.png`.

## Tests

114 tests pass on CPU (about 2.5 min). New in M3/M4/M5:

- required test 1: link determinism with jitter, loss and stalls;
- required test 5: drop_late, token_weighted and sync_wait;
- required test 6: fault recovery;
- required test 3: Streaming degenerates to DiLoCo;
- link and jitter statistics, queueing, the Mathis bound;
- per-send topology traffic: a ring round carries exactly one all-reduce;
- the stop rule for deadline policies;
- torchrun bit-identity with streaming, int4, drops and crash/rejoin;
- real-mode TCP.
