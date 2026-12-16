# M4 results: Streaming DiLoCo + int-k compression with error feedback

**Setup.** 150M, 2 islands × 4 GPUs, 25 Gbit/s, 150 ms RTT, lognormal jitter, 2.99B tokens,
H=100. Streaming: 4 strided fragments, τ=1, α=0.5, outer lr 0.4.

| run | final eval loss | comm-blocked | bytes sent | sim time |
|---|---|---|---|---|
| DiLoCo, H=100 | **2.8553** | 1.8% | 67.6 GB | 855 s |
| Streaming DiLoCo, fp32 | 2.8870 | **0.0%** | 67.2 GB | 840 s |
| Streaming DiLoCo, int4 + EF | 2.8872 | **0.0%** | **8.7 GB** | 840 s |
| **Streaming DiLoCo, tuned** (outer lr 0.7, α 0.25, F 8) | **2.8363** | **0.0%** | ≈67 GB | 840 s |

- **Checkpoint: half met.**
  - Test 3 (Streaming with one fragment, τ=0, α=0 equals DiLoCo bit for bit) passes.
  - Streaming hides all communication on this link: 0.0% blocked against DiLoCo's 1.8%.
  - **But it does not match DiLoCo's loss: 2.8870 vs 2.8553, 1.1% worse.** That cost is far
    larger than the 1.8% of wall clock it saves at 25 Gbit/s. Untuned suspects, in order:
    mixing α=0.5 (the local model is pulled halfway back to a one-step-stale global), outer lr
    0.4 carried over from the paper's larger-scale setting, and only 4 fragments for 150M.
    One seed each.
- **int4 with error feedback is free here**: 7.8× fewer bytes and +0.0002 loss (2.8872 vs
  2.8870).
- **Bandwidth sweep** (timeline only, `comm_vs_bandwidth.png`, `../figures/3_bandwidth_sweep.png`):
  - With τ=1, Streaming hides only one step (0.15 s) per fragment, so at ≤ 2.5 Gbit/s it blocks
    almost as much as DiLoCo (1 Gbit/s: 23% vs 25%).
  - At 1 Gbit/s it needs τ=10 to get to 2%, and τ=20 to get to 0%.
  - At 0.25 Gbit/s a round's bytes take longer to send than the round's compute, so overlap
    can't help. Only compression does: int4 cuts the blocked time from 56% to 13%.
- Not comparable with M2's numbers: H=100 and 2 islands here vs H=50 and 4 islands, all at
  lr 4e-4.

## Update: Streaming tuned (seed 0)

The defaults were the problem. With outer lr 0.7 (DiLoCo's value), α 0.25 and 8 fragments, picked
from the free CPU sweep in `STREAMING_TUNE.md`, Streaming DiLoCo reaches **2.8363 vs DiLoCo's
2.8553 (0.7% better) while blocked 0% of the time vs 1.8%.** The M4 checkpoint ("Streaming hides
communication at similar loss") is now met. One seed; the int4 run used the old defaults and
should be repeated with the tuned settings.

## Update 2: int4 + error feedback on the tuned Streaming settings (seed 0)

Run `m4_streaming_25g_tuned_int4`: outer lr 0.7, α 0.25, 8 fragments, int4 + error feedback.
To fit the last of the Modal budget it was capped at 1,390 s of real time, so it stopped after the
step-4,000 eval (of 5,700). The comparison below is therefore step-matched against the fp32 tuned run.

| step | tuned fp32 | tuned int4 + EF | diff |
|---|---|---|---|
| 1000 | 3.5118 | 3.5136 | +0.05% |
| 2000 | 3.0898 | 3.0910 | +0.04% |
| 3000 | 2.9615 | 2.9617 | +0.01% |
| 4000 | 2.8879 | 2.8881 | +0.01% |

- Bytes over the full run (from `--dry-run`, which computes the same timeline): 67.3 GB fp32 vs
  8.67 GB int4, **7.8× fewer**, blocked 0% in both.
- The gap shrinks as training goes on (0.05% → 0.01%), so int4 is not expected to cost anything at
  step 5,700 either, but that final number was not measured. One seed.
