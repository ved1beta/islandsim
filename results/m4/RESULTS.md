# M4 results: Streaming DiLoCo + int-k compression with error feedback

**Setup.** 150M, 2 islands × 4 GPUs, 25 Gbit/s, 150 ms RTT, lognormal jitter, 2.99B tokens,
H=100. Streaming: 4 strided fragments, τ=1, α=0.5, outer lr 0.4.

| run | final eval loss | comm-blocked | bytes sent | sim time |
|---|---|---|---|---|
| DiLoCo, H=100 | *pending* (`m4_diloco_25g` on the Modal volume) | 1.8% | 67.6 GB | 855 s |
| Streaming DiLoCo, fp32 | 2.8870 | **0.0%** | 67.2 GB | 840 s |
| Streaming DiLoCo, int4 + EF | 2.8872 | **0.0%** | **8.7 GB** | 840 s |

- **Checkpoint.**
  - Test 3 (Streaming with one fragment, τ=0, α=0 equals DiLoCo bit for bit) passes.
  - Streaming's communication-blocked fraction is 0.0% against DiLoCo's 1.8%, on the same link.
  - The DiLoCo loss run (the "at similar loss" half) was cancelled by a client network blip,
    then relaunched; it is queued on Modal. Its communication numbers come from the timeline
    and are exact.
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
