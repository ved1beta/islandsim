# M5 results: real mode (minimal)

Checkpoint: *actual TCP transfer between island leaders with token-bucket shaping; measured
transfer times match the link model within 20% for a few configs.*

## linkbench (`islandsim linkbench --count 8`)

One shaped TCP connection on loopback (MacBook, CPU otherwise idle), 8 messages per config, one
at a time. The jitter and stall draws are the same as the model's (same seed, same RNG stream),
so each ratio compares the same sampled transfer.

| config | message | model mean (s) | measured mean (s) | measured / model: mean [min, max] | all within 20% |
|---|---|---|---|---|---|
| 1 Gbit/s, 20 ms | 10 MB | 0.0900 | 0.0914 | 1.016 [1.007, 1.022] | yes |
| 100 Mbit/s, 150 ms, lognormal jitter | 5 MB | 0.4906 | 0.4917 | 1.002 [1.002, 1.003] | yes |
| 5 Gbit/s, 50 ms | 100 MB | 0.1850 | 0.1961 | 1.060 [1.045, 1.091] | yes |
| 500 Mbit/s, 80 ms, loss 1e-5, 4 streams (Mathis: 185 Mbit/s) | 20 MB | 0.9064 | 0.9097 | 1.004 [1.002, 1.007] | yes |
| 1 Gbit/s, 30 ms, 50% stalls of 0.5 s | 1 MB | 0.2217 | 0.2234 | 1.018 [1.002, 1.034] | yes |
| 25 Gbit/s, 150 ms | 200 MB | 0.1390 | 0.1462 | 1.052 [1.033, 1.085] | yes |

All six configs are within 20% (worst single message: +9%). The error grows with bandwidth:
above a few Gbit/s, copying and Python pacing on loopback start to show. In earlier runs the
first one or two messages on a fresh 25 Gbit/s connection came in 18–27% slow (connection and
buffer warm-up); this run stayed under 9%. Raw numbers: `linkbench.json`.

## A training run in real mode

`scenarios/tiny_cpu_real.yaml`: tiny model, 2 islands, DiLoCo H=10, 1 Gbit/s / 40 ms /
lognormal jitter, payloads over shaped TCP.

- Final eval loss **1.2104392349720001** in real mode, and **the same value** in virtual mode
  (`-o mode=virtual`). Same bytes, same op order, same model.
- 40 messages of 27 MB: measured / modeled transfer time 1.006 on average (p5 1.004, p95
  1.008); all 40 within 20%.

## What real mode is and is not

- Bytes really move, shaped by a FIFO link queue, stalls, a token bucket at the (Mathis-bounded)
  bandwidth, and a delay line for RTT/2 + jitter.
- The virtual timeline still decides the op order and every merge decision. Real mode measures
  how long the real transfers took; it does not let them steer the run. An online event loop
  where arrivals drive decisions is the next step, for Direction 1. It was deliberately not
  built here (DESIGN.md §11).
- Loopback has no real loss, congestion or slow start: this validates the shaping, not WAN TCP.
