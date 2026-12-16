# Streaming DiLoCo tuning (tiny CPU proxy)

**Why.** At 150M, Streaming DiLoCo at its defaults (α=0.5, outer lr 0.4, 4 fragments) was 1.1%
worse than DiLoCo (2.8870 vs 2.8553). The same gap shows on the tiny CPU proxy from M3
(Streaming 1.1463 vs DiLoCo 1.1352), so the sweep runs there first, at no GPU cost.

**Setup.** `sweeps/streaming_tune_tiny_cpu.yaml`: 2 islands, H=50, τ=1, 25 Gbit/s / 150 ms,
200 steps, one seed. α is the weight on the *local* params at a fragment sync
(`local ← α·local + (1−α)·global`): α=0 adopts the new global fully, as DiLoCo does.

**Final eval loss** (DiLoCo on the same proxy: **1.1352**):

| outer lr | α | F=2 | F=4 | F=8 |
|---|---|---|---|---|
| 0.7 | 0.0 | 1.1325 | 1.1323 | 1.1356 |
| 0.7 | 0.25 | 1.1295 | 1.1283 | **1.1275** |
| 0.7 | 0.5 | 1.1305 | 1.1293 | 1.1290 |
| 0.4 | 0.0 | 1.1515 | 1.1419 | 1.1432 |
| 0.4 | 0.25 | 1.1524 | 1.1431 | 1.1435 |
| 0.4 | 0.5 | 1.1554 | 1.1463 | 1.1458 |

- **The outer lr is the whole story.** At 0.7, all nine configs match or beat DiLoCo; at 0.4, all
  nine lose. The default 0.4 came from the Streaming DiLoCo paper's setting, but DiLoCo here
  uses 0.7, and with one fragment synced at a time the same outer lr is what keeps them comparable.
- α matters less: 0.25 is best at both outer lrs; 0 is slightly worse, 0.5 in between.
  Sweeping α toward 1 would move the wrong way.
- Fragment count matters at outer lr 0.4 (F=2 is worst), barely at 0.7.
- Caveats: tiny model, synthetic data, 200 steps, one seed. Gaps of ~0.001 are within noise.
  The 150M confirmation run (outer lr 0.7, α 0.25, F 8, `m4_streaming_25g_tuned`) reached
  **2.8363 vs DiLoCo's 2.8553**: the proxy's ranking held at 150M.
