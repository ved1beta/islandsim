# M2 results: DDP vs DiLoCo (4 islands, ideal links), 150M

**Setup.** 148.3M-param Llama-style model on FineWeb-Edu (sample-10BT, Llama-2 32k
tokenizer). 5,700 steps × 512 seqs × 1,024 tokens = 2.99B tokens, one pass with no repeated
windows. Inner AdamW: lr 4e-4, warmup 1,000, cosine to 0, wd 0.1, betas (0.9, 0.95), clip 1.0.
bf16 autocast, 8×H100 on Modal.

- **DDP:** one island of 8 GPUs, global batch 512.
- **DiLoCo:** 4 islands × 2 GPUs, 128 seqs per island per step (same global batch, same
  tokens), H = 50, outer Nesterov with lr 0.7 and momentum 0.9, fp32 pseudo-gradients, ideal
  links, `sync_wait`.

Eval: held-out loss on the first 1,024 windows of the validation split (1.05M tokens), using
the global model.

| run | seed 0 | seed 1 | mean | vs DDP mean |
|---|---|---|---|---|
| DDP (1 × 8 GPUs) | 2.8741 | 2.8631 | 2.8686 | – |
| DiLoCo (4 × 2 GPUs, H=50) | 2.8490 | 2.8441 | 2.8466 | **−0.77%** |

Bits per byte: DDP 1.035 / 1.031, DiLoCo 1.026 / 1.024.

**Reading it honestly.**
- **The checkpoint target ("within ~1–2% of DDP") is met.** DiLoCo is not worse; it is
  0.77% *better*, and both DiLoCo seeds beat both DDP seeds at every one of the 12 evals.
- **The seed spread is 0.38% for DDP and 0.17% for DiLoCo.** Two seeds per arm can't support a
  confidence interval. "DiLoCo ≥ DDP here" is solid; the exact size of the gap is not.
- **The likely reason DiLoCo wins is untuned DDP, not DiLoCo being better.** Both arms use
  OpenDiLoCo's lr of 4e-4. In OpenDiLoCo that lr goes with a batch of 512 *per worker*; here
  DDP takes steps of 512 sequences while each DiLoCo island takes steps of 128 at the same lr.
  The DiLoCo scaling-laws paper found that with tuned learning rates, M > 1 islands is slightly
  *worse* than DDP at small scale. The original DiLoCo paper did report DiLoCo beating a
  data-parallel baseline with the same total batch. **Before quoting any DiLoCo-vs-DDP gap,
  sweep the DDP lr** (e.g. 4e-4, 8e-4, 1.2e-3).
- Simulated time is identical: 840 s each, so goodput is 1.000. This is expected with ideal
  links and the same per-GPU work. Links arrive in M3.
- 811 GB of pseudo-gradients were exchanged: 4 islands × 3 receivers × 114 syncs × 593 MB fp32.

**Real-time cost.** DiLoCo took 19.7 min of real time against DDP's 14.3–14.9 min, because the
v0 gloo transport moves 811 GB over loopback. This affects dollars only, not results.

Plots: `loss_vs_tokens.png`, `loss_vs_simtime.png`. Full table: `report.md`.
Run dirs: `runs/{ddp_baseline,diloco_4islands_ideal}_s{0,1}` (git 53d7612).

## Update: DDP learning-rate sweep (seed 0)

| run | eval @ 2000 | eval @ 4500 | final (5700) |
|---|---|---|---|
| DDP lr 4e-4 (mean of 2 seeds) | 3.150 | 2.894 | 2.8686 |
| DDP lr 8e-4 | 3.086 | 2.836 | **2.8085** |
| DDP lr 1.6e-3 | 3.067 | **2.812** | (preempted at step 4,500) |
| DiLoCo 4x2 lr 4e-4 (mean of 2 seeds) | 3.095 | 2.871 | 2.8466 |
| DiLoCo 4x2 lr 8e-4 | **3.062** | 2.857 | 2.8286 (rerun `diloco4_lr8e-4_s0b`) |

- With a tuned DDP learning rate, DDP beats DiLoCo at lr 4e-4: 2.8085 vs 2.8466 at the end, so
  DiLoCo is **1.4% worse**. At step 4,500, DDP at 1.6e-3 is 2.0% better than DiLoCo, and DDP's
  best lr may be higher still.
- DiLoCo gains from a higher inner lr too: at step 2,000 its lr-8e-4 run matches DDP at 1.6e-3.
  The fair gap needs both arms swept to the end; with the evidence so far it is somewhere
  around 0–2% in DDP's favour, consistent with the DiLoCo scaling-laws paper.
- The runs with lr ≠ 4e-4 ran on 4 GPUs (same global batch and math, different intra-island
  rank count) because the workspace allows 10 GPUs at once.

## Update 2: DiLoCo at lr 8e-4, run to the end (seed 0)

- **At the same inner lr (8e-4), DiLoCo 4x2 (H=50) is 0.7% worse than DDP: 2.8286 vs 2.8085.**
  Both arms improve from 4e-4 to 8e-4 (DDP −2.1%, DiLoCo −0.6%), so DDP gains more from tuning.
- DDP at 1.6e-3 was ahead of DDP at 8e-4 at step 4,500 (2.812 vs 2.836); DiLoCo at 1.6e-3 was
  never run. The best-vs-best gap is therefore ~0.7% or a little more, in DDP's favour. One seed.
- Quote: "DiLoCo (4 islands, H=50) lands within ~1% of a lr-tuned DDP baseline at 150M."
