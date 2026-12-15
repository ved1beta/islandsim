# islandsim design

Status: M2 built (timeline, executor, DDP, DiLoCo, compressors, sync_wait). Sections marked
*(planned)* describe M3–M5.

## 1. Core idea: what the model sees vs how long it took

In virtual mode, islands train for real and exchange real tensors. **Timing comes from a model,
not from the clock**: compute time per step is computed from FLOPs, and transfer time is
sampled from a seeded link model. Neither depends on tensor values, so the whole communication
schedule is a pure function of (scenario, seed). That is what makes runs bit-identical while
islands still train in parallel.

## 2. Two-phase event loop

**Phase A: timeline builder (`timeline.py`, pure Python, no torch).**
Input: scenario + seed. Output: an ordered list of events, identical on every rank:

```
STEP(island, k, t)                     island's k-th optimizer step ends at sim time t
SEND(msg_id, src, dsts, origin_step, nbytes, t)
ARRIVE(msg_id, dst, t, consume_step)   consume_step = first dst step starting at or after t
BLOCK(island, t_from, t_to)            time blocked on communication (e.g. sync_wait)
CRASH(island, t) / REJOIN(island, t, pull_from)
```

- An island's step duration is `step_time_s / speed`. Slow islands get fewer STEP events per
  simulated second.
- The builder asks plugins only tensor-free questions: `OuterAlgorithm.schedule(island, step)`
  for what to send, `Compressor.nbytes(shapes)` for the payload size and `MergePolicy.ready(now,
  pending_meta)` for whether to block. That is the one change from the original spec's
  interfaces. It requires **data-independent payload sizes**, which int-k, fp16 and fixed-k
  top-k satisfy and entropy coding does not.

**Phase B: executor (`executor.py`).** Every rank walks the same timeline:

- A rank runs only its own island's STEP events.
- At SEND, the island leader encodes and posts the message point-to-point to each receiving
  leader. v0 uses gloo with CPU fp32 tensors, chosen for correctness rather than speed.
- At `consume_step`, the receiver waits for the message, then runs `on_receive` and `merge`.
- Messages are merged in sorted (origin_step, src) order, so float summation order is fixed.
- Real-time ordering cannot change results, because arrival times were fixed in Phase A.
- In tiny mode, several islands are time-multiplexed in one process by walking the same
  timeline. No `torchrun` is needed.

**Real mode (M5).** Same timeline, but SEND/ARRIVE times are measured from real TCP transfers.

**Implementation notes (M2).**
- Each island registers the apply point only for the rounds it sends itself. Schedules are
  step-based and shared by all islands, so every island registers the same rounds and no
  round is registered twice.
- `MergePolicy.decide` is tensor-free and returns either `Include(msg_ids, weights,
  resume_time)` or `Wait(until)`. `MergePolicy.combine` aggregates the decoded tensors (a
  weighted sum by default). **Deviation from the spec:** `combine` returns the aggregated
  pseudo-gradient, not new global params, because the outer optimizer belongs to the algorithm.
- Wire format: one flat uint8 tensor per message. Each island applies the *decoded* version of
  its own message too, so all islands compute identical global params under symmetric
  delivery.
- Stochastic rounding draws from a generator seeded by (seed, msg_id), so it is deterministic.
- Verified: a 2-process `torchrun` run (gloo, CPU) matches the single-process run **bit for
  bit**, both uncompressed and with int-4 (`tests/test_diloco.py`).
- Real-time cost of the v0 gloo transport: at 150M with 4 islands (811 GB moved over loopback
  per run), DiLoCo took 19.7 min of real time against DDP's 14.3 min. That is roughly 28%
  overhead in dollars, but simulated time and results are unaffected. Moving payloads with
  NCCL between leaders is the obvious fix if this starts to matter.

## 3. Global state and topology *(planned)*

Each island holds its own copy of the global parameters and outer-optimizer state, and merges
what it has received. With symmetric delivery all copies stay identical (DiLoCo + all-reduce).
With asymmetric delivery they can diverge, as they would in reality. **Topology only changes
timing**: star adds a hop through the hub; ring and butterfly use all-reduce cost formulas.
True gossip semantics are out of scope for v0.

## 4. Timing model

- **Compute.** `step_time = 6 · N · tokens_per_step / (gpus · peak_flops · MFU)`. Defaults are
  989 TFLOP/s (H100 SXM dense BF16) and MFU 0.40, the value Streaming DiLoCo assumes. A
  scenario can override it with `timing.step_time_s`. Measured step times are logged
  separately and never used, because they would break determinism.
- **Links** *(planned, M3)*. A transfer takes `nbytes / effective_bw + RTT/2 + jitter`.
  - `effective_bw = min(bandwidth, streams · MSS / (RTT · √loss))`. This is the Mathis TCP
    bound, so `loss_rate` slows transfers rather than dropping messages. At 150 ms and 1%
    loss a single stream gets about 0.8 Mbit/s, so `streams` matters a lot.
  - Messages miss a deadline only through `stall` events and connection resets.
- **Goodput.** The DDP baseline is timed on an ideal intra-cluster fabric, which is the upper
  bound. Reports also show "DDP over this WAN", computed from the link model.

## 5. Reference recipe (OpenDiLoCo `train_diloco_torch.py`), and where we differ

| Item | OpenDiLoCo | islandsim | Why |
|---|---|---|---|
| Inner optimizer | AdamW lr 4e-4, wd 0.1 on all params, betas (0.9, 0.95), clip 1.0 | same | |
| LR schedule | HF cosine with warmup (1000), decays to 0 | same (`min_lr_ratio: 0`) | |
| Outer step | Δ = offloaded − local; all-reduce AVG; reset to offloaded; SGD Nesterov lr 0.7, momentum 0.9; re-offload | same *(M2)* | |
| H | counted in optimizer steps | same | |
| Batch | `batch_size` is **per worker** (division commented out) | `global_batch_seqs` is the total over all GPUs | Lets DDP and DiLoCo be compared at equal global batch and equal tokens. Every comparison table states this. |
| Precision | fp16 + GradScaler by default | bf16 autocast on CUDA, fp32 on CPU | bf16 needs no scaler; fp32 on CPU for exact tests |
| Tokenizer | Mistral-7B 32k (gated on the Hub) | Llama-2 32k (`hf-internal-testing/llama-tokenizer`) | Ungated; same vocab size and fits uint16 |
| Data | C4, streamed, `split_dataset_by_node` | FineWeb-Edu pre-tokenized memmap shards | Per spec; deterministic window sharding |
| Model | HF `LlamaForCausalLM` (`llama-150m-fresh`) | own Llama-style module, presets below | No transformers dependency at train time |

Streaming DiLoCo (arXiv 2501.18512, Algorithm 2) *(planned, M4)*:
- Fragments are strided groups of about 3 transformer blocks.
- Fragment p syncs when (t − t_p) mod H = 0. The paper's text writes t + t_p, but the
  algorithm and its worked example use t − t_p.
- After τ steps, θ̃ = OuterOpt(θ^(t−τ−H), Δ). The outer step starts from the params before the
  send, not the current ones.
- Mixing: θ ← α·θ_local + (1−α)·θ̃.
- Defaults: τ = 1, α = 0.5, outer lr 0.4 (the paper's tuned value), momentum 0.9 (not
  confirmed in the paper).
- 4-bit E3M0 quantization is applied before the reduce, with fp32 accumulation.

## 6. Model presets

| Preset | d_model | layers | heads | ffn | Params (32k vocab, untied) |
|---|---|---|---|---|---|
| tiny | 256 | 8 | 4 | 704 | ~23M |
| 150M | 768 | 12 | 12 | 2560 | ~148M |
| 400M | 1024 | 24 | 16 | 3072 | ~393M |
| 1B | 2048 | 16 | 16 | 6144 | ~1.0B |

RMSNorm, RoPE (θ = 10000), SwiGLU, no biases. Init is N(0, 0.02), with residual output
projections scaled by 1/√(2L). These presets are our own; they don't match
`PrimeIntellect/llama-150m-fresh` exactly.

## 7. Data

- Documents are separated by EOS; shards are uint16 memmaps.
- Validation is the first `--val-docs` documents of the stream; training is everything after.
- Every split is cut into non-overlapping (seq_len+1)-token windows. A permutation of window
  indices, seeded by `[seed, epoch]`, is dealt round-robin to islands, then to ranks within an
  island, so islands are disjoint.
- Eval uses the first `eval_seqs` validation windows, the same for every run.
- Bits per byte = mean loss / ln 2 / (validation bytes / validation tokens). This uses the
  aggregate byte/token ratio of the validation split, not per-window byte counts, which is a
  small approximation.
- The synthetic source is a seeded sparse Markov chain with an exactly known entropy rate. It
  gives tests and smoke runs a loss floor with no download.

## 8. Determinism

- `torch.use_deterministic_algorithms(True, warn_only=True)`.
- Model init draws from a private RNG seeded by `train.seed` and leaves the global RNG alone.
- Data order depends only on the seed.
- MPS is opt-in only, because its kernels are not deterministic across runs.
- CUDA bf16 runs are deterministic on the same hardware and software, but not across GPU
  types.

## 9. Compression findings

- **Error feedback is only safe with contractive compressors.** Stochastic rounding is
  unbiased, but at ≤ 2 bits with an absmax scale its error is larger than the signal, so the
  EF residual grows:
  - 2-bit stochastic: residual RMS about 5.6× the input after 200 steps;
  - 1-bit stochastic: diverges geometrically.
- Nearest rounding, and stochastic rounding at ≥ 4 bits, stay bounded.
- So 1-bit is implemented as scaled sign (sign(x)·mean|x| per block), the standard
  EF-signSGD compressor, and 2-bit stochastic + EF raises a warning.
- This is a design constraint for Direction 2, not just an implementation detail.

## 10. Known limitations

- The link model is an analytic TCP abstraction. It does not model slow start, congestion
  collapse, or correlated loss across streams; M5 validates it against real transfers.
- Payload sizes must be data-independent (see §2).
- The topology does not change merge semantics (see §3).
- Bits per byte uses the validation split's average bytes per token.
