# islandsim design

Status: M0–M5 built. Virtual mode (timeline + executor) with DDP, DiLoCo and Streaming DiLoCo;
link model, topologies, faults and three merge policies; a minimal real mode (shaped local TCP).

## 1. Core idea: what the model sees vs how long it took

In virtual mode, islands train for real and exchange real tensors. **Timing comes from a model,
not from the clock**: compute time per step is computed from FLOPs, and transfer time is
sampled from a seeded link model. Neither depends on tensor values, so the whole communication
schedule is a pure function of (scenario, seed). That is what makes runs bit-identical while
islands still train in parallel.

## 2. Two-phase event loop

**Phase A: timeline builder (`timeline.py`, pure Python, no torch).** A discrete-event
simulation over islands produces one ordered op list, identical on every rank:

```
StepOp(island, k, t_start, t_end)        inner step k
SendOp(island, msg_id, fragment, origin_step, dsts, nbytes)
ApplyOp(island, apply_step, fragment, origin_step, msgs, weights, t_ready, t_resume)
StepEndOp(island, k, t_resume, blocked_s)
DropOp(island, msg_id, src)              receiver will never apply this message: drain it
CrashOp(island, step, t, lost_steps)
JoinOp(island, donor, step, msg_id, nbytes, t_up, t_join, t_crash)
```

- An island's step k takes `step_time / (speed · slow_factor(k))`.
- After step k it sends what `OuterAlgorithm.schedule(island, k)` asks for, to every *active*
  island, timed by `Topology.multicast` on the link model. Each send registers an apply point at
  step k+τ (τ = 0 for DiLoCo).
- At an apply point the island asks `MergePolicy.decide(ctx)`. The context holds the deliveries
  of this round known so far, the senders it should expect, and late messages of earlier rounds.
  The answer is `Include(msg_ids, weights, resume_time)` or `Wait(until)`. A waiting island is
  parked and re-checked when a new message is sent, when an island crashes, or at `until`.
- Expected senders for round (fragment f, origin k) at island i: everyone who sent it with i
  among the destinations, plus every active island that joined before step k and has not
  reached step k yet.
- Messages a receiver will never apply (the rest of a closed round, messages to a crashed
  island, leftovers at the end) get a `DropOp` placed after their `SendOp`, so transports can
  drain them.
- **End of run.** Under policies that wait for everyone, every island runs to `total_steps`.
  Under deadline policies (`waits_for_all = False`) the run ends when the eval island finishes;
  islands still behind (a straggler) are cut off there, and the tokens they did not train are
  missing from the token count. This is what makes drop_late's wall-clock gain visible.
- The builder asks plugins only tensor-free questions, which requires **data-independent
  payload sizes**. int-k, fp16 and fixed-k top-k satisfy this; entropy coding does not.

**Phase B: executor (`executor.py`).** Every rank walks the same op list (its own islands'
ops, plus `JoinOp`s where it is the donor):

- A rank runs only its own island's steps.
- At a `SendOp` the island leader computes the outgoing tensor, encodes it (stochastic rounding
  draws from a generator seeded by (seed, msg_id)), and posts it to every destination leader.
- At an `ApplyOp` the leader decodes the chosen messages (its own included, so all islands
  apply the same decoded values), combines them in the decision's fixed order, and broadcasts
  the result inside the island; then `on_receive` runs on every rank.
- At a `JoinOp` the donor leader packs [global params, outer momentum, AdamW moments and step]
  into one fp32 tensor and sends it; the joiner loads it, sets its local params to the global
  params and its LR schedule to the donor's step.
- In single-process mode several islands are time-multiplexed on one device by walking the
  same op list; no `torchrun` is needed.
- Verified: `torchrun` (gloo, CPU) runs reproduce single-process runs bit for bit for DiLoCo
  (identity, int-4), Streaming DiLoCo with int-4, and a 3-island run with drop_late, a
  straggler and repeated crash/rejoin (`tests/test_distributed.py`).

**Implementation notes.**
- Each island registers apply points only for the rounds it sends itself; schedules are
  step-based, so every island registers the same rounds.
- **Deviation from the spec:** `MergePolicy.combine` returns the aggregated pseudo-gradient,
  not new global params, because the outer optimizer (Nesterov) belongs to the algorithm.
- Wire format: one flat uint8 tensor per message.
- Real-time cost of the v0 gloo transport: at 150M with 4 islands (811 GB moved over loopback
  per run), DiLoCo took 19.7 min of real time against DDP's 14.3 min. Simulated time and
  results are unaffected. Moving payloads with NCCL between leaders is the fix if it matters;
  NCCL has no message tags, so dropped messages would need care.

## 3. Global state and topology

Each island holds its own copy of the global parameters and outer-optimizer state and merges
what it has received. With symmetric delivery (sync_wait) all copies stay identical, as in
DiLoCo with all-reduce. Under drop_late they diverge (a straggler applies everyone's messages,
the fast islands drop the straggler's), as they would in reality.

**The topology only changes timing** (`topology.py`). A send is timed once, as a multicast:

- **mesh**: an independent unicast to each destination, each on its own directed link queue.
- **star**: the sender uploads the full payload to the hub, which forwards 1/(n−1) of it to each
  other island. Over a round the forwarded shares add up to one payload per downlink, which is
  what a hub that broadcasts the reduced result sends.
- **ring**: the sender's share of a ring all-reduce: 2(n−1) sequential hops of nbytes/n along the
  ring. Summed over the n senders, each link carries 2(n−1)/n × nbytes, the traffic of one
  all-reduce.
- **butterfly**: the sender's share of recursive halving/doubling (log₂n hops down, then back).

Collectives are charged per sender rather than as one joint operation; links are FIFO queues,
so concurrent sends contend. State transfers to a rejoining island always use the direct link.

## 4. Timing model

- **Compute.** `step_time = 6 · N · tokens_per_step / (gpus · peak_flops · MFU)`. Defaults are
  989 TFLOP/s (H100 SXM dense BF16) and MFU 0.40, the value Streaming DiLoCo assumes. A
  scenario can set `timing.step_time_s` instead. For the 150M model this gives 0.147 s per
  step for 4×2 and 2×4 GPU layouts; the measured H100 step time in M1 was within 1% of the
  model. Measured step times are never used, because they would break determinism.
- **Links** (`link.py`). One hop of `nbytes` on a directed link takes

  `queue wait + nbytes / effective_bw + rtt/2 + jitter (+ stall_duration + rtt if stalled)`

  - `effective_bw = min(bandwidth, streams · MSS / (RTT · √loss))`: the Mathis TCP bound, so
    `loss_rate` slows transfers rather than dropping messages. At 150 ms and 1% loss one stream
    gets about 0.8 Mbit/s, so `streams` matters a lot.
  - Jitter is an additive, non-negative one-way delay: normal (truncated at 0), lognormal or
    Pareto (Lomax). It overlaps with the next message's bytes; only serialization queues.
  - A stall (probability per transfer) holds the connection for `duration_s` plus one RTT to
    reconnect, counted as one retry. Messages miss deadlines only through stalls, queueing and
    slow links: the model never loses a message, because TCP retransmits.
  - Every directed link has its own RNG seeded by (seed, src, dst) and draws exactly three
    numbers per transfer, so adding an island or editing one link never changes the samples of
    another.
- **Goodput.** Reported against the run's own baseline and against ideal DDP (all GPUs, same
  global batch, no communication cost). `final_eval.json` also has "DDP over this WAN":
  every step all-reduces bf16 gradients over the slowest link (ring formula), which shows how
  much DiLoCo-style algorithms buy on that network.

## 5. Reference recipe (OpenDiLoCo `train_diloco_torch.py`), and where we differ

| Item | OpenDiLoCo | islandsim | Why |
|---|---|---|---|
| Inner optimizer | AdamW lr 4e-4, wd 0.1 on all params, betas (0.9, 0.95), clip 1.0 | same | |
| LR schedule | HF cosine with warmup (1000), decays to 0 | same (`min_lr_ratio: 0`) | |
| Outer step | Δ = offloaded − local; all-reduce AVG; reset to offloaded; SGD Nesterov lr 0.7, momentum 0.9; re-offload | same | |
| H | counted in optimizer steps | same | |
| Batch | `batch_size` is **per worker** (division commented out) | `global_batch_seqs` is the total over all GPUs | Lets DDP and DiLoCo be compared at equal global batch and equal tokens. Every comparison table states this. |
| Precision | fp16 + GradScaler by default | bf16 autocast on CUDA, fp32 on CPU | bf16 needs no scaler; fp32 on CPU for exact tests |
| Tokenizer | Mistral-7B 32k (gated on the Hub) | Llama-2 32k (`hf-internal-testing/llama-tokenizer`) | Ungated; same vocab size and fits uint16 |
| Data | C4, streamed, `split_dataset_by_node` | FineWeb-Edu pre-tokenized memmap shards | Per spec; deterministic window sharding |
| Model | HF `LlamaForCausalLM` (`llama-150m-fresh`) | own Llama-style module, presets below | No transformers dependency at train time |

**Learning rate caveat (M2/M4 results).** lr 4e-4 is OpenDiLoCo's value for its *per-worker*
batch of 512. Here the DDP baseline takes steps of 512 sequences, each DiLoCo island 128 or 256.
A DDP sweep showed 4e-4 is far from optimal for DDP at this batch (results/m2/RESULTS.md), so
DDP-vs-DiLoCo gaps at 4e-4 should not be quoted.

**Streaming DiLoCo** (arXiv 2501.18512, Algorithm 2), `algorithms/streaming_diloco.py`:
- Fragments are groups of transformer blocks, strided (block b in fragment b mod F) by
  default. The paper does not say where non-block parameters go: here the embedding joins
  fragment 0 and the final norm and LM head join fragment F−1.
- Fragment p syncs when (t − t_p) mod H = 0 with t_p = p·H/F. The paper's text writes t + t_p,
  but the algorithm and its worked example use t − t_p.
- The round sent after step t is applied after step t + τ while training continues.
  θ̃ = OuterOpt(θ_global_p, Δ): the outer step starts from the fragment's global params at its
  previous sync, not from the current local params. Then θ_local ← α·θ_local + (1−α)·θ̃ and
  θ_global_p ← θ̃.
- With F=1, τ=0 and α=0 this is DiLoCo exactly (required test 3, bit-identical).
- Defaults: H=100, τ=1, α=0.5, outer lr 0.4 (the paper's tuned value), momentum 0.9 (not
  confirmed in the paper). The paper's 4-bit E3M0 float format is not implemented; int-4 with
  stochastic rounding and error feedback stands in.
- A send whose apply point would fall after the last step is skipped, so each fragment's
  global params lag by up to H steps at the end. Final eval uses the global params, which
  slightly handicaps Streaming against DiLoCo (whose last sync is at the last step); with the
  cosine schedule at lr ≈ 0 by then, the effect is small.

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
- Bits per byte = mean loss / ln 2 / (validation bytes / validation tokens).
- The synthetic source is a seeded sparse Markov chain with an exactly known entropy rate.

## 8. Determinism

- `torch.use_deterministic_algorithms(True, warn_only=True)`.
- Model init draws from a private RNG seeded by `train.seed` and leaves the global RNG alone.
- Data order, link samples, faults and stochastic rounding depend only on the seed.
- MPS is opt-in only, because its kernels are not deterministic across runs.
- CUDA bf16 runs are deterministic on the same hardware and software, but not across GPU types.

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

## 10. Faults (`faults.py`)

- `crash`: the island dies when about to start step `at_step` (optionally every `every` steps).
  Work since its last send is lost, and so are messages in flight *to* it; messages it already
  sent are still delivered (sends are treated as complete once started). Others stop expecting
  it immediately (perfect failure detection).
- After `down_steps` × its step time it is up again and waits for a **donor**: the first active
  island to finish a step with no round in flight. The donor's state crosses the direct
  donor→joiner link (4 bytes × (2N outer + 2N AdamW + 1)), about 3 GB for 150M. The joiner
  resumes at the donor's step count; steps it skipped are never trained.
- `slow`: a speed multiplier over a step range.
- The eval island is the first island without crash faults.

## 11. Real mode (M5, minimal)

`mode: real` swaps the transport for `realnet.TcpTransport`: each directed link is one TCP
connection on 127.0.0.1 driven by a sender thread that

- sends one message at a time (the model's FIFO link queue),
- on a drawn stall, holds the connection for `stall.duration_s` + RTT,
- paces bytes with a token bucket at the effective bandwidth (Mathis bound included), in chunks
  of about 1 ms of data,
- and the receiver holds each complete message for RTT/2 + jitter (a delay line).

Jitter and stall draws come from a `LinkModel` with the run's seed, so the k-th message on a
link draws the same values as in the virtual timeline. The **virtual timeline still decides op
order and every merge decision**: real mode moves the real bytes and measures how long they
took (`real_transfers.jsonl`), it does not steer the run. Payload contents are identical, so a
real-mode run produces the same model as the virtual run (tested). A real mode in which arrival
times drive merge decisions needs an online event loop; that is the natural next step for
Direction 1 (deadline-aware transport) and is deliberately not built.

`islandsim linkbench` checks the shaping against the model on isolated transfers
(results/m5/RESULTS.md). Loss is emulated only through its Mathis rate, not by dropping packets.

## 12. Known limitations

- The link model is an analytic TCP abstraction: no slow start, no congestion collapse, no
  correlated loss across streams or links, no shared egress bottleneck per island (mesh links
  are independent pipes). Real mode on loopback validates the shaping, not these effects.
- Collectives in ring/butterfly/star are charged per sender (§3).
- Payload sizes must be data-independent (§2).
- The topology does not change merge semantics (§3).
- Failure detection is perfect and instantaneous; a crashed island's in-flight sends still land.
- Bits per byte uses the validation split's average bytes per token.
- Islands of one run all have the same per-island batch (global batch / islands), regardless of
  GPU count, so `token_weighted` differs from equal weights only for crash/rejoin rounds and
  late messages.
