# Thread

1/  [image: tweets/tweet1.png]
I built islandsim: a simulator for training LLMs across "compute islands", GPU clusters joined
by slow WAN links. Islands train for real on one 8xH100 box; network timing comes from a seeded
link model, so every run is bit-reproducible and a 150M DiLoCo run costs ~$10. 🧵

2/  [image: tweets/tweet2.png]
The trick: separate what the model sees from how long it took. A discrete-event timeline
(bandwidth, RTT, jitter, TCP loss bound, stalls, crashes) is computed first, with no tensors.
Then real training replays it. Change the network → the clock changes, the math doesn't.

3/  [image: tweets/tweet3.png]
First result was a trap. DiLoCo (4 islands, sync every 50 steps) "beat" plain DDP by 0.8%,
across 2 seeds and at all 12 evals. Then I swept DDP's learning rate: at 8e-4 DDP lands at 2.809
vs DiLoCo's 2.847. Mostly an untuned baseline (DiLoCo gains from a higher lr too, so the fair gap
looks like 0–2% in DDP's favour). Tune your baselines.

4/  [image: tweets/tweet4.png]
What the network costs, same 150M model and 2.99B tokens:
• 25 Gbps / 150 ms: DiLoCo is blocked 1.8% of the time
• 4 internet sites (127–935 Mbps, fp16, H=500): 20%
• the same sites with H=50 and fp32: 85%
• one island at 0.4x speed: 45%; ring topology on those links: 36%

5/  [image: tweets/tweet5.png]
Streaming DiLoCo (sync fragments, overlap one step) takes 25 Gbps from 1.8% to 0% blocked.
But at ≤ 2.5 Gbps one step of overlap hides almost nothing: you need τ≈10–20. Below that, the
link can't carry a round's bytes in a round, and only compression helps.

6/  [image: tweets/tweet6.png]
And compression is nearly free: int4 with error feedback on Streaming DiLoCo moved 8.7 GB
instead of 67 GB, at the same final loss (2.8872 vs 2.8870).
Gotcha: error feedback with stochastic rounding blows up at ≤ 2 bits. Use a contractive
compressor (scaled sign) there.

7/  [image: tweets/tweet7.png]
The link model isn't hand-waved. A real mode pushes the actual bytes through shaped TCP
sockets: measured transfer times land within 9% of the model across 6 configs (100 Mbps →
25 Gbps, jitter, loss, stalls), and the trained model is bit-identical to virtual mode.

8/  [image: tweets/tweet8.png]
Next: deadline-aware transport, low-bit pseudo-gradient compression, and merge policies for
slow or failing islands, all on this simulator. Early sign: folding stale updates back in hurt
(+8.7% loss vs waiting, toy run); dropping them cost 0.8% and, at 150M, cut the
simulated wall clock by a third.
