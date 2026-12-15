"""Phase B: replay a timeline with real training and real tensor exchange.

Two process layouts, same code path:

* single process: every island lives in this process (time-multiplexed on one device); the
  global op order guarantees each message is sent before it is consumed.
* torchrun: one process per GPU, global rank == GPU index; island i owns the ranks in
  ``islands[i].gpus``. Each rank replays only its island's ops; only island leaders exchange
  payloads; the merged pseudo-gradient is broadcast inside the island.

Because all timing was fixed in Phase A, real-time ordering cannot change any result.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import torch
import torch.distributed as dist

from islandsim.algorithms import IslandState, build_algorithm
from islandsim.algorithms.base import copy_flat_into, flat_params
from islandsim.compress import build_compressor
from islandsim.config.schema import Scenario
from islandsim.data.loader import WindowSampler, load_source, nats_to_bpb
from islandsim.island import Island, StepStats, resolve_device
from islandsim.link import LinkModel
from islandsim.merge import build_merge_policy
from islandsim.metrics import RunLogger
from islandsim.model.llama import build_model
from islandsim.runner import set_determinism, step_time_s
from islandsim.timeline import ApplyOp, SendOp, StepEndOp, StepOp, build_timeline
from islandsim.transport import GlooP2P, LocalMailbox


@dataclass
class Layout:
    distributed: bool
    rank: int
    world: int
    my_islands: list[int]
    island_ranks: list[list[int]]
    is_leader: bool  # leader of (each of) my islands
    dp_groups: dict[int, dist.ProcessGroup | None]
    leader_group: dist.ProcessGroup | None
    device: torch.device


def _setup(scenario: Scenario) -> Layout:
    n = len(scenario.islands)
    island_ranks = [list(ic.gpus) for ic in scenario.islands]
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world == 1:
        return Layout(False, 0, 1, list(range(n)), island_ranks, True, {i: None for i in range(n)}, None,
                      resolve_device(scenario.train.device))
    flat = sorted(r for rs in island_ranks for r in rs)
    if flat != list(range(world)):
        raise ValueError(f"islands' gpus must partition ranks 0..{world - 1}, got {island_ranks}")
    cuda = torch.cuda.is_available() and scenario.train.device in ("auto", "cuda")
    if cuda:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if not dist.is_initialized():
        dist.init_process_group("nccl" if cuda else "gloo")
    rank = dist.get_rank()
    groups = [dist.new_group(rs) for rs in island_ranks]  # every rank creates every group, same order
    leader_group = dist.new_group([rs[0] for rs in island_ranks], backend="gloo")
    mine = next(i for i, rs in enumerate(island_ranks) if rank in rs)
    device = torch.device("cuda", torch.cuda.current_device()) if cuda else torch.device("cpu")
    return Layout(True, rank, world, [mine], island_ranks, rank == island_ranks[mine][0],
                  {mine: groups[mine] if len(island_ranks[mine]) > 1 else None}, leader_group, device)


def _broadcast_name(layout: Layout, name: str) -> str:
    if not layout.distributed:
        return name
    obj = [name]
    dist.broadcast_object_list(obj, src=0)
    return obj[0]


def run_multi(scenario: Scenario, out_root: str = "runs", run_name: str | None = None, log: bool = True) -> dict:
    tc = scenario.train
    n = len(scenario.islands)
    layout = _setup(scenario)
    set_determinism(tc.seed)

    if tc.global_batch_seqs % n:
        raise ValueError(f"global_batch_seqs {tc.global_batch_seqs} not divisible by {n} islands")
    seqs_island = tc.global_batch_seqs // n
    for i, rs in enumerate(layout.island_ranks):
        if seqs_island % len(rs):
            raise ValueError(f"island {i}: {seqs_island} seqs/step not divisible by {len(rs)} GPUs")

    algo = build_algorithm(scenario.algorithm.name, scenario.algorithm.params, n)
    comp = build_compressor(scenario.compressor.name, scenario.compressor.params)
    policy = build_merge_policy(scenario.merge_policy.name, scenario.merge_policy.params)
    link = LinkModel(scenario.links, n, tc.seed)
    src = load_source(scenario.data)

    with torch.device("meta"):
        meta_model = build_model(scenario.model, src.vocab_size, seed=tc.seed)
    numels = [p.numel() for p in meta_model.parameters()]
    n_params = sum(numels)
    frags = algo.fragments(len(numels))
    frag_numel = [sum(numels[j] for j in f) for f in frags]

    tok_island = seqs_island * tc.seq_len
    step_times = [step_time_s(scenario, n_params, len(ic.gpus), tok_island) / ic.speed for ic in scenario.islands]
    t0 = time.time()
    tl = build_timeline(n, tc.total_steps, step_times, algo.schedule, lambda f: comp.nbytes(frag_numel[f]),
                        [tok_island] * n, link, policy)
    t_timeline = time.time() - t0
    msg_nbytes = {op.msg_id: op.nbytes for op in tl.ops if isinstance(op, SendOp)}

    # ---- logging ----
    primary = layout.rank == 0
    name = _broadcast_name(layout, run_name or f"{scenario.name}-{time.strftime('%Y%m%d-%H%M%S')}")
    logger = RunLogger(out_root, scenario, name, enabled=log and primary)
    if layout.distributed:
        dist.barrier()
    side = {i: (RunLogger.attach(out_root, name, f"metrics.island{i}.jsonl") if log and layout.is_leader
                and layout.distributed and i != 0 else None) for i in layout.my_islands}

    def emit(i: int, event: str, **f) -> None:
        if i == 0 or not layout.distributed:
            logger.log(event, island=i, **f)
        elif side[i] is not None:
            side[i].log(event, island=i, **f)

    # ---- islands ----
    states: dict[int, IslandState] = {}
    for i in layout.my_islands:
        rs = layout.island_ranks[i]
        local_rank = rs.index(layout.rank) if layout.distributed else 0
        world_i = len(rs) if layout.distributed else 1
        per_rank = seqs_island // world_i if layout.distributed else seqs_island
        sampler = WindowSampler(src.train, tc.seq_len, tc.micro_batch_seqs, seed=tc.seed, island=i, n_islands=n,
                                rank=local_rank, world=world_i)
        model = build_model(scenario.model, src.vocab_size, seed=tc.seed)
        isl = Island(i, model, tc, sampler, layout.device, per_rank, layout.dp_groups.get(i))
        states[i] = IslandState(isl)
        algo.init_island(states[i], frags)
    comp_state = {(i, f): {} for i in layout.my_islands for f in range(len(frags))}
    transport = (GlooP2P({i: rs[0] for i, rs in enumerate(layout.island_ranks)}, layout.leader_group)
                 if layout.distributed else LocalMailbox())
    own: dict[int, torch.Tensor] = {}

    logger.write_meta(n_params=n_params, device=str(layout.device), world=layout.world, n_islands=n,
                      total_steps=tc.total_steps, sim_step_times_s=step_times, frag_numel=frag_numel,
                      payload_nbytes=[comp.nbytes(x) for x in frag_numel], timeline_build_s=t_timeline,
                      n_ops=len(tl.ops), entropy_floor_nats=src.entropy_floor_nats)
    if primary and log:
        print(f"[islandsim] {scenario.name}: {n} islands, {n_params/1e6:.1f}M params, {tc.total_steps} steps, "
              f"algo={algo.name}, world={layout.world}, timeline {len(tl.ops)} ops in {t_timeline:.2f}s")

    # ---- replay ----
    last: dict[int, StepStats] = {}
    tokens = {i: 0 for i in layout.my_islands}
    blocked = {i: 0.0 for i in layout.my_islands}
    tok_global = tc.global_batch_seqs * tc.seq_len
    eval_loss = float("nan")
    t_real0 = time.time()

    def evaluate(i: int) -> float:
        st = states[i]
        g = algo.global_params(st)
        params = list(st.island.model.parameters())
        saved = None
        if g is not None:
            saved = [flat_params([params[j] for j in f]) for f in frags]
            for f, gf in zip(frags, g):
                copy_flat_into(gf, [params[j] for j in f])
        loss = st.island.evaluate(src.val, tc.eval_seqs)
        if saved is not None:
            for f, sf in zip(frags, saved):
                copy_flat_into(sf, [params[j] for j in f])
        return loss

    for op in tl.ops_for(set(layout.my_islands)):
        i = op.island
        st = states[i]
        if isinstance(op, StepOp):
            s = st.island.inner_step()
            if s.loss != s.loss:
                raise FloatingPointError(f"island {i}: non-finite loss at step {op.step}")
            last[i] = s
            tokens[i] += s.tokens
            algo.on_inner_step(st, op.step)
        elif isinstance(op, SendOp):
            if layout.is_leader:
                delta = algo.outgoing(st, op.fragment)
                g = torch.Generator(device=delta.device).manual_seed((tc.seed * 1_000_003 + op.msg_id) % 2**63)
                payload, _ = comp.encode(delta, comp_state[(i, op.fragment)], g)
                own[op.msg_id] = payload
                transport.send(op.msg_id, payload, i, op.dsts)
        elif isinstance(op, ApplyOp):
            numel = frag_numel[op.fragment]
            if layout.is_leader:
                deltas = []
                for mid, src_i, _ in op.msgs:
                    p = own.pop(mid) if src_i == i else transport.recv(mid, src_i, i, msg_nbytes[mid], layout.device)
                    deltas.append(comp.decode(p, numel).to(layout.device))
                agg = policy.combine(deltas, op.weights)
            else:
                agg = torch.empty(numel, dtype=torch.float32, device=layout.device)
            grp = layout.dp_groups.get(i)
            if grp is not None:
                dist.broadcast(agg, src=layout.island_ranks[i][0], group=grp)
            algo.on_receive(st, op.fragment, op.origin_step, agg)
        elif isinstance(op, StepEndOp):
            blocked[i] += op.blocked_s
            s = last[i]
            k = op.step
            if k % tc.log_interval == 0 or k == 1:
                emit(i, "train", step=k, tokens=tokens[i], loss=s.loss, lr=s.lr, grad_norm=s.grad_norm,
                     sim_time_s=op.t_resume, blocked_s=blocked[i],
                     tok_per_s_real=tokens[i] / max(1e-9, time.time() - t_real0))
            if i == 0 and layout.is_leader and (k % tc.eval_interval == 0 or k == tc.total_steps):
                eval_loss = evaluate(0)
                emit(0, "eval", step=k, tokens=k * tok_global, sim_time_s=op.t_resume, eval_loss=eval_loss,
                     eval_bpb=nats_to_bpb(eval_loss, src.bytes_per_token))
                if log and primary:
                    print(f"  step {k:>6}  train {s.loss:.4f}  eval {eval_loss:.4f}  sim {op.t_resume:,.0f}s  "
                          f"real {time.time() - t_real0:,.0f}s")

    transport.finish()
    if layout.distributed:
        dist.barrier()

    # ---- summary (identical on every rank: computed from the timeline) ----
    recs = tl.delivery_records()
    t_end = [tl.resume_times[i][-1] for i in range(n)]
    blocked_all = [sum(op.blocked_s for op in tl.ops if isinstance(op, StepEndOp) and op.island == i) for i in range(n)]
    final = {
        "eval_loss": eval_loss,
        "eval_bpb": nats_to_bpb(eval_loss, src.bytes_per_token),
        "tokens": tc.total_steps * tok_global,
        "steps": tc.total_steps,
        "sim_time_s": max(t_end),
        "comm_blocked_frac": sum(blocked_all) / sum(t_end),
        "bytes_sent": sum(r["nbytes"] for r in recs),
        "n_messages": len(recs),
        "late_or_dropped": sum(r["dropped"] for r in recs),
        "real_time_s": time.time() - t_real0,
        "entropy_floor_nats": src.entropy_floor_nats,
    }
    if primary:
        logger.write_json("final_eval.json", final)
        logger.write_jsonl("deliveries.jsonl", recs)
    logger.close()
    for s in side.values():
        if s is not None:
            s.close()
    final["run_dir"] = str(logger.dir) if (log and primary) else None
    final["_states"] = states  # for tests; stripped by the CLI
    return final
