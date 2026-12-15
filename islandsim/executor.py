"""Phase B: replay a timeline with real training and real tensor exchange.

Two process layouts, same code path:

* single process: every island lives in this process (time-multiplexed on one device); the
  global op order guarantees each message is sent before it is consumed.
* torchrun: one process per GPU, global rank == GPU index; island i owns the ranks in
  ``islands[i].gpus``. Each rank replays only its island's ops; only island leaders exchange
  payloads; the merged pseudo-gradient is broadcast inside the island.

Because all timing was fixed in Phase A, real-time ordering cannot change any result. In
``mode: real`` the same ops run, but payload bytes cross shaped local TCP sockets
(``realnet.py``) and the measured transfer times are logged next to the modeled ones.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist

from islandsim.algorithms import IslandState, OuterAlgorithm, build_algorithm
from islandsim.algorithms.base import copy_flat_into, flat_params
from islandsim.compress import Compressor, build_compressor
from islandsim.config.schema import Scenario
from islandsim.data.loader import WindowSampler, load_source, nats_to_bpb
from islandsim.faults import FaultPlan
from islandsim.island import Island, StepStats, resolve_device
from islandsim.link import LinkModel
from islandsim.merge import MergePolicy, build_merge_policy
from islandsim.metrics import RunLogger
from islandsim.model.llama import build_model
from islandsim.runner import set_determinism, step_time_s
from islandsim.timeline import (ApplyOp, CrashOp, DropOp, JoinOp, SendOp, StepEndOp, StepOp, Timeline,
                                build_timeline)
from islandsim.topology import Topology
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


# --------------------------------------------------------------------------------------------
# Planning (tensor-free): everything that decides timing
# --------------------------------------------------------------------------------------------

@dataclass
class Plan:
    algo: OuterAlgorithm
    comp: Compressor
    policy: MergePolicy
    link: LinkModel
    topo: Topology
    n_params: int
    frags: list[list[int]]
    frag_numel: list[int]
    seqs_island: int
    tok_island: int
    step_times: list[float]
    state_nbytes: int
    eval_island: int
    timeline: Timeline
    timeline_build_s: float
    vocab_size: int


def make_plan(scenario: Scenario, vocab_size: int) -> Plan:
    tc = scenario.train
    n = len(scenario.islands)
    if tc.global_batch_seqs % n:
        raise ValueError(f"global_batch_seqs {tc.global_batch_seqs} not divisible by {n} islands")
    seqs_island = tc.global_batch_seqs // n
    algo = build_algorithm(scenario.algorithm.name, scenario.algorithm.params, n)
    comp = build_compressor(scenario.compressor.name, scenario.compressor.params)
    policy = build_merge_policy(scenario.merge_policy.name, scenario.merge_policy.params)
    link = LinkModel(scenario.links, n, tc.seed)
    topo = Topology(scenario.topology, n, link, scenario.topology_hub)
    faults = [FaultPlan.from_config(ic.faults, tc.total_steps) for ic in scenario.islands]
    eval_island = next((i for i, f in enumerate(faults) if not f.has_crashes), None)
    if eval_island is None:
        raise ValueError("every island has crash faults; at least one must stay up to run evaluation")

    with torch.device("meta"):
        meta_model = build_model(scenario.model, vocab_size, seed=tc.seed)
    named = list(meta_model.named_parameters())
    numels = [p.numel() for _, p in named]
    n_params = sum(numels)
    frags = algo.fragments([nm for nm, _ in named])
    if sorted(j for f in frags for j in f) != list(range(len(numels))):
        raise ValueError("algorithm fragments must partition the parameters")
    frag_numel = [sum(numels[j] for j in f) for f in frags]
    tok_island = seqs_island * tc.seq_len
    step_times = [step_time_s(scenario, n_params, len(ic.gpus), tok_island) / ic.speed for ic in scenario.islands]
    state_nbytes = 4 * (algo.state_numel(frag_numel) + 2 * n_params + 1)
    t0 = time.time()
    tl = build_timeline(n, tc.total_steps, step_times, algo.schedule, lambda f: comp.nbytes(frag_numel[f]),
                        [tok_island] * n, topo, policy, faults, state_nbytes, 
                        stop_island=None if policy.waits_for_all else eval_island)
    return Plan(algo, comp, policy, link, topo, n_params, frags, frag_numel, seqs_island, tok_island, step_times,
                state_nbytes, eval_island, tl, time.time() - t0, vocab_size)


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def timeline_summary(scenario: Scenario, plan: Plan) -> dict:
    """Everything about a run that depends only on the timeline (no training needed)."""
    tl, tc, n = plan.timeline, scenario.train, len(scenario.islands)
    recs = tl.delivery_records()
    sim_time = max(tl.end_time)
    n_sends = sum(1 for op in tl.ops if isinstance(op, SendOp))
    stal = [r["staleness"] for r in recs if r["staleness"] is not None]
    xfer = [r["transfer_s"] for r in recs]
    total_tokens = tl.tokens_by_time[-1][1] if tl.tokens_by_time else 0
    gpus_all = sum(len(ic.gpus) for ic in scenario.islands)
    ddp_step = step_time_s(scenario, plan.n_params, gpus_all, tc.tokens_per_step)
    ddp_ideal = tc.total_steps * ddp_step
    bytes_sent = sum(r["nbytes"] for r in recs)
    out = {
        "sim_time_s": sim_time,
        "tokens": total_tokens,
        "tokens_per_sim_s": total_tokens / sim_time if sim_time else None,
        "comm_blocked_frac": sum(tl.blocked_s) / max(1e-12, sum(tl.end_time)),
        "blocked_s_per_island": tl.blocked_s,
        "down_s_per_island": tl.down_s,
        "bytes_sent": bytes_sent,
        "n_messages": len(recs),
        "n_sends": n_sends,
        "bytes_per_send": bytes_sent / n_sends if n_sends else 0,
        "late_or_dropped": sum(r["dropped"] for r in recs),
        "dropped_by_reason": {k: sum(1 for r in recs if r["drop_reason"] == k)
                              for k in sorted({r["drop_reason"] for r in recs if r["drop_reason"]})},
        "staleness_mean": statistics.fmean(stal) if stal else None,
        "staleness_max": max(stal) if stal else None,
        "staleness_s_mean": statistics.fmean(sts) if (sts := [r["staleness_s"] for r in recs
                                                              if r["staleness_s"] is not None]) else None,
        "staleness_s_max": max(sts) if sts else None,
        "stopped_islands": tl.stopped,
        "steps_per_island": [max((k for _, k in se), default=0) for se in tl.step_ends],
        "transfer_s_p50": _pct(xfer, 0.5),
        "transfer_s_p95": _pct(xfer, 0.95),
        "transfer_s_max": max(xfer) if xfer else None,
        "stalled_messages": sum(r["stalled"] for r in recs),
        "link_utilization": plan.link.utilization(sim_time),
        "ddp_ideal_sim_time_s": ddp_ideal,
        "goodput_vs_ddp_ideal": ddp_ideal / sim_time if sim_time else None,
    }
    if n > 1:
        # DDP stretched over the same WAN: every step all-reduces bf16 grads over the slowest link
        # (ring formula: 2(n-1) phases of 2*N/n bytes, each paying the link's mean latency).
        phase_bytes = int(2 * plan.n_params / n)
        worst = max(plan.link.params(s, d).expected_duration_s(phase_bytes)
                    for s in range(n) for d in range(n) if s != d)
        ddp_wan = tc.total_steps * (ddp_step + 2 * (n - 1) * worst)
        out["ddp_over_wan_sim_time_s"] = ddp_wan
        out["speedup_vs_ddp_over_wan"] = ddp_wan / sim_time if sim_time else None
    crashes = [op for op in tl.ops if isinstance(op, CrashOp)]
    joins = [op for op in tl.ops if isinstance(op, JoinOp)]
    out["faults"] = {
        "crashes": len(crashes),
        "rejoins": len(joins),
        "lost_steps": sum(c.lost_steps for c in crashes),
        "recovery": [{"island": j.island, "t_crash": j.t_crash, "t_up": j.t_up, "t_join": j.t_join,
                      "down_s": j.t_up - j.t_crash, "join_wait_s": j.t_join - j.t_up,
                      "recovery_s": j.t_join - j.t_crash, "resumed_at_step": j.step, "donor": j.donor}
                     for j in joins],
    }
    return out


def _vocab_size(scenario: Scenario) -> int:
    d = scenario.data
    if d.kind == "synthetic":
        return d.vocab_size
    meta = Path(d.path) / "meta.json"
    if meta.exists():
        return int(json.loads(meta.read_text())["vocab_size"])
    return 32000


def dry_run(scenario: Scenario, out_root: str | None = None, run_name: str | None = None) -> dict:
    """Build the timeline only: timing, communication and staleness, no training.

    The vocabulary comes from the data's meta.json if it exists locally, else 32000.
    """
    vocab = _vocab_size(scenario)
    plan = make_plan(scenario, vocab)
    summ = timeline_summary(scenario, plan)
    summ.update(n_params=plan.n_params, vocab_size=vocab, sim_step_times_s=plan.step_times,
                timeline_build_s=plan.timeline_build_s, n_ops=len(plan.timeline.ops), dry_run=True)
    if out_root:
        logger = RunLogger(out_root, scenario, run_name)
        logger.write_meta(n_params=plan.n_params, vocab_size=vocab, sim_step_times_s=plan.step_times, dry_run=True)
        logger.write_json("final_eval.json", summ)
        logger.write_jsonl("deliveries.jsonl", plan.timeline.delivery_records())
        logger.close()
        summ["run_dir"] = str(logger.dir)
    return summ


# --------------------------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------------------------

def _pack_join_state(algo: OuterAlgorithm, st: IslandState) -> torch.Tensor:
    return torch.cat([algo.export_state(st).float().reshape(-1).to(st.island.device),
                      st.island.export_inner().reshape(-1)])


def _unpack_join_state(algo: OuterAlgorithm, st: IslandState, flat: torch.Tensor, frag_numel: list[int],
                       step: int) -> None:
    k = algo.state_numel(frag_numel)
    algo.import_state(st, flat[:k])
    st.island.import_inner(flat[k:], step)


def run_multi(scenario: Scenario, out_root: str = "runs", run_name: str | None = None, log: bool = True) -> dict:
    tc = scenario.train
    n = len(scenario.islands)
    layout = _setup(scenario)
    set_determinism(tc.seed)
    src = load_source(scenario.data)
    plan = make_plan(scenario, src.vocab_size)
    for i, rs in enumerate(layout.island_ranks):
        if plan.seqs_island % len(rs):
            raise ValueError(f"island {i}: {plan.seqs_island} seqs/step not divisible by {len(rs)} GPUs")
    algo, comp, policy, tl = plan.algo, plan.comp, plan.policy, plan.timeline
    frags, frag_numel = plan.frags, plan.frag_numel
    msg_nbytes = {op.msg_id: op.nbytes for op in tl.ops if isinstance(op, SendOp)}
    msg_src = {op.msg_id: op.island for op in tl.ops if isinstance(op, SendOp)}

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
        per_rank = plan.seqs_island // world_i if layout.distributed else plan.seqs_island
        sampler = WindowSampler(src.train, tc.seq_len, tc.micro_batch_seqs, seed=tc.seed, island=i, n_islands=n,
                                rank=local_rank, world=world_i)
        model = build_model(scenario.model, src.vocab_size, seed=tc.seed)
        isl = Island(i, model, tc, sampler, layout.device, per_rank, layout.dp_groups.get(i))
        states[i] = IslandState(isl)
        algo.init_island(states[i], frags)
    comp_state = {(i, f): {} for i in layout.my_islands for f in range(len(frags))}
    if scenario.mode == "real":
        from islandsim.realnet import TcpTransport

        if scenario.topology != "mesh":
            raise NotImplementedError("real mode supports the mesh topology only")
        led = [i for i in layout.my_islands if layout.is_leader]
        transport = TcpTransport(led, n, scenario.links, scenario.real_port_base, tc.seed)
    elif layout.distributed:
        transport = GlooP2P({i: rs[0] for i, rs in enumerate(layout.island_ranks)}, layout.leader_group)
    else:
        transport = LocalMailbox()
    own: dict[int, torch.Tensor] = {}

    logger.write_meta(n_params=plan.n_params, device=str(layout.device), world=layout.world, n_islands=n,
                      total_steps=tc.total_steps, sim_step_times_s=plan.step_times, frag_numel=frag_numel,
                      payload_nbytes=[comp.nbytes(x) for x in frag_numel], timeline_build_s=plan.timeline_build_s,
                      n_ops=len(tl.ops), entropy_floor_nats=src.entropy_floor_nats, eval_island=plan.eval_island,
                      mode=scenario.mode)
    if primary and log:
        print(f"[islandsim] {scenario.name}: {n} islands, {plan.n_params/1e6:.1f}M params, {tc.total_steps} steps, "
              f"algo={algo.name}, world={layout.world}, mode={scenario.mode}, "
              f"timeline {len(tl.ops)} ops in {plan.timeline_build_s:.2f}s")

    # ---- replay ----
    last: dict[int, StepStats] = {}
    tokens = {i: 0 for i in layout.my_islands}
    blocked = {i: 0.0 for i in layout.my_islands}
    eval_loss = float("nan")
    ev = plan.eval_island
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

    def recv_payload(mid: int, src_i: int, dst: int) -> torch.Tensor:
        return transport.recv(mid, src_i, dst, msg_nbytes[mid], layout.device)

    for op in tl.ops_for(set(layout.my_islands)):
        if isinstance(op, JoinOp):
            i, d = op.island, op.donor
            if not layout.distributed and scenario.mode != "real":
                flat = _pack_join_state(algo, states[d]).clone()
            elif not layout.distributed:  # real mode: the bytes cross the donor->joiner socket
                flat = _pack_join_state(algo, states[d])
                transport.send(op.msg_id, flat.contiguous().view(torch.uint8), d, (i,))
                flat = transport.recv(op.msg_id, d, i, op.nbytes, layout.device).view(torch.float32).clone()
            else:
                if d in layout.my_islands and layout.is_leader:
                    flat = _pack_join_state(algo, states[d])
                    assert flat.numel() * 4 == op.nbytes
                    transport.send(op.msg_id, flat.contiguous().view(torch.uint8), d, (i,))
                if i not in layout.my_islands:
                    continue
                if layout.is_leader:
                    flat = transport.recv(op.msg_id, d, i, op.nbytes, layout.device).view(torch.float32)
                else:
                    flat = torch.empty(op.nbytes // 4, dtype=torch.float32, device=layout.device)
                grp = layout.dp_groups.get(i)
                if grp is not None:
                    dist.broadcast(flat, src=layout.island_ranks[i][0], group=grp)
            _unpack_join_state(algo, states[i], flat.to(layout.device), frag_numel, op.step)
            for f in range(len(frags)):
                comp_state[(i, f)] = {}
            emit(i, "rejoin", step=op.step, donor=d, t_crash=op.t_crash, t_up=op.t_up, sim_time_s=op.t_join,
                 recovery_s=op.t_join - op.t_crash, join_wait_s=op.t_join - op.t_up)
            continue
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
                    p = own.pop(mid) if src_i == i else recv_payload(mid, src_i, i)
                    deltas.append(comp.decode(p, numel).to(layout.device))
                agg = policy.combine(deltas, op.weights)
            else:
                agg = torch.empty(numel, dtype=torch.float32, device=layout.device)
            grp = layout.dp_groups.get(i)
            if grp is not None:
                dist.broadcast(agg, src=layout.island_ranks[i][0], group=grp)
            algo.on_receive(st, op.fragment, op.origin_step, agg)
        elif isinstance(op, DropOp):
            if layout.is_leader:
                recv_payload(op.msg_id, op.src, i)  # drain and discard
        elif isinstance(op, CrashOp):
            for mid in [m for m in own if msg_src[m] == i]:
                del own[mid]
            for f in range(len(frags)):
                comp_state[(i, f)] = {}
            emit(i, "crash", step=op.step, sim_time_s=op.t, lost_steps=op.lost_steps)
        elif isinstance(op, StepEndOp):
            blocked[i] += op.blocked_s
            s = last[i]
            k = op.step
            if k % tc.log_interval == 0 or k == 1:
                emit(i, "train", step=k, tokens=tokens[i], loss=s.loss, lr=s.lr, grad_norm=s.grad_norm,
                     sim_time_s=op.t_resume, blocked_s=blocked[i],
                     tok_per_s_real=tokens[i] / max(1e-9, time.time() - t_real0),
                     tok_per_s_sim=tokens[i] / max(1e-9, op.t_resume))
            if i == ev and layout.is_leader and (k % tc.eval_interval == 0 or k == tc.total_steps):
                eval_loss = evaluate(ev)
                emit(ev, "eval", step=k, tokens=tl.tokens_at(op.t_resume), sim_time_s=op.t_resume,
                     eval_loss=eval_loss, eval_bpb=nats_to_bpb(eval_loss, src.bytes_per_token))
                if log:
                    print(f"  step {k:>6}  train {s.loss:.4f}  eval {eval_loss:.4f}  sim {op.t_resume:,.0f}s  "
                          f"real {time.time() - t_real0:,.0f}s")

    transport.finish()
    measured = transport.measured() if hasattr(transport, "measured") else []
    if layout.distributed:
        obj = [eval_loss]
        dist.broadcast_object_list(obj, src=layout.island_ranks[ev][0])
        eval_loss = obj[0]
        if scenario.mode == "real":
            gathered: list = [None] * layout.world
            dist.all_gather_object(gathered, measured)
            measured = [m for g in gathered for m in (g or [])]
        dist.barrier()

    # ---- summary (identical on every rank: computed from the timeline) ----
    final = {"eval_loss": eval_loss, "eval_bpb": nats_to_bpb(eval_loss, src.bytes_per_token),
             "steps": tc.total_steps, **timeline_summary(scenario, plan),
             "real_time_s": time.time() - t_real0, "entropy_floor_nats": src.entropy_floor_nats}
    if measured:
        final["real_transfers"] = real_transfer_summary(measured, tl)
    if primary:
        logger.write_json("final_eval.json", final)
        logger.write_jsonl("deliveries.jsonl", tl.delivery_records())
        if measured:
            logger.write_jsonl("real_transfers.jsonl", measured)
    logger.close()
    for s in side.values():
        if s is not None:
            s.close()
    final["run_dir"] = str(logger.dir) if (log and primary) else None
    final["_states"] = states  # for tests; stripped by the CLI
    return final


def real_transfer_summary(measured: list[dict], tl: Timeline) -> dict:
    """Compare measured TCP transfer times with the link model's sampled times for the same messages."""
    model = {(d.msg_id, d.dst): d.arrival_time - d.send_time for d in tl.deliveries if d.src != d.dst}
    pairs = [(m["measured_s"], model[(m["msg_id"], m["dst"])]) for m in measured
             if model.get((m["msg_id"], m["dst"]), 0) > 0]
    ratios = [a / b for a, b in pairs]
    return {"n": len(measured),
            "measured_mean_s": statistics.fmean(a for a, _ in pairs) if pairs else None,
            "model_mean_s": statistics.fmean(b for _, b in pairs) if pairs else None,
            "ratio_mean": statistics.fmean(ratios) if ratios else None,
            "ratio_p5": _pct(ratios, 0.05), "ratio_p95": _pct(ratios, 0.95),
            "within_20pct_frac": (sum(abs(r - 1) <= 0.2 for r in ratios) / len(ratios)) if ratios else None}
