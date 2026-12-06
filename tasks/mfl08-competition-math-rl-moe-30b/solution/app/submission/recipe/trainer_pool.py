"""RL stage for several replicas: one learner process group visits the replicas round-robin; one engine pool samples for all.

    CUDA_VISIBLE_DEVICES=5,6,7 torchrun --standalone --nproc-per-node=3 trainer_pool.py --pool POOL RUN_A RUN_B RUN_C

Every replica keeps its own run directory exactly as trainer.py does (order.json, control.json, states/actor-NNNN,
rollouts/rl-NNNN.pkl, rounds.jsonl, updates.jsonl, training-rows.jsonl). The update rule is trainer.py's: the same
group-relative sequence-level objective, packs, Adam settings and round-keyed control file. What is new:

  * the frozen experts are loaded once per GPU; only the 906 M learned parameters differ between replicas. The FP32
    Adam master and moments of the replica being updated are on the GPU (sharded across ranks as in ShardedAdam); those of
    the other replicas wait in pinned host memory and are swapped in when the learner turns to that replica;
  * rollout and evaluation jobs go to one shared queue (POOL/queue) and name their own run directory, so that all
    sampler engines serve all replicas (names sort by round, then replica);
  * rank 0 reads control.json and broadcasts the values of the round, so that an edit of the file while the learner
    runs cannot be seen differently by different ranks;
  * a restart continues every replica from its last snapshot (rounds.jsonl), with its saved optimizer state when that
    was written for the same round and with fresh Adam moments otherwise.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from data import BASE
from jobs import submit
from policy import Policy
from trainer import (assign_packs, batches, control, exclude_citations, pack_loss, policy_path, priority_order,
                     rl_groups, scheduled, wait_batch, write_jsonl)

# (rollout seed offset, shuffle seed offset) of replicas a, b, c, d
SEEDS = [(1597, 5591), (91597, 75591), (181597, 145591), (271597, 215591)]
TAGS = "abcd"


class ReplicaAdam:
    """BF16 actor weights replicated on every rank (the model parameters are views of one flat buffer); FP32 Adam
    master and moments reduce-scattered across ranks, one set per replica, the inactive sets in pinned host memory."""

    def __init__(self, model, rank, world, replicas, betas=(0.9, 0.95), eps=1e-8):
        self.rank, self.world, self.betas, self.eps = rank, world, betas, eps
        params = [p for p in model.parameters() if p.requires_grad]
        total = sum(p.numel() for p in params)
        self.chunk = math.ceil(total/world)
        device = params[0].device
        self.weights = torch.zeros(self.chunk*world, device=device, dtype=torch.bfloat16)
        off = 0
        with torch.no_grad():
            for p in params:
                flat = self.weights[off:off+p.numel()].view_as(p)
                flat.copy_(p)
                p.data = flat
                off += p.numel()
        self.grads = torch.zeros_like(self.weights)
        off = 0
        for p in params:
            p.grad = self.grads[off:off+p.numel()].view_as(p)
            off += p.numel()
        self.local = self.weights.narrow(0, rank*self.chunk, self.chunk)
        self.master = self.local.float()
        self.m = torch.zeros_like(self.master)
        self.v = torch.zeros_like(self.master)
        self.t = [0]*replicas
        self.stash = [[torch.empty(self.chunk, dtype=torch.float32, pin_memory=True) for _ in range(3)]
                      for _ in range(replicas)]
        self.active = None

    @torch.no_grad()
    def publish(self):
        update = self.master.bfloat16()
        if self.world > 1:
            dist.all_gather_into_tensor(self.weights, update)
        else:
            self.local.copy_(update)

    @torch.no_grad()
    def adopt(self, k, state=None):
        """Make the weights now in the model the state of replica k (fresh moments), or load a saved optimizer state."""
        if state is None:
            self.master.copy_(self.local)
            self.m.zero_()
            self.v.zero_()
            self.t[k] = 0
        else:
            self.master.copy_(state["master"])
            self.m.copy_(state["m"])
            self.v.copy_(state["v"])
            self.t[k] = int(state["t"])
        for cpu, gpu in zip(self.stash[k], (self.master, self.m, self.v)):
            cpu.copy_(gpu)
        self.active = k

    @torch.no_grad()
    def activate(self, k):
        if k == self.active:
            return
        for cpu, gpu in zip(self.stash[self.active], (self.master, self.m, self.v)):
            cpu.copy_(gpu)
        for cpu, gpu in zip(self.stash[k], (self.master, self.m, self.v)):
            gpu.copy_(cpu)
        self.active = k
        self.publish()

    @torch.no_grad()
    def step(self, lr, clip=1.0):
        local_grad = torch.empty_like(self.local)
        if self.world > 1:
            dist.reduce_scatter_tensor(local_grad, self.grads)
        else:
            local_grad.copy_(self.grads)
        g = local_grad.float()
        del local_grad
        norm_sq = torch.dot(g, g)
        if self.world > 1:
            dist.all_reduce(norm_sq)
        norm = norm_sq.sqrt()
        val = norm.item()
        if not math.isfinite(val):
            raise FloatingPointError(f"Non-finite gradient norm {val}")
        g.mul_((clip / (norm + 1e-8)).clamp(max=1))
        k = self.active
        self.t[k] += 1
        t = self.t[k]
        b1, b2 = self.betas
        # Adam (no weight decay), as torch.optim.AdamW(betas=(0.9, 0.95), eps=1e-8, weight_decay=0) computes it
        self.m.mul_(b1).add_(g, alpha=1-b1)
        self.v.mul_(b2).addcmul_(g, g, value=1-b2)
        g.copy_(self.v).sqrt_().div_(math.sqrt(1-b2**t)).add_(self.eps)
        self.master.addcdiv_(self.m, g, value=-lr/(1-b1**t))
        del g
        self.publish()
        self.grads.zero_()
        return val

    def save_state(self, path, rd):
        tmp = path.with_suffix(".part")
        torch.save({"round": rd, "t": self.t[self.active], "master": self.master, "m": self.m, "v": self.v}, tmp)
        tmp.replace(path)


class Replica:
    def __init__(self, k, root):
        self.k, self.root, self.tag = k, root, TAGS[k]
        self.seed_base, self.shuffle_seed = SEEDS[k]
        self.order = json.loads((root/"order.json").read_text())["order"]
        self.excluded = set()
        self.round = 0
        self.counter = 0
        self.rl_steps = 0
        self.done = False
        rounds = root/"rounds.jsonl"
        if rounds.is_file() and rounds.read_text().strip():
            last = json.loads(rounds.read_text().strip().splitlines()[-1])
            self.round, self.counter = int(last["round"]), int(last["step"])


def rollout_job(rep, rd, policy_round, cfg, ctl):
    # A separate shuffle for every traversal. The initial 2304 rows supplied the warm start.
    size = cfg.prompts
    pos = 2304+(rd-1)*size
    ids = []
    while len(ids) < size:
        epoch, off = divmod(pos, len(rep.order))
        seq = rep.order if epoch == 0 else priority_order(rep.root, rep.order, size, epoch)
        take = min(size-len(ids), len(rep.order)-off)
        ids.extend(map(int, seq[off:off+take]))
        pos += take
    return {"name": f"rl-{rd:04d}-{rep.tag}", "out": f"rl-{rd:04d}", "root": str(rep.root), "split": "train",
            "kind": "rl", "ids": ids, "n": 8, "seed": rep.seed_base+103*rd, "length": int(scheduled(ctl["length"], rd)),
            "temp": 1.0, "template": ctl.get("template", "mixed"), "mix": int(ctl.get("mix", 4)),
            "policy": str(policy_path(rep.root, policy_round))}


def submit_ahead(rep, cfg, rd, ctl):
    """Queue every batch up to rd+lag that is not yet queued, running or finished; all are sampled from actor rd."""
    horizon = min(rd+int(scheduled(ctl["lag"], rd)), cfg.rounds, int(ctl["stop_after"]))
    for j in range(rd+1, horizon+1):
        known = (rep.root/"rollouts"/f"rl-{j:04d}.pkl").is_file() or any((cfg.pool/"queue").glob(f"rl-{j:04d}-{rep.tag}.*"))
        if not known:
            submit(cfg.pool, rollout_job(rep, j, rd, cfg, ctl))


def eval_job(rep, rd):
    return {"name": f"eval-{rd:04d}-{rep.tag}", "out": f"eval-{rd:04d}", "root": str(rep.root), "kind": "eval",
            "split": "dev", "ids": list(range(256)), "seed": 734, "n": 1, "temp": 0.0, "length": 3072,
            "template": "default", "policy": str(policy_path(rep.root, rd))}


def update(model, optim, samples, lr, cfg, rep, rd):
    denom = sum(min(len(s.response), cfg.weight_cap) for s in samples)
    packs = assign_packs(samples, cfg.pack, optim.world)[optim.rank]
    stats = torch.zeros(4, device="cuda")
    for pack in packs:
        stats += pack_loss(model, pack, False, denom, 1.0, 0.0, cfg.weight_cap, 1.0)
    if optim.world > 1:
        dist.all_reduce(stats)
    norm = optim.step(lr)
    if optim.rank == 0:
        loss, delta, clipped, tok_delta = stats.tolist()
        tokens = sum(len(s.response) for s in samples)
        row = {"step": rep.counter, "round": rd, "stage": "rl", "samples": len(samples), "tokens": tokens,
               "loss": round(loss, 6), "grad_norm": round(norm, 5), "lr": lr,
               "seq_abs_log_ratio": round(delta/len(samples), 6), "clip_fraction": round(clipped/len(samples), 4),
               "token_abs_log_ratio": round(tok_delta/tokens, 5)}
        write_jsonl(rep.root/"updates.jsonl", row)
        print(rep.tag, json.dumps(row), flush=True)


def round_plan(rep, rd, cfg, rank, world):
    """Rank 0 reads the control file; every rank uses the same values."""
    plan = torch.zeros(5, dtype=torch.float64, device="cuda")
    if rank == 0:
        ctl = control(rep.root)
        stop = rd > min(cfg.rounds, int(ctl["stop_after"]))
        plan.copy_(torch.tensor([float(stop), float(scheduled(ctl["lr"], rd)),
                                 float(scheduled(ctl["truncation_penalty"], rd)),
                                 float(scheduled(ctl["decorated_line_reward"], rd)),
                                 float(scheduled(ctl["truncated_success"], rd))], dtype=torch.float64))
    if world > 1:
        dist.broadcast(plan, src=0)
    return plan.tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("roots", type=Path, nargs="+")
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=400)
    p.add_argument("--pack", type=int, default=6144)
    p.add_argument("--prompts", type=int, default=96)
    p.add_argument("--groups-per-update", type=int, default=12)
    p.add_argument("--weight-cap", type=int, default=2048)
    p.add_argument("--save-state-every", type=int, default=8)
    cfg = p.parse_args()
    cfg.pool = cfg.pool.resolve()
    rank, world = int(os.environ.get("LOCAL_RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(rank)
    if world > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    torch.manual_seed(32457)
    tok = AutoTokenizer.from_pretrained(BASE)
    reps = [Replica(k, root.resolve()) for k, root in enumerate(cfg.roots)]
    if rank == 0:
        print("Loading shared frozen experts; replicas", [(r.tag, str(r.root), r.round) for r in reps], flush=True)
    model = Policy(BASE)
    optim = ReplicaAdam(model, rank, world, len(reps))
    from safetensors import safe_open
    for rep in reps:
        with torch.no_grad(), safe_open(policy_path(rep.root, rep.round), framework="pt", device="cpu") as f:
            for name, t in model.dense_hf():
                t.copy_(f.get_tensor(name))
        state_path = rep.root/"states"/f"opt-rank{rank}.pt"
        state = None
        if rep.round > 0 and state_path.is_file():
            state = torch.load(state_path, map_location="cuda")
            if int(state["round"]) != rep.round:
                state = None
        # every rank must take the same branch: the files of one round are written by all ranks before the barrier
        optim.adopt(rep.k, state)
        rep.rl_steps = 6 if state is not None else 0
        if rank == 0:
            print("Replica", rep.tag, "starts after round", rep.round, "step", rep.counter,
                  "optimizer state", "restored" if state is not None else "fresh", flush=True)
        del state
    if world > 1:
        dist.barrier()
    if rank == 0:
        print("Actor ready", torch.cuda.memory_allocated()/2**30, flush=True)
        for rep in reps:
            ctl = control(rep.root)
            submit_ahead(rep, cfg, rep.round, ctl)
            if rep.round == 0 and not (rep.root/"eval"/"eval-0000.json").is_file():
                submit(cfg.pool, eval_job(rep, 0))
    while True:
        active = False
        for rep in reps:
            if rep.done:
                continue
            rd = rep.round+1
            stop, base_lr, cut_penalty, line_reward, truncated_success = round_plan(rep, rd, cfg, rank, world)
            if stop:
                rep.done = True
                if rank == 0:
                    print("Replica", rep.tag, "finished after round", rep.round, flush=True)
                continue
            active = True
            t0 = time.perf_counter()
            batch = wait_batch(rep.root, f"rl-{rd:04d}")
            waited = time.perf_counter()-t0
            optim.activate(rep.k)
            switched = time.perf_counter()-t0-waited
            mixed, rows = rl_groups(exclude_citations(batch["groups"], tok, rep.excluded), 0.0, 4096,
                                    batch["job"]["length"], cut_penalty, truncated_success, tok, line_reward)
            np.random.default_rng(rep.shuffle_seed+rd).shuffle(mixed)
            if rank == 0:
                write_jsonl(rep.root/"training-rows.jsonl", {"name": batch["job"]["out"], "rows": rows, "n": 8})
                print("ROUND", rep.tag, rd, "informative groups", len(mixed), "lr", base_lr, flush=True)
            for groups in batches(mixed, cfg.groups_per_update):
                rep.rl_steps += 1
                rep.counter += 1
                lr = base_lr*min(rep.rl_steps/6, 1)
                update(model, optim, [s for g in groups for s in g], lr, cfg, rep, rd)
            if rd % cfg.save_state_every == 0:
                optim.save_state(rep.root/"states"/f"opt-rank{rank}.pt", rd)
            if rank == 0:
                model.save_dense(policy_path(rep.root, rd))
                ctl = control(rep.root)
                if rd in (2, 4, 8) or rd % int(ctl["eval_every"]) == 0:
                    submit(cfg.pool, eval_job(rep, rd))
                submit_ahead(rep, cfg, rd, ctl)
                total = time.perf_counter()-t0
                write_jsonl(rep.root/"rounds.jsonl",
                            {"round": rd, "step": rep.counter, "groups": len(mixed), "lr": base_lr,
                             "truncation_penalty": cut_penalty, "decorated_line_reward": line_reward,
                             "truncated_success": truncated_success, "lag": int(scheduled(ctl["lag"], rd)),
                             "length": batch["job"]["length"], "policy": Path(batch["job"]["policy"]).name,
                             "wait_seconds": round(waited, 1), "switch_seconds": round(switched, 2),
                             "update_seconds": round(total-waited, 1), "time": time.time()})
                print("SAVED", rep.tag, rd, "step", rep.counter, "seconds inc wait", round(total, 1), "waited",
                      round(waited, 1), "switch", round(switched, 2), flush=True)
            rep.round = rd
            if world > 1:
                dist.barrier()
        if not active:
            break
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
