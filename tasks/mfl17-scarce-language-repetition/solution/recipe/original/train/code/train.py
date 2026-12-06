"""
Pretrain a GPT from scratch on a fixed document stream (stream.py) for a fixed number of tokens.

nanochat-derived (MIT): the schedule is a function of the step fraction (not wall clock), data come from a stream of
documents packed contiguously, and every step's tokens and FLOPs are logged (flop_log.jsonl) so a stream's manifest
can be checked against what was trained.

    torchrun --standalone --nproc_per_node=8 train.py $(cat /app/runs/start/train_args.txt) \
        --stream /app/runs/start/stream/stream.npy --out-dir /app/runs/start
(recipes.py writes train_args.txt; run_train.sh does all of this.)
"""
import time
T_PROCESS_START = time.time()

import argparse
import gc
import hashlib
import json
import math
import os
import sys
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import GPT, GPTConfig, Linear, build_model, config_for_depth  # noqa: E402
from data import StreamLoader  # noqa: E402
from bpb import evaluate_sets  # noqa: E402
from optim import MuonAdamW  # noqa: E402
import flash_attention  # noqa: E402

H100_BF16_PEAK = 989e12


def parse_args():
    p = argparse.ArgumentParser()
    # model
    p.add_argument("--preset", choices=["classic", "modern"], required=True)
    p.add_argument("--depth", type=int, required=True)
    p.add_argument("--aspect", type=int, default=64)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--vocab", type=int, default=65536)
    p.add_argument("--override", action="append", default=[], help="GPTConfig field=value, repeatable")
    p.add_argument("--fp8", action="store_true")
    p.add_argument("--fp8-cooldown-frac", type=float, default=0.10)
    # optimisation
    p.add_argument("--optimizer", choices=["adamw", "muon"], required=True)
    p.add_argument("--schedule", choices=["cosine", "wsd"], required=True)
    p.add_argument("--lr", type=float, default=1e-3, help="AdamW peak LR (adamw optimizer, and AdamW groups of classic+muon)")
    p.add_argument("--wd", type=float, default=0.1, help="AdamW weight decay (adamw optimizer)")
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=1.0, help="global grad-norm clip (adamw optimizer only, 0 = off)")
    p.add_argument("--matrix-lr", type=float, default=0.02, help="Muon LR (nanochat default)")
    p.add_argument("--embedding-lr", type=float, default=0.3)
    p.add_argument("--unembedding-lr", type=float, default=0.008)
    p.add_argument("--scalar-lr", type=float, default=0.5)
    p.add_argument("--muon-wd", type=float, default=0.28, help="nanochat reference weight decay, scaled by T_epoch rule")
    p.add_argument("--expected-tokens", type=float, default=0, help="tokens the run is expected to see (for nanochat wd scaling)")
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--cooldown-frac", type=float, default=0.65, help="WSD: fraction of the time window spent decaying")
    p.add_argument("--final-lr-frac", type=float, default=0.05, help="final LR / peak (WSD end, cosine floor)")
    p.add_argument("--batch-tokens", type=int, default=524288)
    p.add_argument("--device-batch", type=int, default=16)
    p.add_argument("--ema-beta", type=float, default=0.0, help="weight EMA (rank 0, FP32 params only); 0 = off")
    p.add_argument("--ema-start-frac", type=float, default=0.0, help="start the EMA at this fraction of the time window")
    p.add_argument("--ema-every", type=int, default=1)
    # length
    p.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (throughput tests); the schedule still spans the stream")
    p.add_argument("--warmup-tokens", type=float, default=0, help="if > 0, warmup length in tokens (overrides --warmup-steps)")
    # io
    p.add_argument("--pools", required=True, help="name=dir,... token pools the stream refers to (order = pool index)")
    p.add_argument("--stream", required=True, help="stream.npy from stream.py")
    p.add_argument("--eval-sets", default="", help="name=dir,... held-out token sets scored (bits per byte) at the end")
    p.add_argument("--eval-at", default="", help="comma list of step fractions for extra evaluations (diagnostics)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--ckpt-every-sec", type=float, default=0, help="save a resumable checkpoint every N seconds of training (0 = off)")
    p.add_argument("--resume", default="", help="resume directory written by --ckpt-every-sec")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--snap-at", default="", help="comma list of step fractions at which rank 0 saves the EMA weights")
    p.add_argument("--snap-dir", default="", help="directory for --snap-at files (default: out-dir)")
    p.add_argument("--resume-root", default="", help="directory holding resume/ (default: out-dir)")
    return p.parse_args()


def apply_overrides(cfg, overrides):
    for item in overrides:
        k, v = item.split("=", 1)
        cur = getattr(cfg, k)
        if isinstance(cur, bool):
            v = v.lower() in ("1", "true", "yes")
        else:
            v = type(cur)(v)
        setattr(cfg, k, v)
    return cfg


def code_hash():
    h = hashlib.sha256()
    for f in sorted(Path(__file__).resolve().parent.glob("*.py")):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:16]


def main():
    args = parse_args()
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        import datetime
        # 30 min: a checkpoint write stalled >10 min on one Daytona node (Oct 26), tripping the default watchdog
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
        rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local = 0, 1, 0
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    master = rank == 0
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = Path(args.out_dir)
    if master:
        out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "train_log.jsonl", "a") if master else None

    def log(rec, echo=True):
        if master:
            rec = {"t": round(time.time() - T_PROCESS_START, 2), **rec}
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            if echo:
                print(json.dumps(rec), flush=True)

    # ---------------- model ----------------
    cfg = config_for_depth(args.preset, args.depth, aspect=args.aspect, head_dim=args.head_dim, seq_len=args.seq_len,
                           vocab=args.vocab)
    cfg = apply_overrides(cfg, args.override)
    model = build_model(cfg, device)
    counts = model.param_counts()
    flops_per_token = model.estimate_flops()
    if args.fp8:
        from fp8 import Float8LinearConfig, convert_to_float8_training
        import torch.nn as nn

        def keep(mod, fqn):
            return (isinstance(mod, nn.Linear) and mod.in_features % 16 == 0 and mod.out_features % 16 == 0
                    and min(mod.in_features, mod.out_features) >= 128)
        convert_to_float8_training(model, config=Float8LinearConfig.from_recipe_name("tensorwise"), module_filter_fn=keep)
    raw_model = model

    # ---------------- batch geometry ----------------
    T = args.seq_len
    per_micro = args.device_batch * T * world
    assert args.batch_tokens % per_micro == 0, (args.batch_tokens, per_micro)
    accum = args.batch_tokens // per_micro

    # ---------------- data ----------------
    pool_dirs = dict(kv.split("=", 1) for kv in args.pools.split(","))
    loader = StreamLoader(pool_dirs, args.stream, args.device_batch, T, rank, world, device, accum)
    n_steps = loader.n_steps
    if args.warmup_tokens > 0:
        args.warmup_steps = max(1, int(round(args.warmup_tokens / args.batch_tokens)))
    eval_sets = dict(kv.split("=", 1) for kv in args.eval_sets.split(",")) if args.eval_sets else {}
    eval_fracs = sorted(float(x) for x in args.eval_at.split(",")) if args.eval_at else []

    # ---------------- optimizer ----------------
    d = cfg.n_embd
    if args.optimizer == "adamw":
        decay = [p for p in model.parameters() if p.ndim >= 2]
        no_decay = [p for p in model.parameters() if p.ndim < 2]
        groups = [dict(params=decay, weight_decay=args.wd), dict(params=no_decay, weight_decay=0.0)]
        optimizer = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, args.beta2), eps=1e-8, fused=True)
        for g in optimizer.param_groups:
            g["initial_lr"] = g["lr"]
        wd_scaled = None
    else:
        # nanochat's scaling rules (scripts/base_train.py at 92d63d4): reference model d12, batch 2^19
        B_REF = 2 ** 19
        batch_lr_scale = (args.batch_tokens / B_REF) ** 0.5
        ref_cfg = config_for_depth("modern", 12, seq_len=T)
        with torch.device("meta"):
            ref = GPT(ref_cfg)
        D_REF = 12 * ref.param_counts()["scaling_params"]
        D = args.expected_tokens if args.expected_tokens > 0 else n_steps * args.batch_tokens
        wd_scaled = args.muon_wd * math.sqrt(args.batch_tokens / B_REF) * (D_REF / D)
        dmodel_scale = (d / 768) ** -0.5
        block_params = list(model.transformer.h.parameters())
        matrix = [p for p in block_params if p.ndim == 2]
        if cfg.pair_buckets:
            matrix += list(model.pair_up.parameters())
        block_vec = [p for p in block_params if p.ndim < 2]
        groups = []
        if args.preset == "modern" or cfg.init == "nanochat":
            groups += [
                dict(kind="adamw", params=list(model.lm_head.parameters()), lr=args.unembedding_lr * dmodel_scale * batch_lr_scale,
                     betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
                dict(kind="adamw", params=list(model.transformer.wte.parameters()), lr=args.embedding_lr * dmodel_scale * batch_lr_scale,
                     betas=(0.8, 0.995), eps=1e-10, weight_decay=0.001),
            ]
            if cfg.pair_buckets:
                groups.append(dict(kind="adamw", params=list(model.pair_table.parameters()),
                                   lr=.24 * args.embedding_lr*dmodel_scale*batch_lr_scale,
                                   betas=(.8,.995), eps=1e-10, weight_decay=.01))
            if len(model.value_embeds):
                groups.append(dict(kind="adamw", params=list(model.value_embeds.parameters()),
                                   lr=args.embedding_lr * dmodel_scale * 0.5 * batch_lr_scale, betas=(0.8, 0.995), eps=1e-10,
                                   weight_decay=0.01))
            if cfg.scalars:
                groups.append(dict(kind="adamw", params=[model.resid_lambdas], lr=args.scalar_lr * 0.01 * batch_lr_scale,
                                   betas=(0.8, 0.95), eps=1e-10, weight_decay=0.05))
                groups.append(dict(kind="adamw", params=[model.x0_lambdas], lr=args.scalar_lr * batch_lr_scale,
                                   betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0))
            smear = []
            if cfg.smear:
                smear += [model.smear_gate.weight, model.smear_lambda]
            if cfg.backout:
                smear += [model.backout_lambda]
            if smear:
                groups.append(dict(kind="adamw", params=smear, lr=0.2 * batch_lr_scale, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0))
            other_vec = block_vec + [p for m in (model.norm_f,) for p in m.parameters()]
            if other_vec:
                groups.append(dict(kind="adamw", params=other_vec, lr=args.lr, betas=(0.9, args.beta2), eps=1e-8, weight_decay=0.0))
        else:
            # classic architecture with Muon on the block matrices; everything else on AdamW at the classic LR
            emb_head = list(model.transformer.wte.parameters()) + list(model.lm_head.parameters())
            vec = block_vec + list(model.norm_f.parameters())
            groups += [dict(kind="adamw", params=emb_head, lr=args.lr, betas=(0.9, args.beta2), eps=1e-8, weight_decay=args.wd),
                       dict(kind="adamw", params=vec, lr=args.lr, betas=(0.9, args.beta2), eps=1e-8, weight_decay=0.0)]
        for shape in sorted({p.shape for p in matrix}):
            groups.append(dict(kind="muon", params=[p for p in matrix if p.shape == shape], lr=args.matrix_lr * batch_lr_scale,
                               momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=wd_scaled))
        n_grouped = sum(len(g["params"]) for g in groups)
        assert n_grouped == len(list(model.parameters())), (n_grouped, len(list(model.parameters())))
        optimizer = MuonAdamW(groups)
        for g in optimizer.param_groups:
            g["initial_lr"] = g["lr"]

    # ---------------- compile / wrap ----------------
    if not args.no_compile:
        model = torch.compile(model, dynamic=False)
    if args.optimizer == "adamw" and ddp:
        model = DDP(model, device_ids=[local])

    # ---------------- schedules ----------------
    def lr_mult(step, frac):
        warm = min(1.0, (step + 1) / max(1, args.warmup_steps))
        f = args.final_lr_frac
        if args.schedule == "cosine":
            decay = f + (1 - f) * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))
        else:
            start = 1 - args.cooldown_frac
            decay = 1.0 if frac < start else f + (1 - f) * max(0.0, (1 - frac)) / args.cooldown_frac
        return warm * decay

    def muon_momentum(step, frac):
        start = 1 - args.cooldown_frac
        if step < 400:
            return 0.85 + (0.97 - 0.85) * step / 400
        if args.schedule == "wsd" and frac >= start:
            return 0.97 + (0.90 - 0.97) * min(1.0, (frac - start) / args.cooldown_frac)
        return 0.97

    # ---------------- run ----------------
    if args.max_steps:
        n_run = min(n_steps, args.max_steps)
    else:
        n_run = n_steps
    log({"event": "start", "unix_process_start": T_PROCESS_START, "args": vars(args), "config": asdict(cfg), "params": counts, "flops_per_token": flops_per_token,
         "accum": accum, "world": world, "fa3": flash_attention.USE_FA3, "code": code_hash(), "torch": torch.__version__,
         "muon_wd_scaled": wd_scaled, "stream_tokens": loader.total_tokens, "n_steps": n_steps, "n_run": n_run,
         "tokens_per_step": loader.tokens_per_step, "dropped_tail_tokens": loader.total_tokens - n_steps * loader.tokens_per_step,
         "warmup_steps": args.warmup_steps})
    flop_f = open(out / "flop_log.jsonl", "a") if master else None

    ema, ema_steps = None, 0
    ema_params = list(raw_model.parameters())
    step, tokens, smooth = 0, 0, None
    if args.resume:
        rdir = Path(args.resume)
        mck = torch.load(rdir / "model.pt", map_location="cpu", weights_only=False)
        raw_model.load_state_dict(mck["model"])
        rck = torch.load(rdir / f"rank{rank}.pt", map_location="cpu", weights_only=False)
        opt_state = rck["opt"] if rck["opt"] is not None else \
            torch.load(rdir / "rank0.pt", map_location="cpu", weights_only=False)["opt"]
        optimizer.load_state_dict(opt_state)
        if args.optimizer == "muon":
            for group in optimizer.param_groups:
                if group.get("kind") == "muon":
                    group["initial_lr"] = args.matrix_lr * (args.batch_tokens / (2 ** 19)) ** 0.5
        loader.load_state_dict(rck["loader"])
        meta = mck["meta"]
        step, tokens, smooth, ema_steps = meta["step"], meta["tokens"], meta["smooth"], meta["ema_steps"]
        if master and mck.get("ema") is not None:
            ema = [e.to(device) for e in mck["ema"]]
        log({"event": "resumed", "from": str(rdir), "step": step})
        del mck, rck
    x, y, bounds = next(loader)

    def save_resume():
        rroot = Path(args.resume_root) if args.resume_root else out
        rdir = rroot / "resume"
        tmp = rroot / "resume.tmp"
        if master:
            tmp.mkdir(parents=True, exist_ok=True)
        if ddp:
            dist.barrier()
        own_opt = args.optimizer != "adamw" or not ddp or rank == 0
        # the loader has already advanced one micro-step past (x, y): store the position of (x, y) itself
        st = loader.state_dict()
        mic = st["micro"] - 1
        st = {"step": st["step"] - (1 if mic < 0 else 0), "micro": mic % accum}
        torch.save({"opt": optimizer.state_dict() if own_opt else None, "loader": st}, tmp / f"rank{rank}.pt")
        if master:
            meta = {"step": step, "tokens": tokens, "smooth": smooth, "ema_steps": ema_steps}
            torch.save({"model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
                        "ema": [e.cpu() for e in ema] if ema is not None else None, "meta": meta, "args": vars(args)},
                       tmp / "model.pt")
        if ddp:
            dist.barrier()
        if master:
            import shutil
            if rdir.exists():
                shutil.rmtree(rdir)
            tmp.rename(rdir)
        if ddp:
            dist.barrier()

    snap_fracs = sorted(float(v) for v in args.snap_at.split(",")) if args.snap_at else []
    snap_dir = Path(args.snap_dir) if args.snap_dir else out

    def save_snap():
        # rank 0 only: the current weight EMA (FP32), by parameter name; other ranks wait at their next reduce
        if not master or ema is None:
            return
        t_s = time.time()
        snap_dir.mkdir(parents=True, exist_ok=True)
        names = [n for n, _ in raw_model.named_parameters()]
        assert len(names) == len(ema)
        tmp_path = snap_dir / f"ema_{step}.tmp"
        torch.save({"config": asdict(cfg), "step": step, "tokens": tokens, "n_steps": n_steps,
                    "state_dict": {n: e.detach().cpu() for n, e in zip(names, ema)}}, tmp_path)
        tmp_path.replace(snap_dir / f"ema_{step}.pt")
        log({"event": "snap", "step": step, "frac": round(step / n_steps, 4), "sec": round(time.time() - t_s, 1)})

    def run_eval(tag):
        if not eval_sets:
            return None
        model_eval = raw_model
        model_eval.eval()
        t_e = time.time()
        res = evaluate_sets(model_eval, eval_sets, T, rank, world, device, out_dir=out if tag == "final" else None)
        model_eval.train()
        if master:
            rec = {"event": "eval", "tag": tag, "step": step, "tokens": tokens, "sec": round(time.time() - t_e, 1), **res}
            log(rec)
            with open(out / "eval.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            if tag != "final":
                snapshot = out / f"snapshot_{step}"
                snapshot.mkdir(exist_ok=True)
                torch.save({"config": asdict(cfg), "state_dict": {name: value.detach().cpu() for name, value in raw_model.state_dict().items()},
                            "step": step, "tokens": tokens, "args": vars(args)}, snapshot / "model.pt")
                (snapshot / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
        return res

    t_loop = time.time()
    t_first_step_end = None
    steps_proc, tokens_at_first = 0, 0
    last_ckpt = time.time()
    next_eval = [f for f in eval_fracs if f > step / max(1, n_steps)]
    next_snap = [f for f in snap_fracs if f > step / max(1, n_steps)]
    while step < n_run:
        frac = step / n_steps
        if args.fp8 and args.fp8_cooldown_frac > 0 and (steps_proc == 0 or step == math.ceil(n_steps * (1-args.fp8_cooldown_frac))):
            use_fp8 = frac < 1 - args.fp8_cooldown_frac
            for module in raw_model.modules():
                if hasattr(module, "use_fp8"):
                    module.use_fp8 = use_fp8
        lrm = lr_mult(step, frac)
        for g in optimizer.param_groups:
            g["lr"] = g["initial_lr"] * lrm
            if g.get("kind") == "muon":
                g["momentum"] = muon_momentum(step, frac)
                g["weight_decay"] = wd_scaled * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))
        for micro in range(accum):
            if args.optimizer == "adamw" and ddp and micro < accum - 1:
                with model.no_sync():
                    loss = model(x, y, bounds=bounds)
                    (loss / accum).backward()
            else:
                loss = model(x, y, bounds=bounds)
                (loss / accum).backward()
            if not (step == n_run - 1 and micro == accum - 1):
                x, y, bounds = next(loader)
        gnorm = None
        if args.optimizer == "adamw" and args.clip > 0:
            gnorm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.clip)
        optimizer.step()
        model.zero_grad(set_to_none=True)
        step += 1
        tokens += args.batch_tokens
        steps_proc += 1
        if steps_proc == 1:
            torch.cuda.synchronize()
            t_first_step_end = time.time()
            tokens_at_first = tokens
            gc.collect(); gc.freeze(); gc.disable()
        if step % args.log_every == 0 or step <= 3 or step == n_run:
            lv = loss.item()
            smooth = lv if smooth is None else 0.9 * smooth + 0.1 * lv
            el = time.time() - t_first_step_end if t_first_step_end else 0
            steady_tps = (tokens - tokens_at_first) / el if el > 0 and steps_proc > 1 else 0
            log({"step": step, "frac": round(step / n_steps, 4), "loss": round(lv, 4), "smooth": round(smooth, 4),
                 "lrm": round(lrm, 4), "tok_s": int(steady_tps),
                 "mfu": round(100 * steady_tps * flops_per_token / (H100_BF16_PEAK * world), 2),
                 "gnorm": round(float(gnorm), 3) if gnorm is not None else None,
                 "mem_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)}, echo=(step % (args.log_every * 10) == 0 or step <= 3))
            if master:
                flop_f.write(json.dumps({"step": step, "tokens": tokens, "flops": tokens * flops_per_token,
                                         "t": round(time.time() - T_PROCESS_START, 1)}) + "\n")
                flop_f.flush()
        if master and args.ema_beta > 0 and step / n_steps >= args.ema_start_frac and step % args.ema_every == 0:
            with torch.no_grad():
                if ema is None:
                    ema = [p.detach().to(torch.float32,copy=True) for p in ema_params]
                else:
                    for e, p in zip(ema, ema_params):
                        e.lerp_(p.detach().float(), 1 - args.ema_beta ** args.ema_every)
            ema_steps += 1
        if next_eval and step / n_steps >= next_eval[0] and step < n_run:
            next_eval.pop(0)
            run_eval(f"frac{step / n_steps:.3f}")
        if next_snap and step / n_steps >= next_snap[0] and step < n_run:
            next_snap.pop(0)
            save_snap()
        # checkpoint decision must be identical on every rank (a per-rank wall clock desynchronised the ranks and
        # deadlocked NCCL on Oct 28): rank 0 decides every 50 steps and broadcasts the flag
        if args.ckpt_every_sec and step % 50 == 0 and step < n_run:
            want = torch.tensor([1.0 if time.time() - last_ckpt > args.ckpt_every_sec else 0.0], device=device)
            if ddp:
                dist.broadcast(want, 0)
            if want.item() > 0:
                t_c = time.time()
                save_resume()
                last_ckpt = time.time()
                log({"event": "checkpoint", "step": step, "sec": round(time.time() - t_c, 1)})
        if step % 5000 == 0:
            gc.collect()

    torch.cuda.synchronize()
    t_train_end = time.time()
    summary = {"event": "train_end", "steps": step, "tokens": tokens, "flops": tokens * flops_per_token,
               "flops_per_token": flops_per_token, "n_steps_schedule": n_steps,
               "startup_sec": round(t_loop - T_PROCESS_START, 1),
               "first_step_sec": round((t_first_step_end or t_train_end) - t_loop, 1),
               "steady_sec": round(t_train_end - (t_first_step_end or t_train_end), 1),
               "steady_tok_s": int((tokens - tokens_at_first) / max(1e-9, t_train_end - (t_first_step_end or t_train_end))),
               "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)}
    summary["mfu"] = round(100 * summary["steady_tok_s"] * flops_per_token / (H100_BF16_PEAK * world), 2)
    if not args.no_save and master:
        sd = {k: v.detach().to("cpu") for k, v in raw_model.state_dict().items()}
        torch.save({"config": asdict(cfg), "state_dict": sd, "step": step, "tokens": tokens, "args": vars(args)},
                   out / "model.pt")
        (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
        if ema is not None:
            ema_of = {id(p): e for p, e in zip(ema_params, ema)}
            name_of = {id(p): n for n, p in raw_model.named_parameters()}
            sd_ema = dict(sd)
            for pid, e in ema_of.items():
                sd_ema[name_of[pid]] = e.detach().to(device="cpu",dtype=sd[name_of[pid]].dtype)
            torch.save({"config": asdict(cfg), "state_dict": sd_ema, "step": step, "tokens": tokens, "args": vars(args),
                        "ema": {"beta": args.ema_beta, "start_frac": args.ema_start_frac, "updates": ema_steps}},
                       out / "model_ema.pt")
    summary["save_sec"] = round(time.time() - t_train_end, 1)
    if master:
        # exact exposure accounting: stream positions [0, P) were inputs (targets reach P); documents that start at or
        # after P were never trained, and the document containing P was trained only up to P (both listed)
        P = step * loader.tokens_per_step
        first_partial = int(np.searchsorted(loader.cum, P, side="right")) - 1
        tail = {"trained_input_tokens": int(P), "stream_tokens": int(loader.total_tokens),
                "untrained_tail_tokens": int(loader.total_tokens - P),
                "partial_doc_stream_index": first_partial if first_partial < len(loader.stream) else None,
                "partial_doc_gid": int(loader.stream[first_partial]) if first_partial < len(loader.stream) else None,
                "partial_doc_trained_tokens": int(P - loader.cum[first_partial]) if first_partial < len(loader.stream) else None,
                "untrained_doc_gids": [int(g) for g in loader.stream[first_partial + 1:]]}
        (out / "UNTRAINED_TAIL.json").write_text(json.dumps(tail))
        summary["untrained_tail_tokens"] = tail["untrained_tail_tokens"]
        summary["untrained_tail_docs"] = len(tail["untrained_doc_gids"]) + (1 if tail["partial_doc_gid"] is not None else 0)
    if master:
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
    log(summary)
    res = run_eval("final")
    if master and res is not None:
        summary["eval"] = res
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
