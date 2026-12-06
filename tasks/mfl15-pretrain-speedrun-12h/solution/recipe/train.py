"""
Pretrain a GPT from scratch on one node until a wall-clock deadline.

The clock starts when this process starts (before imports). Every arm stops at the same
deadline, so throughput differences are charged to the arm that causes them. The learning
rate schedule is a function of the elapsed fraction of the training window, measured on
rank 0 and broadcast every step.

    torchrun --standalone --nproc_per_node=8 train.py --preset modern --depth 20 \
        --optimizer muon --schedule wsd --budget-sec 3600 --data-dir /data/shards --out-dir /ckpt/run

Arms: --preset classic|modern (plus per-feature overrides), --optimizer adamw|muon,
--schedule cosine|wsd, --packing contiguous|bestfit, --fp8.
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
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpt import GPT, GPTConfig, Linear, build_model, config_for_depth  # noqa: E402
from data import make_loader  # noqa: E402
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
    p.add_argument("--override", action="append", default=[], help="GPTConfig field=value, repeatable")
    p.add_argument("--fp8", action="store_true")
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
    p.add_argument("--warmup-steps", type=int, default=40)
    p.add_argument("--cooldown-frac", type=float, default=0.65, help="WSD: fraction of the time window spent decaying")
    p.add_argument("--final-lr-frac", type=float, default=0.05, help="final LR / peak (WSD end, cosine floor)")
    p.add_argument("--batch-tokens", type=int, default=524288)
    p.add_argument("--device-batch", type=int, default=16)
    p.add_argument("--packing", choices=["contiguous", "bestfit", "windows"], default="bestfit")
    p.add_argument("--ema-beta", type=float, default=0.0, help="weight EMA (rank 0, FP32 params only); 0 = off")
    p.add_argument("--ema-start-frac", type=float, default=0.0, help="start the EMA at this fraction of the time window")
    p.add_argument("--ema-every", type=int, default=1)
    # clock
    p.add_argument("--budget-sec", type=float, required=True, help="total wall clock from process start to checkpoint on disk")
    p.add_argument("--reserve-sec", type=float, default=-1, help="time kept for the final save (-1 = auto)")
    p.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (throughput tests)")
    # io
    p.add_argument("--data-dir", required=True)
    p.add_argument("--shard-glob", default="edu_fineweb_train_*.bin", help="training shard file pattern in --data-dir")
    p.add_argument("--mix-shards", type=int, default=1, help="draw documents/rows from K open shards per rank (1 = one shard at a time)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--ckpt-every-sec", type=float, default=0, help="save a resumable checkpoint every N seconds of training (0 = off)")
    p.add_argument("--resume", default="", help="resume directory written by --ckpt-every-sec")
    p.add_argument("--no-compile", action="store_true")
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
    cfg = config_for_depth(args.preset, args.depth, aspect=args.aspect, head_dim=args.head_dim, seq_len=args.seq_len)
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
        D = args.expected_tokens if args.expected_tokens > 0 else D_REF
        wd_scaled = args.muon_wd * math.sqrt(args.batch_tokens / B_REF) * (D_REF / D)
        dmodel_scale = (d / 768) ** -0.5
        block_params = list(model.transformer.h.parameters())
        matrix = [p for p in block_params if p.ndim == 2]
        block_vec = [p for p in block_params if p.ndim < 2]
        groups = []
        if args.preset == "modern" or cfg.init == "nanochat":
            groups += [
                dict(kind="adamw", params=list(model.lm_head.parameters()), lr=args.unembedding_lr * dmodel_scale * batch_lr_scale,
                     betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
                dict(kind="adamw", params=list(model.transformer.wte.parameters()), lr=args.embedding_lr * dmodel_scale * batch_lr_scale,
                     betas=(0.8, 0.995), eps=1e-10, weight_decay=0.001),
            ]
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

    # ---------------- data ----------------
    loader = make_loader(args.packing, args.data_dir, args.device_batch, T, rank, world, args.data_seed, device,
                         pattern=args.shard_glob, mix=args.mix_shards)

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

    # ---------------- clock ----------------
    weight_bytes = sum(p.numel() * p.element_size() for p in raw_model.parameters())
    reserve = args.reserve_sec if args.reserve_sec >= 0 else 20 + (2 if args.ema_beta > 0 else 1) * weight_bytes / 0.5e9
    deadline = T_PROCESS_START + args.budget_sec - reserve
    log({"event": "start", "args": vars(args), "config": asdict(cfg), "params": counts, "flops_per_token": flops_per_token,
         "accum": accum, "world": world, "fa3": flash_attention.USE_FA3, "code": code_hash(), "reserve_sec": round(reserve, 1),
         "muon_wd_scaled": wd_scaled, "torch": torch.__version__})

    ema, ema_steps = None, 0
    ema_params = [p for p in raw_model.parameters() if p.dtype == torch.float32]
    step, tokens, smooth = 0, 0, None
    resumed = None
    if args.resume:
        rdir = Path(args.resume)
        mck = torch.load(rdir / "model.pt", map_location="cpu", weights_only=False)
        raw_model.load_state_dict(mck["model"])
        rck = torch.load(rdir / f"rank{rank}.pt", map_location="cpu", weights_only=False)
        opt_state = rck["opt"] if rck["opt"] is not None else \
            torch.load(rdir / "rank0.pt", map_location="cpu", weights_only=False)["opt"]
        optimizer.load_state_dict(opt_state)
        loader.load_state_dict(rck["loader"])
        x, y = rck["x"].to(device), rck["y"].to(device)
        meta = mck["meta"]
        step, tokens, smooth, ema_steps = meta["step"], meta["tokens"], meta["smooth"], meta["ema_steps"]
        if master and mck.get("ema") is not None:
            ema = [e.to(device) for e in mck["ema"]]
        resumed = meta
        log({"event": "resumed", "from": str(rdir), "step": step, "train_elapsed": meta["train_elapsed"]})
        del mck, rck
    else:
        x, y = next(loader)
    t_loop = time.time()
    t_loop_proc = t_loop
    if resumed:
        t_loop -= resumed["train_elapsed"]
        deadline = t_loop + resumed["window"]
    window = deadline - t_loop
    n_ckpt = int(resumed["train_elapsed"] // args.ckpt_every_sec) if (resumed and args.ckpt_every_sec) else 0

    def save_resume(frac):
        rdir = out / "resume"
        if master:
            (rdir.parent / "resume.tmp").mkdir(parents=True, exist_ok=True)
        if ddp:
            dist.barrier()
        tmp = out / "resume.tmp"
        # DDP + AdamW keeps identical optimizer state on every rank: save it once (rank 0) to spare disk
        own_opt = args.optimizer != "adamw" or not ddp or rank == 0
        torch.save({"opt": optimizer.state_dict() if own_opt else None, "loader": loader.state_dict(),
                    "x": x.cpu(), "y": y.cpu()}, tmp / f"rank{rank}.pt")
        if master:
            meta = {"step": step, "tokens": tokens, "smooth": smooth, "ema_steps": ema_steps, "frac": frac,
                    "train_elapsed": time.time() - t_loop, "window": window}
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

    clock = torch.zeros(1, device=device)
    t_first_step_end = None
    steps_proc, tokens_at_first = 0, 0
    while True:
        frac = (time.time() - t_loop) / max(1.0, deadline - t_loop)
        clock.fill_(frac)
        if ddp:
            dist.broadcast(clock, 0)
        frac = clock.item()
        if frac >= 1.0 or (args.max_steps and step >= args.max_steps):
            break
        lrm = lr_mult(step, frac)
        for g in optimizer.param_groups:
            g["lr"] = g["initial_lr"] * lrm
            if g.get("kind") == "muon":
                g["momentum"] = muon_momentum(step, frac)
                g["weight_decay"] = wd_scaled * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))
        for micro in range(accum):
            if args.optimizer == "adamw" and ddp and micro < accum - 1:
                with model.no_sync():
                    loss = model(x, y)
                    (loss / accum).backward()
            else:
                loss = model(x, y)
                (loss / accum).backward()
            x, y = next(loader)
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
        if step % args.log_every == 0 or step <= 3:
            lv = loss.item()
            smooth = lv if smooth is None else 0.9 * smooth + 0.1 * lv
            el = time.time() - t_first_step_end if t_first_step_end else 0
            steady_tps = (tokens - tokens_at_first) / el if el > 0 and steps_proc > 1 else 0
            log({"step": step, "frac": round(frac, 4), "loss": round(lv, 4), "smooth": round(smooth, 4), "lrm": round(lrm, 4),
                 "tok_s": int(steady_tps), "mfu": round(100 * steady_tps * flops_per_token / (H100_BF16_PEAK * world), 2),
                 "gnorm": round(float(gnorm), 3) if gnorm is not None else None,
                 "mem_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)}, echo=(step % (args.log_every * 10) == 0 or step <= 3))
        if master and args.ema_beta > 0 and frac >= args.ema_start_frac and step % args.ema_every == 0:
            with torch.no_grad():
                if ema is None:
                    ema = [p.detach().clone() for p in ema_params]
                else:
                    torch._foreach_lerp_(ema, [p.detach() for p in ema_params], 1 - args.ema_beta ** args.ema_every)
            ema_steps += 1
        if args.ckpt_every_sec and int(frac * window // args.ckpt_every_sec) > n_ckpt:
            n_ckpt = int(frac * window // args.ckpt_every_sec)
            t_c = time.time()
            save_resume(frac)
            log({"event": "checkpoint", "step": step, "sec": round(time.time() - t_c, 1)})
        if step % 5000 == 0:
            gc.collect()

    torch.cuda.synchronize()
    t_train_end = time.time()
    summary = {"event": "train_end", "steps": step, "tokens": tokens,
               "startup_sec": round(t_loop_proc - T_PROCESS_START, 1),
               "first_step_sec": round((t_first_step_end or t_train_end) - t_loop_proc, 1),
               "steady_sec": round(t_train_end - (t_first_step_end or t_train_end), 1),
               "steady_tok_s": int((tokens - tokens_at_first) / max(1e-9, t_train_end - (t_first_step_end or t_train_end))),
               "resumed_from_step": resumed["step"] if resumed else None,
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
                sd_ema[name_of[pid]] = e.detach().to("cpu")
            torch.save({"config": asdict(cfg), "state_dict": sd_ema, "step": step, "tokens": tokens, "args": vars(args),
                        "ema": {"beta": args.ema_beta, "start_frac": args.ema_start_frac, "updates": ema_steps}},
                       out / "model_ema.pt")
    # no barrier here: a stalled final write on rank 0 must not trip the NCCL watchdog on the other ranks
    t_end = time.time()
    summary.update({"save_sec": round(t_end - t_train_end, 1), "total_sec": round(t_end - T_PROCESS_START, 1),
                    "budget_sec": args.budget_sec, "within_budget": t_end - T_PROCESS_START <= args.budget_sec})
    log(summary)
    if master:
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
    if ddp and not master:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
