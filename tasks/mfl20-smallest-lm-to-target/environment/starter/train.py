"""
Pretrain a GPT from scratch on one node to a fixed compute, token or step horizon.

Nanochat-lineage trainer (forked from nanochat 92d63d4, MIT; wall-clock horizon) with the starter preset, --width
and tied embeddings (gpt.py).

Horizon (exactly one): --target-flops C (charged FLOPs, see flops.py and --flop-convention), --tokens D, or
--steps S. The schedule is a function of the step fraction, so a run is defined by its horizon, not its speed.

Recipe: --recipe baseline_v1 | nanochat | none (recipe.py) sets batch, learning rates and Muon weight decay
from the run's actual D; explicit flags (--batch-tokens, --matrix-lr, ...) override it.

    torchrun --standalone --nproc_per_node=8 train.py --preset starter --depth 12 --target-flops 1e18 \
        --recipe baseline_v1 --lr-mult 1 --tau-mult 1 --data-dir /data/pool --out-dir /ckpt/run \
        --dev-bin /data/dev/dev_v1.bin --token-bytes /data/tok/token_bytes.npy

One process per GPU also works (no torchrun; world size 1), so eight small runs can share a node.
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
from gpt import GPT, config_for_depth, build_model  # noqa: E402
import data as data_mod  # noqa: E402
from data import make_loader  # noqa: E402
from optim import MuonAdamW  # noqa: E402
import flash_attention  # noqa: E402
import flops as flops_mod  # noqa: E402
import eval_bpb  # noqa: E402
import recipe as recipe_mod  # noqa: E402

BF16_PEAK = 989e12   # dense BF16 peak per GPU, H100 SXM and H200

# Scale-free check: every quantity that depends on the step, token count or width is registered here as
# name -> function(step). `--dry-run` evaluates all of them at fixed step fractions, so a change's traces can be
# compared at two scales. Baseline knobs (per optimizer group LR, weight decay, Muon momentum) are registered
# in main(); a change that adds such a quantity must register it too.
KNOBS = {}
TRACE_FRACS = [0.0, 0.001, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]


def parse_args():
    p = argparse.ArgumentParser()
    # model
    p.add_argument("--preset", choices=["classic", "modern", "starter"], required=True)
    p.add_argument("--depth", type=int, required=True)
    p.add_argument("--width", type=int, default=0, help="model dim (0 = depth * aspect, rounded to head_dim)")
    p.add_argument("--aspect", type=int, default=64)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--vocab", type=int, default=32768)
    p.add_argument("--override", action="append", default=[], help="GPTConfig field=value, repeatable")
    p.add_argument("--fp8", action="store_true")
    # horizon
    p.add_argument("--target-flops", type=float, default=0)
    p.add_argument("--tokens", type=float, default=0)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--flop-convention", choices=["model", "model+opt"], default="model",
                   help="what --target-flops counts: model fwd+bwd only, or plus optimizer matmuls")
    # recipe
    p.add_argument("--recipe", choices=["baseline_v1", "nanochat", "none"], default="baseline_v1")
    p.add_argument("--lr-mult", type=float, default=1.0)
    p.add_argument("--tau-mult", type=float, default=1.0)
    p.add_argument("--batch-mult", type=float, default=1.0)
    p.add_argument("--batch-exp", type=float, default=0.383)
    p.add_argument("--tied-lr-mult", type=float, default=1.0)
    p.add_argument("--tau-tpp-exp", type=float, default=0.0, help="baseline_v1: tau x (tokens per N / 12)^exp; 0 = constant tau")
    p.add_argument("--lr-n-exp", type=float, default=0.0, help="baseline_v1: all LRs x (N / 110.1M)^-exp; 0 = off")
    p.add_argument("--muon-width-exp", type=float, default=0.0, help="baseline_v1: Muon LR x (d_model / 768)^-exp; 0 = off")
    p.add_argument("--adam-width-exp", type=float, default=0.0,
                   help="baseline_v1: AdamW LRs x (d_model / 768)^-exp on top of nanochat's ^-0.5; 0 = off")
    p.add_argument("--nanochat-expected-tokens", type=float, default=0, help="D the nanochat rule scales weight decay with")
    # explicit knobs (override the recipe; 0 or negative = from the recipe)
    p.add_argument("--optimizer", choices=["adamw", "muon"], default="muon")
    p.add_argument("--batch-tokens", type=int, default=0)
    p.add_argument("--matrix-lr", type=float, default=0)
    p.add_argument("--embedding-lr", type=float, default=0)
    p.add_argument("--unembedding-lr", type=float, default=0)
    p.add_argument("--tied-lr", type=float, default=0)
    p.add_argument("--scalar-lr", type=float, default=0)
    p.add_argument("--muon-wd", type=float, default=-1)
    p.add_argument("--tied-wd", type=float, default=0.01)
    p.add_argument("--lr", type=float, default=1e-3, help="AdamW peak LR (adamw optimizer, and other vector params)")
    p.add_argument("--wd", type=float, default=0.1, help="AdamW weight decay (adamw optimizer)")
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=1.0, help="global grad-norm clip (adamw optimizer only, 0 = off)")
    # schedule (fractions of total steps: scale-free)
    p.add_argument("--schedule", choices=["wsd", "cosine", "linear"], default="wsd")
    p.add_argument("--warmup-frac", type=float, default=0.02)
    p.add_argument("--warmdown-frac", type=float, default=0.65, help="WSD: fraction of steps spent decaying")
    p.add_argument("--final-lr-frac", type=float, default=0.05)
    p.add_argument("--momentum-warmup-frac", type=float, default=0.04, help="Muon momentum 0.85 -> 0.97 over this fraction")
    p.add_argument("--wd-schedule", choices=["cosine", "constant"], default="cosine", help="Muon weight decay over training")
    p.add_argument("--device-batch", type=int, default=16, help="sequences per GPU per micro-step (lowered to fit the batch)")
    # data
    p.add_argument("--data-dir", default="")
    p.add_argument("--shard-glob", default="pool_v1_*.bin")
    p.add_argument("--bos-id", type=int, default=32767)
    p.add_argument("--packing", choices=["contiguous", "bestfit"], default="bestfit")
    p.add_argument("--mix-shards", type=int, default=8)
    p.add_argument("--synthetic", action="store_true", help="uniform random tokens (throughput tests)")
    # evaluation (the pinned evaluator eval_bpb.py, protocol v2: [BOS] + 2,048-token windows, bits per UTF-8 byte)
    p.add_argument("--dev-bin", default="")
    p.add_argument("--token-bytes", default="", help=".npy of UTF-8 byte length per token id")
    p.add_argument("--eval-fracs", default="", help="comma list of step fractions for in-run evals, e.g. 0.25,0.5")
    p.add_argument("--eval-tokens", type=float, default=10e6, help="dev tokens for in-run evals (0 = all)")
    p.add_argument("--final-eval-tokens", type=float, default=0, help="dev tokens for the final eval (0 = all)")
    p.add_argument("--eval-batch", type=int, default=8)
    # seeds, io
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-seed", type=int, default=0)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--ckpt-every-frac", type=float, default=0, help="resumable checkpoint every this fraction of steps")
    p.add_argument("--resume", default="")
    p.add_argument("--max-steps", type=int, default=0, help="stop early after this many steps (throughput tests)")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--no-flop-check", action="store_true")
    p.add_argument("--cpu-test", action="store_true", help="tiny CPU run for code checks (set TORCHDYNAMO_DISABLE=1)")
    p.add_argument("--dry-run", action="store_true",
                   help="resolve the plan and write knobs.json (every registered knob at step fractions); no training, no GPU")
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


def host_info():
    def read(path):
        try:
            return Path(path).read_text().strip()
        except Exception:
            return None
    cpuinfo = read("/proc/cpuinfo") or ""
    model = next((l.split(":", 1)[1].strip() for l in cpuinfo.splitlines() if l.startswith("model name")), None)
    return {"dmi_product_name": read("/sys/class/dmi/id/product_name"), "dmi_sys_vendor": read("/sys/class/dmi/id/sys_vendor"),
            "cpu_hypervisor_flag": " hypervisor" in cpuinfo, "cpu_model": model, "nproc": os.cpu_count(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "hostname": os.uname().nodename}


class SyntheticLoader:
    """Uniform random tokens of the right shape on the GPU (throughput tests only; no data I/O)."""
    def __init__(self, B, T, V, seed, device):
        self.g = torch.Generator(device=device)
        self.g.manual_seed(seed)
        self.B, self.T, self.V, self.device = B, T, V, device

    def __iter__(self):
        return self

    def __next__(self):
        r = torch.randint(0, self.V, (self.B, self.T + 1), generator=self.g, device=self.device)
        return r[:, :-1].contiguous(), r[:, 1:].contiguous()   # views have stride T+1; compiled view(-1) needs contiguous

    def state_dict(self):
        return {"kind": "synthetic"}

    def load_state_dict(self, st):
        pass


def evaluate_bpb(model, dev, token_bytes, T, bos, max_tokens, batch, rank, world, device):
    """The pinned evaluator, protocol v2 (eval_bpb.py, a byte-identical copy of the shared file):
    each window is [BOS] + s[2048k : 2048k+2048], the BOS position's prediction is dropped, every target except BOS is
    scored, bits per UTF-8 byte. Returns mean NLL (nats per scored token) and bpb."""
    assert T == eval_bpb.WINDOW and bos == eval_bpb.BOS_ID, "the pinned protocol fixes the window and BOS"
    max_windows = int(max_tokens // T) if max_tokens else 0
    r = eval_bpb.evaluate_stream(model, dev, token_bytes, device, rank, world, batch=batch, max_windows=max_windows)
    return {"dev_loss": r["nll_per_token"], "dev_bpb": r["bpb"], "dev_windows": r["windows"],
            "dev_scored_tokens": r["scored_tokens"], "dev_bytes": r["scored_bytes"], "dev_protocol": r["protocol"]}


def main():
    args = parse_args()
    assert sum(bool(x) for x in (args.target_flops, args.tokens, args.steps)) == 1, "give exactly one horizon"
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        import datetime
        # 30 min: a checkpoint write stalled >10 min on one Daytona node (Oct 26), tripping the default watchdog
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
        rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local = 0, 1, 0
    cuda = not (args.cpu_test or args.dry_run)
    device = torch.device("cuda", local) if cuda else torch.device("meta" if args.dry_run else "cpu")
    if cuda:
        torch.cuda.set_device(device)
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    peak_mem = (lambda: torch.cuda.max_memory_allocated() / 2 ** 30) if cuda else (lambda: 0.0)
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
    data_mod.EOT = args.bos_id
    cfg = config_for_depth(args.preset, args.depth, aspect=args.aspect, head_dim=args.head_dim, seq_len=args.seq_len,
                           vocab=args.vocab, width=args.width)
    cfg = apply_overrides(cfg, args.override)
    model = build_model(cfg, device)
    counts = model.param_counts()
    T = args.seq_len
    # Counted before any FP8 conversion: Float8Linear is not gpt.Linear, and counting after it undercounts ~12x
    # (nanochat 92d63d4 bug, open PR #815; see PR_LINEAGE.md).
    n_matmul = flops_mod.matmul_params(model)
    f_model = flops_mod.model_flops_per_token(model, T)
    flop_check = None
    if master and not args.no_flop_check and not args.dry_run:
        measured = flops_mod.measured_matmul_flops(model, T, cfg.vocab_size, device)
        flop_check = {"measured_matmul_per_token": measured / T, "analytic_matmul_per_token": 6 * n_matmul,
                      "ratio": measured / T / (6 * n_matmul)}
    if args.fp8:
        from fp8 import Float8LinearConfig, convert_to_float8_training
        import torch.nn as nn

        def keep(mod, fqn):
            return (isinstance(mod, nn.Linear) and mod.in_features % 16 == 0 and mod.out_features % 16 == 0
                    and min(mod.in_features, mod.out_features) >= 128)
        convert_to_float8_training(model, config=Float8LinearConfig.from_recipe_name("tensorwise"), module_filter_fn=keep)
    raw_model = model
    d = cfg.n_embd

    # ---------------- horizon and recipe ----------------
    # Optimizer FLOPs depend on the Muon matrix shapes only (not the batch); computed from a dry grouping below.
    shapes = sorted({tuple(p.shape) for p in raw_model.transformer.h.parameters() if p.ndim == 2})
    opt_step_flops = 0
    if args.optimizer == "muon":
        for shp in shapes:
            k = sum(1 for p in raw_model.transformer.h.parameters() if p.ndim == 2 and tuple(p.shape) == shp)
            s, l = min(shp), max(shp)
            opt_step_flops += k * 5 * (4 * s * s * l + 2 * s ** 3)

    def tokens_for(C, B):
        per_tok = f_model + (opt_step_flops / B if args.flop_convention == "model+opt" else 0)
        return C / per_tok

    rec = {}
    if args.recipe != "none":
        kw = {}
        if args.recipe == "baseline_v1":
            kw = dict(lr_mult=args.lr_mult, tau_mult=args.tau_mult, batch_mult=args.batch_mult, batch_exp=args.batch_exp,
                      tied_lr_mult=args.tied_lr_mult, batch_tokens=args.batch_tokens, N=n_matmul,
                      tau_tpp_exp=args.tau_tpp_exp, lr_n_exp=args.lr_n_exp, muon_width_exp=args.muon_width_exp,
                      adam_width_exp=args.adam_width_exp)
        else:
            kw = dict(D_expected=args.nanochat_expected_tokens or 0, batch_tokens=args.batch_tokens)
        if args.target_flops:
            D = tokens_for(args.target_flops, args.batch_tokens or recipe_mod.pow2_batch(args.target_flops / f_model))
            if args.recipe == "nanochat" and not kw["D_expected"]:
                kw["D_expected"] = D
            rec = recipe_mod.resolve(args.recipe, d, D, **kw)
            D = tokens_for(args.target_flops, rec["batch_tokens"])
            rec = recipe_mod.resolve(args.recipe, d, D, **kw)   # batch from the final D (stable after one pass)
        elif args.tokens:
            D = args.tokens
            if args.recipe == "nanochat" and not kw["D_expected"]:
                kw["D_expected"] = D
            rec = recipe_mod.resolve(args.recipe, d, D, **kw)
        else:
            B0 = args.batch_tokens or recipe_mod.B_REF
            D = args.steps * B0
            if args.recipe == "nanochat" and not kw["D_expected"]:
                kw["D_expected"] = D
            rec = recipe_mod.resolve(args.recipe, d, D, **kw)
    B = args.batch_tokens or rec.get("batch_tokens") or recipe_mod.B_REF
    if args.target_flops:
        total_steps = int(tokens_for(args.target_flops, B) // B)
    elif args.tokens:
        total_steps = int(args.tokens // B)
    else:
        total_steps = args.steps
    total_steps = max(1, total_steps)
    # weight decay from the timescale uses the final step count
    if args.recipe == "baseline_v1" and args.muon_wd < 0:
        rec["muon_wd"] = 1.0 / (rec["tau"] * (args.matrix_lr or rec["matrix_lr"]) * total_steps)
    knob = lambda name, flag: flag if flag > 0 else rec.get(name)
    matrix_lr = knob("matrix_lr", args.matrix_lr) or 0.02
    embedding_lr = knob("embedding_lr", args.embedding_lr) or 0.3
    unembedding_lr = knob("unembedding_lr", args.unembedding_lr) or 0.008
    tied_lr = knob("tied_lr", args.tied_lr) or 0.008
    scalar_lr = knob("scalar_lr", args.scalar_lr) or 0.5
    muon_wd = args.muon_wd if args.muon_wd >= 0 else rec.get("muon_wd", 0.0)

    # ---------------- batch geometry ----------------
    dev_b = args.device_batch
    while dev_b > 1 and B % (dev_b * T * world) != 0:
        dev_b //= 2
    per_micro = dev_b * T * world
    assert B % per_micro == 0, (B, per_micro)
    accum = B // per_micro

    # ---------------- optimizer ----------------
    if args.optimizer == "adamw":
        decay = [p for p in model.parameters() if p.ndim >= 2]
        no_decay = [p for p in model.parameters() if p.ndim < 2]
        groups = [dict(params=decay, weight_decay=args.wd), dict(params=no_decay, weight_decay=0.0)]
        optimizer = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, args.beta2), eps=1e-8, fused=True)
    else:
        block_params = list(model.transformer.h.parameters())
        matrix = [p for p in block_params if p.ndim == 2]
        block_vec = [p for p in block_params if p.ndim < 2]
        groups = []
        if args.preset in ("modern", "starter") or cfg.init == "nanochat":
            if cfg.tie_embeddings:
                groups += [dict(kind="adamw", params=[model.lm_head.weight], lr=tied_lr, betas=(0.8, 0.96), eps=1e-10,
                                weight_decay=args.tied_wd)]
            else:
                groups += [
                    dict(kind="adamw", params=list(model.lm_head.parameters()), lr=unembedding_lr, betas=(0.8, 0.96),
                         eps=1e-10, weight_decay=0.01),
                    dict(kind="adamw", params=list(model.transformer.wte.parameters()), lr=embedding_lr,
                         betas=(0.8, 0.995), eps=1e-10, weight_decay=0.001),
                ]
            if len(model.value_embeds):
                groups.append(dict(kind="adamw", params=list(model.value_embeds.parameters()), lr=embedding_lr * 0.5,
                                   betas=(0.8, 0.995), eps=1e-10, weight_decay=0.01))
            if cfg.scalars:
                groups.append(dict(kind="adamw", params=[model.resid_lambdas], lr=scalar_lr * 0.01, betas=(0.8, 0.95),
                                   eps=1e-10, weight_decay=0.05))
                groups.append(dict(kind="adamw", params=[model.x0_lambdas], lr=scalar_lr, betas=(0.96, 0.95), eps=1e-10,
                                   weight_decay=0.0))
            smear = []
            if cfg.smear:
                smear += [model.smear_gate.weight, model.smear_lambda]
            if cfg.backout:
                smear += [model.backout_lambda]
            if smear:
                s = math.sqrt(B / recipe_mod.B_REF)
                groups.append(dict(kind="adamw", params=smear, lr=0.2 * s * args.lr_mult, betas=(0.8, 0.95), eps=1e-10,
                                   weight_decay=0.0))
            other_vec = block_vec + list(model.norm_f.parameters())
            if other_vec:
                groups.append(dict(kind="adamw", params=other_vec, lr=args.lr, betas=(0.9, args.beta2), eps=1e-8,
                                   weight_decay=0.0))
        else:
            emb_head = list({id(p): p for p in list(model.transformer.wte.parameters())
                             + list(model.lm_head.parameters())}.values())
            vec = block_vec + list(model.norm_f.parameters())
            groups += [dict(kind="adamw", params=emb_head, lr=args.lr, betas=(0.9, args.beta2), eps=1e-8, weight_decay=args.wd),
                       dict(kind="adamw", params=vec, lr=args.lr, betas=(0.9, args.beta2), eps=1e-8, weight_decay=0.0)]
        for shape in sorted({p.shape for p in matrix}):
            groups.append(dict(kind="muon", params=[p for p in matrix if p.shape == shape], lr=matrix_lr,
                               momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=muon_wd))
        n_grouped = sum(len(g["params"]) for g in groups)
        assert n_grouped == len(list(model.parameters())), (n_grouped, len(list(model.parameters())))
        optimizer = MuonAdamW(groups)
        assert flops_mod.muon_flops_per_step(optimizer) == opt_step_flops
    for g in optimizer.param_groups:
        g["initial_lr"] = g["lr"]
        g["initial_wd"] = g.get("weight_decay", 0.0)

    # ---------------- compile / wrap ----------------
    if not args.no_compile and not args.dry_run:
        model = torch.compile(model, dynamic=False)
    if args.optimizer == "adamw" and ddp:
        model = DDP(model, device_ids=[local])

    # ---------------- data ----------------
    if args.dry_run:
        loader = None
    elif args.synthetic:
        loader = SyntheticLoader(dev_b, T, cfg.vocab_size, args.data_seed * 1000 + rank, device)
    else:
        loader = make_loader(args.packing, args.data_dir, dev_b, T, rank, world, args.data_seed, device,
                             pattern=args.shard_glob, mix=args.mix_shards)
    dev = token_bytes = None
    if args.dev_bin and not args.dry_run:
        dev = data_mod.load_shard(args.dev_bin)
        token_bytes = np.load(args.token_bytes)
    eval_steps = sorted({max(1, min(total_steps - 1, int(round(float(f) * total_steps))))
                         for f in args.eval_fracs.split(",") if f.strip()})

    # ---------------- schedules (fractions of total steps) ----------------
    warm_steps = max(1, round(args.warmup_frac * total_steps))
    mom_steps = max(1, round(args.momentum_warmup_frac * total_steps))

    def lr_mult(step):
        frac = step / total_steps
        warm = min(1.0, (step + 1) / warm_steps)
        f = args.final_lr_frac
        if args.schedule == "cosine":
            decay = f + (1 - f) * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))
        elif args.schedule == "linear":
            decay = f + (1 - f) * max(0.0, 1.0 - frac)
        else:
            start = 1 - args.warmdown_frac
            decay = 1.0 if frac < start else f + (1 - f) * max(0.0, (1 - frac)) / args.warmdown_frac
        return warm * decay

    def muon_momentum(step):
        frac = step / total_steps
        start = 0.0 if args.schedule == "linear" else 1 - args.warmdown_frac
        if step < mom_steps:
            return 0.85 + (0.97 - 0.85) * step / mom_steps
        if args.schedule in ("wsd", "linear") and frac >= start and args.warmdown_frac > 0:
            return 0.97 + (0.90 - 0.97) * min(1.0, (frac - start) / max(1e-9, 1 - start))
        return 0.97

    def wd_mult(step):
        if args.wd_schedule == "constant":
            return 1.0
        return 0.5 * (1 + math.cos(math.pi * min(step / total_steps, 1.0)))

    host = host_info()
    tokens_total = total_steps * B
    charged_model = f_model * tokens_total
    charged_opt = opt_step_flops * total_steps
    plan = {"N": n_matmul, "params": counts, "d_model": d, "n_layer": cfg.n_layer, "batch_tokens": B, "steps": total_steps,
            "tokens": tokens_total, "tokens_per_N": tokens_total / n_matmul, "model_flops_per_token": f_model,
            "attn_flops_per_token": flops_mod.attention_flops_per_token(raw_model, T), "opt_flops_per_step": opt_step_flops,
            "charged_flops_model": charged_model, "charged_flops_model_opt": charged_model + charged_opt,
            "matrix_lr": matrix_lr, "embedding_lr": embedding_lr, "unembedding_lr": unembedding_lr, "tied_lr": tied_lr,
            "scalar_lr": scalar_lr, "muon_wd": muon_wd, "tau": rec.get("tau"), "accum": accum, "device_batch": dev_b,
            "warmup_steps": warm_steps, "momentum_warmup_steps": mom_steps}
    log({"event": "start", "args": vars(args), "config": asdict(cfg), "plan": plan, "flop_check": flop_check,
         "world": world, "fa3": flash_attention.USE_FA3, "code": code_hash(), "torch": torch.__version__, "host": host})

    for i, g in enumerate(optimizer.param_groups):
        kind = g.get("kind", "adamw")
        shape = "x".join(str(v) for v in g["params"][0].shape)
        KNOBS[f"g{i}_{kind}_{shape}.lr"] = (lambda st, g=g: g["initial_lr"] * lr_mult(st))
        if kind == "muon":
            KNOBS[f"g{i}_{kind}_{shape}.wd"] = (lambda st, g=g: g["initial_wd"] * wd_mult(st))
            KNOBS[f"g{i}_{kind}_{shape}.momentum"] = muon_momentum
        else:
            KNOBS[f"g{i}_{kind}_{shape}.wd"] = (lambda st, g=g: g["initial_wd"])
    if args.dry_run:
        steps_at = [min(total_steps - 1, int(round(f * total_steps))) for f in TRACE_FRACS]
        traces = {k: [float(fn(st)) for st in steps_at] for k, fn in sorted(KNOBS.items())}
        rec = {"plan": plan, "trace_fracs": TRACE_FRACS, "trace_steps": steps_at, "knobs": traces, "code": code_hash(),
               "args": vars(args)}
        (out / "knobs.json").write_text(json.dumps(rec, indent=1))
        log({"event": "dry_run_done", "knobs": len(traces)})
        return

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
        assert meta["total_steps"] == total_steps and meta["batch_tokens"] == B, "resume with a different horizon"
        step, tokens, smooth = meta["step"], meta["tokens"], meta["smooth"]
        resumed = meta
        log({"event": "resumed", "from": str(rdir), "step": step})
        del mck, rck
    else:
        x, y = next(loader)

    def save_resume():
        rdir, tmp = out / "resume", out / "resume.tmp"
        if master:
            tmp.mkdir(parents=True, exist_ok=True)
        if ddp:
            dist.barrier()
        own_opt = args.optimizer != "adamw" or not ddp or rank == 0
        torch.save({"opt": optimizer.state_dict() if own_opt else None, "loader": loader.state_dict(),
                    "x": x.cpu(), "y": y.cpu()}, tmp / f"rank{rank}.pt")
        if master:
            meta = {"step": step, "tokens": tokens, "smooth": smooth, "total_steps": total_steps, "batch_tokens": B}
            torch.save({"model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()}, "meta": meta,
                        "args": vars(args)}, tmp / "model.pt")
        if ddp:
            dist.barrier()
        if master:
            import shutil
            if rdir.exists():
                shutil.rmtree(rdir)
            tmp.rename(rdir)
        if ddp:
            dist.barrier()

    def run_eval(tag, max_tokens):
        raw_model.eval()   # uncompiled: no recompiles for the eval batch shape
        t0 = time.time()
        res = evaluate_bpb(raw_model, dev, token_bytes, T, args.bos_id, max_tokens, args.eval_batch, rank, world, device)
        raw_model.train()
        res.update({"event": "eval", "tag": tag, "step": step, "frac": round(step / total_steps, 4), "tokens": tokens,
                    "charged_flops_model": f_model * tokens, "eval_sec": round(time.time() - t0, 1)})
        log(res)
        return res

    ckpt_steps = set()
    if args.ckpt_every_frac > 0:
        k = 1
        while k * args.ckpt_every_frac < 1.0:
            ckpt_steps.add(int(round(k * args.ckpt_every_frac * total_steps)))
            k += 1
    t_loop = time.time()
    t_first_step_end, steps_proc, tokens_at_first = None, 0, 0
    nonfinite = False
    while step < total_steps:
        if args.max_steps and steps_proc >= args.max_steps:
            break
        lrm = lr_mult(step)
        for g in optimizer.param_groups:
            g["lr"] = g["initial_lr"] * lrm
            if g.get("kind") == "muon":
                g["momentum"] = muon_momentum(step)
                g["weight_decay"] = g["initial_wd"] * wd_mult(step)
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
        tokens += B
        steps_proc += 1
        if steps_proc == 1:
            sync()
            t_first_step_end = time.time()
            tokens_at_first = tokens
            gc.collect(); gc.freeze(); gc.disable()
        if step % args.log_every == 0 or step <= 3 or step == total_steps:
            lv = loss.item()
            if not math.isfinite(lv):
                nonfinite = True
            smooth = lv if smooth is None else 0.9 * smooth + 0.1 * lv
            el = time.time() - t_first_step_end if t_first_step_end else 0
            steady_tps = (tokens - tokens_at_first) / el if el > 0 and steps_proc > 1 else 0
            log({"step": step, "frac": round(step / total_steps, 4), "loss": round(lv, 4), "smooth": round(smooth, 4),
                 "lrm": round(lrm, 4), "tok_s": int(steady_tps),
                 "mfu": round(100 * steady_tps * f_model / (BF16_PEAK * world), 2),
                 "gnorm": round(float(gnorm), 3) if gnorm is not None else None,
                 "mem_gib": round(peak_mem(), 1)}, echo=(step % (args.log_every * 10) == 0 or step <= 3))
            if nonfinite:
                log({"event": "nonfinite_loss", "step": step})
                break
        if dev is not None and step in eval_steps:
            run_eval(f"frac{step / total_steps:.3f}", args.eval_tokens)
        if step in ckpt_steps:
            t_c = time.time()
            save_resume()
            log({"event": "checkpoint", "step": step, "sec": round(time.time() - t_c, 1)})
        if step % 5000 == 0:
            gc.collect()

    sync()
    t_train_end = time.time()
    steady = t_train_end - (t_first_step_end or t_train_end)
    summary = {"event": "train_end", "steps": step, "steps_planned": total_steps, "tokens": tokens,
               "complete": step == total_steps and not nonfinite, "nonfinite": nonfinite,
               "N": n_matmul, "d_model": d, "n_layer": cfg.n_layer, "batch_tokens": B,
               "charged_flops_model": f_model * tokens, "charged_flops_model_opt": f_model * tokens + opt_step_flops * step,
               "opt_flops": opt_step_flops * step, "startup_sec": round(t_loop - T_PROCESS_START, 1),
               "first_step_sec": round((t_first_step_end or t_train_end) - t_loop, 1), "steady_sec": round(steady, 1),
               "steady_tok_s": int((tokens - tokens_at_first) / max(1e-9, steady)),
               "resumed_from_step": resumed["step"] if resumed else None,
               "peak_mem_gib": round(peak_mem(), 1), "world": world,
               "gpu": host["gpu"], "dmi_product_name": host["dmi_product_name"], "cpu_hypervisor_flag": host["cpu_hypervisor_flag"],
               "code": code_hash(), "lr_mult": args.lr_mult, "tau_mult": args.tau_mult, "batch_mult": args.batch_mult,
               "tied_lr_mult": args.tied_lr_mult, "tau_tpp_exp": args.tau_tpp_exp, "lr_n_exp": args.lr_n_exp,
               "muon_width_exp": args.muon_width_exp, "adam_width_exp": args.adam_width_exp, "seed": args.seed,
               "data_seed": args.data_seed}
    summary["mfu"] = round(100 * summary["steady_tok_s"] * f_model / (BF16_PEAK * world), 2)
    if dev is not None and not nonfinite:
        summary.update({k: v for k, v in run_eval("final", args.final_eval_tokens).items()
                        if k.startswith("dev_") or k == "eval_sec"})
    t_eval_end = time.time()
    if not args.no_save and master:
        sd = {k: v.detach().to("cpu") for k, v in raw_model.state_dict().items()}
        torch.save({"config": asdict(cfg), "state_dict": sd, "step": step, "tokens": tokens, "args": vars(args)},
                   out / "model.pt")
        (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    t_end = time.time()
    summary.update({"save_sec": round(t_end - t_eval_end, 1), "total_sec": round(t_end - T_PROCESS_START, 1)})
    log(summary)
    if master:
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
    if ddp and not master:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
