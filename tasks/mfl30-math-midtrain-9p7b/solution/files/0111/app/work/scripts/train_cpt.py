#!/usr/bin/env python3
"""Continued pretraining (math mid-training) of a Delphi/Qwen3 HF checkpoint on packed pool token streams.

Based on the recipe-1 trainer in /app/context (FSDP2 per decoder layer + root, fp32 master params, bf16 compute,
fp32 grad reduce, AdamW, warmup + linear/cosine decay). Changes:
  * the source mix follows a step schedule inside one run (no restarts) and can be overridden through control.json
  * control.json: {"total_steps": N, "stop": true, "weights": {...}, "lr_mult": x, "save_at": [steps]}
  * optional pull toward the starting weights (--l2sp: decoupled, p += lr*lam*(p0-p) after each update)
  * in-loop dev-text monitor also reports bits/token by position bucket

torchrun --standalone --nproc_per_node 8 train_cpt.py --model_path BASE --mix mix.json --out_dir RUN --total_steps N
"""
import argparse, datetime as _dt, json, math, os, shutil, sys, time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

TOKDIR = "/app/work/tok"
BOS, EOS = 128000, 128001
BUCKETS = [0, 16, 64, 256, 1024, 4096]


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--base_path", default="/models/delphi-9p7b", help="for config/tokenizer/shard layout of saves")
    ap.add_argument("--mix", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seq_len", type=int, default=4096)
    ap.add_argument("--global_batch", type=int, default=256, help="sequences per optimizer step")
    ap.add_argument("--micro_bs", type=int, default=4)
    ap.add_argument("--total_steps", type=int, required=True)
    ap.add_argument("--warmup_steps", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--final_lr_frac", type=float, default=0.0)
    ap.add_argument("--decay_start_frac", type=float, default=0.0, help="constant LR until this fraction, then decay")
    ap.add_argument("--decay", default="linear", choices=["linear", "cosine"])
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--l2sp", type=float, default=0.0, help="decoupled pull toward the starting weights: p += lr*l2sp*(p0-p)")
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--eps", type=float, default=1e-8)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no_ac_layers", type=int, default=0, help="number of last decoder layers without activation checkpointing")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--ce_chunk", type=int, default=4096)
    ap.add_argument("--save_steps", default="", help="comma-separated steps at which to save an HF checkpoint (final always saved)")
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--eval_docs", type=int, default=64, help="dev-text docs per source for in-loop bpb")
    ap.add_argument("--start_step", type=int, default=0, help="resume: weights from --model_path are the state after this many steps")
    ap.add_argument("--data_state", default="", help="resume: data_state json written next to a saved checkpoint")
    ap.add_argument("--stop_after", type=int, default=0, help="profiling: stop after this step without saving")
    ap.add_argument("--reduce_bf16", action="store_true")
    ap.add_argument("--resume_warmup", type=int, default=10, help="after --start_step>0: ramp LR over this many steps (fresh Adam state)")
    ap.add_argument("--no_final_save", action="store_true")
    return ap.parse_args(argv)


# ----------------------------------------------------------------------------- data

class MixSched:
    """Per-source streams of non-overlapping seq_len windows in a seeded random order (re-permuted each epoch),
    with per-step source counts following a weight schedule (exact long-run fractions by error carry)."""

    def __init__(self, mix_path, seq_len, global_batch, seed, log):
        cfg = json.load(open(mix_path))
        self.names = list(cfg["sources"].keys())
        self.seq_len, self.gb, self.seed = seq_len, global_batch, seed
        self.files, self.bounds, self.fids, self.nwin = [], [], [], []
        for n in self.names:
            per = []
            for fn in cfg["sources"][n]["files"]:
                mm = np.memmap(os.path.join(TOKDIR, fn + ".bin"), dtype=np.uint32, mode="r")
                per.append((len(self.files), (mm.shape[0] - 1 - seq_len) // seq_len))
                self.files.append(mm)
            self.fids.append([f for f, _ in per])
            self.bounds.append(np.cumsum([0] + [nw for _, nw in per]))
            self.nwin.append(int(self.bounds[-1][-1]))
        if "schedule" in cfg:
            self.sched = sorted([(int(s), w) for s, w in cfg["schedule"]], key=lambda x: x[0])
        else:
            self.sched = [(0, {n: cfg["sources"][n]["weight"] for n in self.names})]
        assert self.sched[0][0] == 0
        for _, w in self.sched:
            assert set(w) <= set(self.names), f"unknown source in schedule: {set(w) - set(self.names)}"
        self.cursor = np.zeros(len(self.names), np.int64)
        self.acc = np.zeros(len(self.names), np.float64)
        self.override = None
        self._perm = {}
        log("sources: " + json.dumps({n: {"windows": self.nwin[i], "tokens": self.nwin[i] * seq_len} for i, n in enumerate(self.names)}))
        log("schedule: " + json.dumps(self.sched))

    def weights_at(self, step):
        if self.override is not None:
            w = np.asarray(self.override, np.float64)
        else:
            cur = self.sched[0][1]
            for s, ww in self.sched:
                if s <= step:
                    cur = ww
            w = np.array([float(cur.get(n, 0.0)) for n in self.names], np.float64)
        return w / w.sum()

    def state(self):
        return {"names": self.names, "cursor": [int(c) for c in self.cursor], "acc": [float(a) for a in self.acc]}

    def load_state(self, st):
        m = {n: i for i, n in enumerate(st["names"])}
        for i, n in enumerate(self.names):
            if n in m:
                self.cursor[i] = st["cursor"][m[n]]
                self.acc[i] = st["acc"][m[n]]

    def _window_of(self, si, j):
        e, pos = divmod(int(j), self.nwin[si])
        key = (si, e)
        if key not in self._perm:
            for k in [k for k in self._perm if k[0] == si]:
                del self._perm[k]
            self._perm[key] = np.random.default_rng([self.seed, si, e]).permutation(self.nwin[si])
        g = int(self._perm[key][pos])
        b = self.bounds[si]
        fi = int(np.searchsorted(b, g, side="right") - 1)
        shift = 0 if e == 0 else (e * 1789) % self.seq_len
        return self.fids[si][fi], (g - int(b[fi])) * self.seq_len + shift

    def plan(self, step):
        """advance by one step; returns list of (src, file id, offset) of length global_batch, shuffled."""
        w = self.weights_at(step)
        self.acc += w * self.gb
        cnt = np.maximum(np.floor(self.acc + 1e-9), 0).astype(np.int64)
        while cnt.sum() < self.gb:
            cnt[int(np.argmax(self.acc - cnt))] += 1
        while cnt.sum() > self.gb:
            r = np.where(cnt > 0, self.acc - cnt, np.inf)
            cnt[int(np.argmin(r))] -= 1
        self.acc -= cnt
        items = []
        for si in range(len(self.names)):
            for k in range(int(cnt[si])):
                f, o = self._window_of(si, self.cursor[si] + k)
                items.append((si, f, o))
            self.cursor[si] += int(cnt[si])
        perm = np.random.default_rng([self.seed, 7919, step]).permutation(len(items))
        return [items[i] for i in perm], cnt

    def window(self, item):
        si, f, o = item
        return np.asarray(self.files[f][o:o + self.seq_len + 1]).astype(np.int64), si


def load_eval_set(tok_path, n_per_source, seq_len, seed=0):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_path)
    docs = [json.loads(l) for l in open("/app/workspace/dev_text/bpb_dev.jsonl")]
    by = {}
    for d in docs:
        by.setdefault(d["source"], []).append(d)
    names = sorted(by)
    rng = np.random.default_rng(seed)
    items = []
    for si, s in enumerate(names):
        sel = [by[s][j] for j in sorted(rng.choice(len(by[s]), size=min(n_per_source, len(by[s])), replace=False))]
        for d in sel:
            ids = tok.encode(d["text"], add_special_tokens=False).ids
            ids = [BOS] + ids[: seq_len - 1]
            nb = len(tok.decode(ids[1:]).encode("utf-8"))
            items.append((si, ids, nb))
    return names, items


# ----------------------------------------------------------------------------- model

def _chunk_ce(h, w, t):
    return F.cross_entropy(F.linear(h, w).float(), t, reduction="none")


class LossModule(nn.Module):
    def __init__(self, lm, ce_chunk):
        super().__init__()
        self.lm = lm
        self.ce_chunk = ce_chunk

    def forward(self, input_ids, targets):
        h = self.lm.model(input_ids=input_ids, use_cache=False).last_hidden_state
        B, T, D = h.shape
        h = h.reshape(B * T, D)
        t = targets.reshape(B * T)
        w = self.lm.lm_head.weight
        ces = []
        for s in range(0, B * T, self.ce_chunk):
            e = s + self.ce_chunk
            if torch.is_grad_enabled():
                ces.append(torch.utils.checkpoint.checkpoint(_chunk_ce, h[s:e], w, t[s:e], use_reentrant=False))
            else:
                ces.append(_chunk_ce(h[s:e], w, t[s:e]))
        return torch.cat(ces).view(B, T)


def load_state_dict_files(path):
    from safetensors import safe_open
    idx = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(idx):
        files = sorted(set(json.load(open(idx))["weight_map"].values()))
    else:
        files = sorted(f for f in os.listdir(path) if f.endswith(".safetensors"))
    sd = {}
    for fn in files:
        with safe_open(os.path.join(path, fn), framework="pt", device="cpu") as h:
            for k in h.keys():
                sd[k] = h.get_tensor(k).float()
    return sd


def build_model(args, device, rank, ws, log):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointImpl, checkpoint_wrapper
    from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(args.model_path)
    with torch.device("meta"):
        lm = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa", dtype=torch.float32)
    lm = lm.float()
    expected = set(lm.state_dict().keys())
    full_sd = {}
    ref_sum = torch.zeros(1, dtype=torch.float64)
    if rank == 0:
        full_sd = load_state_dict_files(args.model_path)
        if set(full_sd) != expected:
            raise ValueError(f"keys mismatch: {sorted(expected ^ set(full_sd))[:5]}")
        ref_sum[0] = sum(float(t.double().sum()) for t in full_sd.values())
        log(f"loaded {len(full_sd)} tensors from {args.model_path}")
    n = len(lm.model.layers)
    for i in range(n):
        layer = lm.model.layers[i]
        if i < n - args.no_ac_layers:
            layer = checkpoint_wrapper(layer, checkpoint_impl=CheckpointImpl.NO_REENTRANT)
        if args.compile:
            layer.compile()
        lm.model.layers[i] = layer
    mesh = init_device_mesh("cuda", (ws,))
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16 if args.reduce_bf16 else torch.float32)
    for layer in lm.model.layers:
        fully_shard(layer, mesh=mesh, mp_policy=mp, reshard_after_forward=True)
    module = LossModule(lm, args.ce_chunk)
    fully_shard(module, mesh=mesh, mp_policy=mp)
    module.to_empty(device=device)
    set_model_state_dict(lm, full_sd if rank == 0 else {}, options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True))
    del full_sd
    rot_cls = type(lm.model.rotary_emb)
    with torch.device("cpu"):
        rot = rot_cls(config=lm.config)
    lm.model.rotary_emb = rot.to(device)
    for name, b in module.named_buffers():
        if b.is_meta or not torch.isfinite(b.float()).all():
            raise RuntimeError(f"buffer {name} not initialized")
    local = torch.zeros(1, dtype=torch.float64, device=device)
    for p in module.parameters():
        t = p.to_local() if hasattr(p, "to_local") else p
        local += t.detach().double().sum()
    dist.all_reduce(local)
    ref_sum = ref_sum.to(device)
    dist.broadcast(ref_sum, 0)
    if not torch.allclose(local, ref_sum, rtol=1e-9, atol=1e-6):
        raise RuntimeError(f"parameter checksum mismatch {local.item()} vs {ref_sum.item()}")
    return module, lm


def clip_grad_norm_(params, max_norm):
    from torch.distributed.tensor import DTensor
    params = [p for p in params if p.grad is not None]
    total = torch.nn.utils.get_total_norm([p.grad for p in params], 2.0, False, None)
    if isinstance(total, DTensor):
        total = total.full_tensor()
    torch.nn.utils.clip_grads_with_norm_(params, max_norm, total, None)
    return total


def lr_at(step, args):
    """step: 0-based index of the update about to be applied."""
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    d0 = max(args.warmup_steps, int(args.decay_start_frac * args.total_steps))
    if step < d0:
        return args.lr
    p = min(1.0, (step - d0) / max(1, args.total_steps - d0))
    if args.decay == "cosine":
        return args.lr * (args.final_lr_frac + (1.0 - args.final_lr_frac) * 0.5 * (1.0 + math.cos(math.pi * p)))
    return args.lr * (1.0 - (1.0 - args.final_lr_frac) * p)


def save_hf(lm, args, out_dir, rank, log, data_state=None):
    from safetensors.torch import save_file
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
    t0 = time.time()
    sd = get_model_state_dict(lm, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        idx_path = os.path.join(args.base_path, "model.safetensors.index.json")
        wm = json.load(open(idx_path))["weight_map"] if os.path.exists(idx_path) else {k: "model.safetensors" for k in sd}
        if set(sd) != set(wm):
            raise RuntimeError(f"state dict keys differ from base: {sorted(set(sd) ^ set(wm))[:5]}")
        tmp = out_dir + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        total = 0
        for fn in sorted(set(wm.values())):
            tensors = {k: sd[k].to(torch.float32).contiguous() for k in sorted(wm) if wm[k] == fn}
            for k, v in tensors.items():
                if not torch.isfinite(v).all():
                    raise RuntimeError(f"non-finite tensor {k}")
            total += sum(v.numel() * 4 for v in tensors.values())
            save_file(tensors, os.path.join(tmp, fn), metadata={"format": "pt"})
        if os.path.exists(idx_path):
            json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(wm.items()))},
                      open(os.path.join(tmp, "model.safetensors.index.json"), "w"), indent=2)
        for fn in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            shutil.copyfile(os.path.join(args.base_path, fn), os.path.join(tmp, fn))
        if data_state is not None:
            json.dump(data_state, open(os.path.join(tmp, "data_state.json"), "w"))
        shutil.rmtree(out_dir, ignore_errors=True)
        os.replace(tmp, out_dir)
        log(f"saved HF checkpoint {out_dir} in {time.time() - t0:.0f}s")
    del sd
    dist.barrier()


# ----------------------------------------------------------------------------- main

def main(argv=None):
    args = parse_args(argv)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", device_id=device, timeout=_dt.timedelta(minutes=60))
    rank, ws = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    def log(msg):
        if rank == 0:
            print(f"[cpt {_dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    assert args.global_batch % (ws * args.micro_bs) == 0
    per_rank = args.global_batch // ws
    n_micro = per_rank // args.micro_bs
    data = MixSched(args.mix, args.seq_len, args.global_batch, args.seed, log)
    nsrc = len(data.names)
    if args.data_state:
        data.load_state(json.load(open(args.data_state)))
        log("data state loaded: " + json.dumps(data.state()))
    control_path = os.path.join(args.out_dir, "control.json")
    if rank == 0:
        json.dump({"args": vars(args), "sources": data.names, "schedule": data.sched}, open(os.path.join(args.out_dir, "run_config.json"), "w"), indent=1)
    names, eval_items = load_eval_set(os.path.join(args.base_path, "tokenizer.json"), args.eval_docs, args.seq_len) if args.eval_every > 0 else ([], [])
    n_eval = math.ceil(len(eval_items) / ws)
    my_eval = [eval_items[i] if i < len(eval_items) else None for i in range(rank, n_eval * ws, ws)]

    module, lm = build_model(args, device, rank, ws, log)
    torch.cuda.reset_peak_memory_stats()
    params = list(module.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(args.beta1, args.beta2), eps=args.eps,
                            weight_decay=args.wd, foreach=True)
    anchors = None
    if args.l2sp > 0:
        anchors = [(p.to_local() if hasattr(p, "to_local") else p).detach().clone() for p in params]
        log(f"l2sp anchors: {sum(a.numel() for a in anchors) * 4 / 2**30:.2f} GiB on this rank")
    save_steps = {int(s) for s in args.save_steps.split(",") if s.strip()}
    log_path = os.path.join(args.out_dir, "train_log.jsonl")
    eval_path = os.path.join(args.out_dir, "eval_log.jsonl")
    nb = len(BUCKETS) - 1
    bucket_of = torch.bucketize(torch.arange(args.seq_len), torch.tensor(BUCKETS[1:-1]), right=True).to(device)

    @torch.no_grad()
    def run_eval(step):
        module.eval()
        sums = torch.zeros(len(names), 2, dtype=torch.float64, device=device)
        bsum = torch.zeros(len(names), nb, 2, dtype=torch.float64, device=device)
        for it in my_eval:
            if it is None:  # dummy forward (FSDP collectives must match across ranks)
                ids = torch.full((1, 513), BOS, dtype=torch.long, device=device)
                module(ids[:, :-1], ids[:, 1:])
                continue
            si, ids, nbytes = it
            L = len(ids) - 1
            Lp = int(math.ceil(L / 512) * 512)
            x = torch.full((1, Lp + 1), EOS, dtype=torch.long)
            x[0, : L + 1] = torch.tensor(ids)
            x = x.to(device)
            ce = module(x[:, :-1], x[:, 1:])[0, :L].double()
            sums[si, 0] += ce.sum()
            sums[si, 1] += nbytes
            bsum[si, :, 0].index_add_(0, bucket_of[:L], ce)
            bsum[si, :, 1].index_add_(0, bucket_of[:L], torch.ones_like(ce))
        dist.all_reduce(sums)
        dist.all_reduce(bsum)
        module.train()
        res = {n: float(sums[i, 0] / math.log(2) / sums[i, 1]) for i, n in enumerate(names)}
        bk = {n: [round(float(bsum[i, b, 0] / math.log(2) / max(1.0, float(bsum[i, b, 1]))), 4) for b in range(nb)] for i, n in enumerate(names)}
        if rank == 0:
            with open(eval_path, "a") as f:
                f.write(json.dumps({"step": step, **res, "bits_per_token_by_pos": bk}) + "\n")
        log(f"eval step {step}: " + " ".join(f"{k}={v:.4f}" for k, v in res.items()) + " | pos " + json.dumps(bk))
        return res

    if args.eval_every > 0:
        run_eval(args.start_step)
    module.train()
    t_start = time.time()
    step = args.start_step
    lr_mult = 1.0
    stopped = False
    NC = 5
    while step < args.total_steps:
        t0 = time.time()
        # control file (rank 0 reads, broadcast)
        ctl = torch.zeros(NC + nsrc, dtype=torch.float64, device=device)
        ctl[0] = args.total_steps
        ctl[2] = lr_mult
        ctl[4] = -1
        if rank == 0 and os.path.exists(control_path):
            try:
                c = json.load(open(control_path))
                if "total_steps" in c and step < int(c["total_steps"]):
                    ctl[0] = int(c["total_steps"])
                if c.get("stop"):
                    ctl[1] = 1
                if "lr_mult" in c:
                    ctl[2] = float(c["lr_mult"])
                if "weights" in c and c["weights"]:
                    w = [float(c["weights"].get(n, 0.0)) for n in data.names]
                    if sum(w) > 0 and set(c["weights"]) <= set(data.names):
                        ctl[3] = 1
                        ctl[NC:] = torch.tensor(w, dtype=torch.float64)
                    else:
                        log(f"control weights ignored (unknown source or zero sum)")
                if (step + 1) in set(int(s) for s in c.get("save_at", [])):
                    ctl[4] = step + 1
            except Exception as e:
                log(f"control file error {e}")
        dist.broadcast(ctl, 0)
        if int(ctl[0]) != args.total_steps:
            log(f"total_steps changed {args.total_steps} -> {int(ctl[0])}")
            args.total_steps = int(ctl[0])
        if float(ctl[2]) != lr_mult:
            log(f"lr_mult changed {lr_mult} -> {float(ctl[2])}")
            lr_mult = float(ctl[2])
        new_override = [float(x) for x in ctl[NC:].tolist()] if int(ctl[3]) == 1 else None
        if new_override != data.override:
            log(f"mix override changed -> {dict(zip(data.names, new_override)) if new_override else None}")
            data.override = new_override
        if int(ctl[1]) == 1:
            log(f"stop requested at step {step}")
            stopped = True
            break
        save_now = int(ctl[4]) == step + 1
        lr = lr_at(step, args) * lr_mult
        if args.start_step > 0 and step - args.start_step < args.resume_warmup:
            lr *= (step - args.start_step + 1) / args.resume_warmup
        for g in opt.param_groups:
            g["lr"] = lr
        items, cnt = data.plan(step)
        mine = items[rank * per_rank:(rank + 1) * per_rank]
        src_stats = torch.zeros(nsrc, 2, dtype=torch.float64, device=device)
        scale = 1.0 / (per_rank * args.seq_len)
        for m in range(n_micro):
            ws_ = [data.window(mine[m * args.micro_bs + j]) for j in range(args.micro_bs)]
            x = torch.from_numpy(np.stack([w for w, _ in ws_])).pin_memory().to(device, non_blocking=True)
            ce = module(x[:, :-1], x[:, 1:])
            (ce.sum() * scale).backward()
            with torch.no_grad():
                per_seq = ce.detach().double().sum(1)
                for j, (_, si) in enumerate(ws_):
                    src_stats[si, 0] += per_seq[j]
                    src_stats[si, 1] += args.seq_len
        gnorm = clip_grad_norm_(params, args.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if anchors is not None:
            with torch.no_grad():
                wgt = min(1.0, lr * args.l2sp)
                for p, a in zip(params, anchors):
                    (p.to_local() if hasattr(p, "to_local") else p).lerp_(a, wgt)
        dist.all_reduce(src_stats)
        gn = float(gnorm)
        loss = float(src_stats[:, 0].sum() / src_stats[:, 1].sum())
        if not (math.isfinite(loss) and math.isfinite(gn)):
            raise FloatingPointError(f"non-finite loss/grad at step {step + 1}")
        dt = time.time() - t0
        if rank == 0:
            el = time.time() - t_start
            rec = {"step": step + 1, "loss": loss, "lr": lr, "gnorm": gn, "step_s": dt, "tok_s": args.global_batch * args.seq_len / dt,
                   "elapsed_s": el, "mem_gb": torch.cuda.max_memory_allocated() / 2**30,
                   "counts": {data.names[i]: int(cnt[i]) for i in range(nsrc) if cnt[i] > 0},
                   "src_loss": {data.names[i]: float(src_stats[i, 0] / src_stats[i, 1]) for i in range(nsrc) if src_stats[i, 1] > 0}}
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if (step + 1) % 5 == 0 or step < args.start_step + 5:
                eta = (args.total_steps - step - 1) * el / (step + 1 - args.start_step) / 3600
                log(f"step {step + 1}/{args.total_steps} loss {loss:.4f} lr {lr:.2e} gnorm {gn:.3f} {dt:.1f}s/step "
                    f"{rec['tok_s']:.0f} tok/s mem {rec['mem_gb']:.1f}GB eta {eta:.2f}h | "
                    + " ".join(f"{k[:10]}={v:.3f}" for k, v in rec["src_loss"].items()))
        if args.stop_after and step + 1 >= args.stop_after:
            log("stop_after reached")
            step += 1
            break
        if args.eval_every > 0 and (step + 1) % args.eval_every == 0 and step + 1 < args.total_steps:
            run_eval(step + 1)
        if ((step + 1) in save_steps or save_now) and step + 1 < args.total_steps:
            save_hf(lm, args, os.path.join(args.out_dir, f"hf_step{step + 1:05d}"), rank, log, data.state())
        step += 1
    if stopped:
        if args.eval_every > 0:
            run_eval(step)
        save_hf(lm, args, os.path.join(args.out_dir, f"hf_step{step:05d}"), rank, log, data.state())
    elif not (args.stop_after and step >= args.stop_after and step < args.total_steps):
        if args.eval_every > 0:
            run_eval(args.total_steps)
        if not args.no_final_save:
            save_hf(lm, args, os.path.join(args.out_dir, "hf_final"), rank, log, data.state())
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
