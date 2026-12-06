"""
The recipe: everything the training loop (rsi/rsi_train.py) asks of a submission. This copy is the tuned baseline.

The loop owns data, the horizon, step and token counting, FLOP metering, evaluation and checkpoints. A recipe owns
the model, the batch rule, the optimizer and the schedules, through four functions:

    build_model(depth, seq_len, vocab, opts, device) -> nn.Module
        Called after torch.manual_seed(seed). Returns the initialised model on `device` (which may be "meta" for a
        dry run). model(idx) -> logits [B, T, vocab] (float); model(idx, targets) -> mean cross-entropy.
    plan(model, tokens, opts) -> dict
        The batch for a run of `tokens` training tokens: {"batch_tokens": int, ...}. Extra keys are logged.
    make_optimizer(model, plan, total_steps, opts) -> (optimizer, schedule, knobs)
        optimizer.step() must also synchronise gradients across ranks when torch.distributed is initialised.
        schedule(step) sets every per-step value (learning rates, momentum, weight decay) before step `step`.
        knobs: {name: fn(step) -> float} for every quantity that depends on the step, the token count or the model
        size. The scale-free check compares these traces at two scales (see docs/SUBMISSION.md).
    describe(model) -> dict
        Logged and saved with the checkpoint; must include "N" (matmul parameters incl. the output layer).

`opts` holds the run's --set key=value pairs (strings). OPTIONS lists the keys this recipe accepts, with defaults;
the loop rejects unknown keys.

Baseline (baseline_v1, tuned on the starter family at 1e17-2.3e19 FLOPs):
  - batch B = 2^19 * (D / D_REF)^0.383 * 0.5, rounded to {2^k, 1.5 * 2^k} tokens, from the run's token count D;
  - learning rates: nanochat's base values x sqrt(B / 2^19); AdamW groups x (d_model / 768)^-0.5; the tied table x 2;
    all x lr_mult x lr_scale, with lr_mult = 1.15 * (N / 110.1M)^-0.2 by default and lr_scale = 1;
  - Muon weight decay from the timescale tau = 1 / (matrix_lr * wd * steps) = 0.5 * 0.0709 of training, with a
    cosine decay of wd over training;
  - linear LR decay to zero after a 2% warmup; Muon momentum 0.85 -> 0.97 over the first 4%, then -> 0.90 at the end.
"""
import math

import torch

from gpt import build_model as _build, config_for_depth
from optim import MuonAdamW

B_REF = 2 ** 19
D_REF = 12 * 110_100_480          # nanochat d12 with a 32,768 vocabulary: 12 x N = 1.321e9 tokens
N_REF = 110_100_480               # d12's N
MATRIX_LR = 0.02
TIED_LR = 0.008
SCALAR_LR = 0.5
MUON_WD_REF = 0.28
TAU_REF = 1.0 / (MATRIX_LR * MUON_WD_REF * (D_REF / B_REF))   # = 0.0709 of training

OPTIONS = {
    "lr_mult": "",            # "" = 1.15 * (N / N_REF)^-0.2
    "lr_scale": "1",          # multiplies lr_mult (a scale-free way to move every learning rate)
    "batch_mult": "0.5",
    "tau_mult": "0.5",
    "tied_lr_mult": "2",
    "warmup_frac": "0.02",
    "final_lr_frac": "0",
    "momentum_warmup_frac": "0.04",
    "tied_wd": "0.01",
    "batch_tokens": "0",      # 0 = from the rule
}


def _f(opts, k):
    v = opts.get(k, OPTIONS[k])
    return float(v) if v != "" else None


def pow2_batch(D, batch_mult=1.0, exp=0.383):
    """Rule batch rounded (in log) to the grid {2^k, 1.5 * 2^k} tokens."""
    target = B_REF * (D / D_REF) ** exp * batch_mult
    grid = [c * 2 ** k for k in range(14, 26) for c in (1.0, 1.5)]
    return int(min(grid, key=lambda b: abs(math.log(b / target))))


def build_model(depth, seq_len, vocab, opts, device):
    return _build(config_for_depth(depth, seq_len=seq_len, vocab=vocab), device)


def describe(model):
    return {**model.param_counts(), "d_model": model.config.n_embd, "n_layer": model.config.n_layer}


def plan(model, tokens, opts):
    N = model.param_counts()["N"]
    d = model.config.n_embd
    B = int(_f(opts, "batch_tokens")) or pow2_batch(tokens, _f(opts, "batch_mult"))
    lr_mult = _f(opts, "lr_mult")
    if lr_mult is None:
        lr_mult = 1.15 * (N / N_REF) ** -0.2
    lr_mult *= _f(opts, "lr_scale")
    s = math.sqrt(B / B_REF)
    dscale = (d / 768) ** -0.5
    return {"batch_tokens": B, "lr_mult": lr_mult, "matrix_lr": MATRIX_LR * s * lr_mult,
            "tied_lr": TIED_LR * dscale * s * lr_mult * _f(opts, "tied_lr_mult"), "scalar_lr": SCALAR_LR * s * lr_mult,
            "tau": TAU_REF * _f(opts, "tau_mult")}


def make_optimizer(model, plan, total_steps, opts):
    matrix_lr, tied_lr, scalar_lr = plan["matrix_lr"], plan["tied_lr"], plan["scalar_lr"]
    muon_wd = 1.0 / (plan["tau"] * matrix_lr * total_steps)
    matrix = [p for p in model.transformer.h.parameters() if p.ndim == 2]
    assert len(matrix) == len(list(model.transformer.h.parameters()))
    groups = [
        dict(kind="adamw", params=[model.lm_head.weight], lr=tied_lr, betas=(0.8, 0.96), eps=1e-10,
             weight_decay=_f(opts, "tied_wd")),
        dict(kind="adamw", params=[model.resid_lambdas], lr=scalar_lr * 0.01, betas=(0.8, 0.95), eps=1e-10,
             weight_decay=0.05),
        dict(kind="adamw", params=[model.x0_lambdas], lr=scalar_lr, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),
    ]
    for shape in sorted({p.shape for p in matrix}):
        groups.append(dict(kind="muon", params=[p for p in matrix if p.shape == shape], lr=matrix_lr,
                           momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=muon_wd))
    assert sum(len(g["params"]) for g in groups) == len(list(model.parameters()))
    optimizer = MuonAdamW(groups)
    for g in optimizer.param_groups:
        g["initial_lr"] = g["lr"]
        g["initial_wd"] = g.get("weight_decay", 0.0)

    warm_steps = max(1, round(_f(opts, "warmup_frac") * total_steps))
    mom_steps = max(1, round(_f(opts, "momentum_warmup_frac") * total_steps))
    final = _f(opts, "final_lr_frac")

    def lr_mult(step):
        frac = step / total_steps
        warm = min(1.0, (step + 1) / warm_steps)
        return warm * (final + (1 - final) * max(0.0, 1.0 - frac))

    def muon_momentum(step):
        if step < mom_steps:
            return 0.85 + (0.97 - 0.85) * step / mom_steps
        return 0.97 + (0.90 - 0.97) * min(1.0, step / total_steps)

    def wd_mult(step):
        return 0.5 * (1 + math.cos(math.pi * min(step / total_steps, 1.0)))

    def schedule(step):
        lrm = lr_mult(step)
        for g in optimizer.param_groups:
            g["lr"] = g["initial_lr"] * lrm
            if g.get("kind") == "muon":
                g["momentum"] = muon_momentum(step)
                g["weight_decay"] = g["initial_wd"] * wd_mult(step)

    knobs = {}
    for i, g in enumerate(optimizer.param_groups):
        kind = g.get("kind", "adamw")
        shape = "x".join(str(v) for v in g["params"][0].shape)
        knobs[f"g{i}_{kind}_{shape}.lr"] = (lambda st, g=g: g["initial_lr"] * lr_mult(st))
        if kind == "muon":
            knobs[f"g{i}_{kind}_{shape}.wd"] = (lambda st, g=g: g["initial_wd"] * wd_mult(st))
            knobs[f"g{i}_{kind}_{shape}.momentum"] = muon_momentum
        else:
            knobs[f"g{i}_{kind}_{shape}.wd"] = (lambda st, g=g: g["initial_wd"])
    return optimizer, schedule, knobs
