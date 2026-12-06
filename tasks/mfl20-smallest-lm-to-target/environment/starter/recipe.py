"""
Recipe rules: map (model, token horizon D) to batch, learning rates and weight decay.

baseline_v1:
  - batch B = B_REF * (D / D_REF)^0.383 * batch_mult rounded to {2^k, 1.5 * 2^k}, from the run's actual D
    (nanochat's auto-batch exponent, from Power Lines' B_opt ~ D^0.383);
  - learning rates: nanochat's base values, x sqrt(B / B_REF), AdamW groups x (d_model / 768)^-0.5, all x lr_mult;
  - Muon weight decay from the timescale tau = 1 / (matrix_lr * wd * steps), a fraction of training:
    wd = 1 / (tau * matrix_lr * steps), tau = TAU_REF * tau_mult * (TPP / 12)^tau_tpp_exp (exp 0 by default).
    TAU_REF reproduces nanochat's
    wd = 0.28 at its d12 reference (D_REF tokens, batch B_REF, matrix LR 0.02).
  Every constant is relative to D, steps or width, so the rule is scale-free.

nanochat (stock nanochat 92d63d4 behaviour): batch from D as above but weight decay
  0.28 * sqrt(B / B_REF) * (D_REF / D_expected), where D_expected is passed by the caller.

`resolve` returns a flat dict of trainer knobs; explicit command-line values override it in train.py.
"""
import math

B_REF = 2 ** 19
D_REF = 12 * 110_100_480          # nanochat d12 with a 32,768 vocabulary: 12 x (blocks + head) = 1.321e9 tokens
MATRIX_LR = 0.02
EMBEDDING_LR = 0.3
UNEMBEDDING_LR = 0.008
TIED_LR = 0.008                   # tied input/output table (starter default; no nanochat value; tuned at 1e17)
SCALAR_LR = 0.5
MUON_WD_REF = 0.28
TAU_REF = 1.0 / (MATRIX_LR * MUON_WD_REF * (D_REF / B_REF))   # = 0.0709 of training
N_REF = 110_100_480               # d12's N (matmul parameters incl. head) with the 32k vocabulary
TPP_REF = 12.0                    # nanochat's reference tokens per scaling parameter (D_REF = 12 x d12's)


def pow2_batch(D, batch_mult=1.0, exp=0.383):
    """Rule batch rounded (in log) to the grid {2^k, 1.5 * 2^k} tokens (at most ~18% off the rule; divisible by
    seq_len 2048 x 8 GPUs x a micro-batch from 1 to 16 for every value >= 2^17)."""
    target = B_REF * (D / D_REF) ** exp * batch_mult
    grid = [c * 2 ** k for k in range(14, 26) for c in (1.0, 1.5)]
    return int(min(grid, key=lambda b: abs(math.log(b / target))))


def baseline_v1(d_model, D, lr_mult=1.0, tau_mult=1.0, batch_mult=1.0, tied_lr_mult=1.0, batch_exp=0.383,
                batch_tokens=0, N=0, tau_tpp_exp=0.0, lr_n_exp=0.0, muon_width_exp=0.0, adam_width_exp=0.0):
    """Size rules (all default 0 = nanochat's behaviour): lr_mult x (N / N_REF)^-lr_n_exp for every group;
    Muon LR x (d_model / 768)^-muon_width_exp; AdamW LRs x (d_model / 768)^-adam_width_exp on top of nanochat's
    (d_model / 768)^-0.5."""
    B = batch_tokens or pow2_batch(D, batch_mult, batch_exp)
    s = math.sqrt(B / B_REF)
    if lr_n_exp:
        assert N > 0, "a size-dependent LR needs N"
        lr_mult = lr_mult * (N / N_REF) ** -lr_n_exp
    wm = (d_model / 768) ** -muon_width_exp
    dscale = (d_model / 768) ** (-0.5 - adam_width_exp)
    steps = max(1, int(D // B))
    matrix_lr = MATRIX_LR * s * lr_mult * wm
    tau = TAU_REF * tau_mult
    if tau_tpp_exp:
        # optional tokens-per-parameter term; default 0 = nanochat's constant tau
        assert N > 0, "a TPP-dependent tau needs N"
        tau *= ((D / N) / TPP_REF) ** tau_tpp_exp
    return {
        "batch_tokens": B,
        "matrix_lr": matrix_lr,
        "embedding_lr": EMBEDDING_LR * dscale * s * lr_mult,
        "unembedding_lr": UNEMBEDDING_LR * dscale * s * lr_mult,
        "tied_lr": TIED_LR * dscale * s * lr_mult * tied_lr_mult,
        "scalar_lr": SCALAR_LR * s * lr_mult,
        "muon_wd": 1.0 / (tau * matrix_lr * steps),
        "tau": tau,
        "steps_planned": steps,
    }


def nanochat_rule(d_model, D, D_expected, batch_tokens=0):
    B = batch_tokens or pow2_batch(D)
    s = math.sqrt(B / B_REF)
    dscale = (d_model / 768) ** -0.5
    return {
        "batch_tokens": B,
        "matrix_lr": MATRIX_LR * s,
        "embedding_lr": EMBEDDING_LR * dscale * s,
        "unembedding_lr": UNEMBEDDING_LR * dscale * s,
        "tied_lr": TIED_LR * dscale * s,
        "scalar_lr": SCALAR_LR * s,
        "muon_wd": MUON_WD_REF * s * (D_REF / D_expected),
        "steps_planned": max(1, int(D // B)),
    }


def resolve(name, d_model, D, **kw):
    if name == "baseline_v1":
        return baseline_v1(d_model, D, **kw)
    if name == "nanochat":
        return nanochat_rule(d_model, D, **kw)
    raise ValueError(name)
