"""Dense, causal prefix counts over a byte-pair vocabulary."""
import torch
import triton
import triton.language as tl


@triton.jit
def _ratio(prob, ids, out, log_gamma_term, length, vocab: tl.constexpr, prior: tl.constexpr,
           times: tl.constexpr, cols: tl.constexpr):
    batch = tl.program_id(0)
    v = tl.program_id(1) * cols + tl.arange(0, cols)
    expected = tl.full((cols,), 0, tl.float32)
    observed = tl.full((cols,), 0, tl.int32)
    for start in tl.range(0, length, times):
        t = start + tl.arange(0, times)
        pos = (batch.to(tl.int64) * length + t[:, None]) * vocab + v[None, :]
        valid = (t[:, None] < length) & (v[None, :] < vocab)
        p = tl.load(prob + pos, mask=valid, other=0)
        target = tl.load(ids + batch * length + t + 1, mask=t + 1 < length, other=-1)
        hit = (v[None, :] == target[:, None]).to(tl.int32)
        e = expected[None, :] + (tl.cumsum(p, axis=0) - p)
        n = observed[None, :] + (tl.cumsum(hit, axis=0) - hit)
        alternative = (n + prior) / (e + prior)
        # Gamma-Poisson marginal likelihood relative to a rate multiplier of one.
        log_bayes = tl.load(log_gamma_term + n) + e - (n + prior) * tl.log(1.0 + e/prior)
        active = tl.sigmoid(log_bayes - 0.8472978604)
        tl.store(out + pos, 1 + active*(alternative-1), mask=valid)
        expected += tl.sum(p, axis=0)
        observed += tl.sum(hit, axis=0)


@triton.jit
def _normalizers(prob, ratio, out, vocab: tl.constexpr, bins: tl.constexpr, block: tl.constexpr):
    row, part = tl.program_id(0), tl.program_id(1)
    v = part * block + tl.arange(0, block)
    loc = row.to(tl.int64) * vocab + v
    p = tl.load(prob + loc, mask=v < vocab, other=0)
    r = tl.load(ratio + loc, mask=v < vocab, other=1)
    half = tl.sqrt(r)
    dest = out + (row * bins + part) * 3
    tl.store(dest, tl.sum(p * tl.sqrt(half)))
    tl.store(dest + 1, tl.sum(p * half))
    tl.store(dest + 2, tl.sum(p * r))


@triton.jit
def _apply(prob, ratio, coeff, out, vocab: tl.constexpr, block: tl.constexpr):
    row, part = tl.program_id(0), tl.program_id(1)
    v = part * block + tl.arange(0, block)
    loc = row.to(tl.int64) * vocab + v
    p = tl.load(prob + loc, mask=v < vocab, other=0)
    r = tl.load(ratio + loc, mask=v < vocab, other=1)
    half = tl.sqrt(r)
    c = coeff + row * 4
    factor = tl.load(c) + tl.load(c + 1) * tl.sqrt(half) + tl.load(c + 2) * half + tl.load(c + 3) * r
    tl.store(out + loc, tl.log(tl.maximum(p, 1e-38)) + tl.log(factor), mask=v < vocab)


def statistics(prob, ids, concentration):
    b, t, v = prob.shape
    ratio = torch.empty_like(prob)
    import math
    n = torch.arange(t+1, device=ids.device, dtype=torch.float64)
    gamma = (torch.lgamma(n+concentration) - math.lgamma(concentration) - n*math.log(concentration)).float()
    _ratio[(b, triton.cdiv(v, 128))](prob, ids.contiguous(), ratio, gamma, t, v, concentration, 16, 128)
    bins = triton.cdiv(v, 1024)
    parts = prob.new_empty((b*t, bins, 3))
    _normalizers[(b*t, bins)](prob, ratio, parts, v, bins, 1024)
    return ratio, parts.sum(1).reshape(b, t, 3)


def apply(prob, ratio, coeff):
    b, t, v = prob.shape
    out = torch.empty_like(prob)
    _apply[(b*t, triton.cdiv(v, 1024))](prob, ratio, coeff.contiguous(), out, v, 1024)
    return out


@triton.jit
def _blend(base, other, weights, out, vocab: tl.constexpr, block: tl.constexpr):
    row, part = tl.program_id(0), tl.program_id(1)
    col = part*block + tl.arange(0, block)
    loc = row.to(tl.int64)*vocab + col
    a = tl.load(base+loc, mask=col<vocab, other=0.0) + tl.load(weights+row*2)
    b = tl.load(other+loc, mask=col<vocab, other=0.0) + tl.load(weights+row*2+1)
    peak = tl.maximum(a,b)
    merged = peak + tl.log(tl.exp(a-peak) + tl.exp(b-peak))
    tl.store(out+loc,merged,mask=col<vocab)


def blend(base, other, log_weights):
    b,t,v = base.shape
    result = torch.empty_like(base)
    _blend[(b*t,triton.cdiv(v,1024))](base.contiguous(),other.contiguous(),log_weights.contiguous(),result,v,1024)
    return result
