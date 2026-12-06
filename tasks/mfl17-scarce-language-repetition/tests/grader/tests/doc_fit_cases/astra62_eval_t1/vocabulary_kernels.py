"""Parallel prefix counts and expected counts for vocabulary correction."""
import torch
import triton
import triton.language as tl


@triton.jit
def _totals(P, IDS, E, N, T, V: tl.constexpr, K,
            BT: tl.constexpr, BV: tl.constexpr):
    v = tl.program_id(0)*BV + tl.arange(0, BV)
    k, b = tl.program_id(1), tl.program_id(2)
    t = k*BT + tl.arange(0, BT)
    row = b*T+t
    p = tl.load(P + row[:, None].to(tl.int64)*V + v[None, :],
                (t[:, None]<T) & (v[None, :]<V), 0.)
    y = tl.load(IDS + row + 1, t+1<T, -1)
    addr = (b*K+k).to(tl.int64)*V + v
    tl.store(E+addr, tl.sum(p, 0), v<V)
    tl.store(N+addr, tl.sum((y[:, None]==v[None, :]).to(tl.int32), 0), v<V)


@triton.jit
def _odds(P, IDS, E, N, F, G, Z, T, V: tl.constexpr, K,
          C: tl.constexpr, A: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr):
    j, k, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    v = j*BV + tl.arange(0, BV)
    t = k*BT + tl.arange(0, BT)
    row = b*T+t
    mask = (t[:, None]<T) & (v[None, :]<V)
    addr = row[:, None].to(tl.int64)*V + v[None, :]
    p = tl.load(P+addr, mask, 0.)
    y = tl.load(IDS+row+1, t+1<T, -1)
    seen = (y[:, None]==v[None, :]).to(tl.int32)
    prefix = (b*K+k-1).to(tl.int64)*V+v
    initial_e = tl.load(E+prefix, (k>0)&(v<V), 0.)
    initial_n = tl.load(N+prefix, (k>0)&(v<V), 0)
    expected = initial_e[None, :] + (tl.cumsum(p, 0)-p)
    count = initial_n[None, :] + (tl.cumsum(seen, 0)-seen)
    f = tl.minimum(8., tl.maximum(.15, (count+A)/(expected+A))).to(tl.float16)
    g = tl.minimum(8., tl.maximum(.15, (count+D)/(expected+D))).to(tl.float16)
    tl.store(F+addr, f, mask)
    tl.store(G+addr, g, mask)
    zaddr = (row*C+j)*2
    tl.store(Z+zaddr, tl.sum(p*f.to(tl.float32), 1), t<T)
    tl.store(Z+zaddr+1, tl.sum(p*g.to(tl.float32), 1), t<T)


@triton.jit
def _output(P, F, G, COEFF, OUT, V: tl.constexpr, BV: tl.constexpr):
    row, j = tl.program_id(0), tl.program_id(1)
    v = j*BV+tl.arange(0, BV)
    addr = row.to(tl.int64)*V+v
    p = tl.load(P+addr, v<V, 0.)
    f = tl.load(F+addr, v<V, 0.).to(tl.float32)
    g = tl.load(G+addr, v<V, 0.).to(tl.float32)
    a = tl.load(COEFF+3*row)
    b = tl.load(COEFF+3*row+1)
    c = tl.load(COEFF+3*row+2)
    lp = tl.log(tl.maximum(1.e-33, p*(a+b*f+c*g)))
    tl.store(OUT+addr, lp, v<V)


def correct(p, ids, prior, smooth):
    batch, time, vocab = p.shape
    bt, bv = 16, 256
    k, c = triton.cdiv(time, bt), triton.cdiv(vocab, bv)
    chunks = (batch, k, vocab)
    e = p.new_empty(chunks)
    n = torch.empty(chunks, device=p.device, dtype=torch.int32)
    _totals[(c,k,batch)](p, ids, e, n, time, vocab, k, bt, bv, num_warps=4)
    if k > 1:
        e = torch.cumsum(e, 1)
        n = torch.cumsum(n, 1, dtype=torch.int32)
    f = torch.empty_like(p, dtype=torch.float16)
    g = torch.empty_like(f)
    partial_z = p.new_empty((batch, time, c, 2))
    _odds[(c,k,batch)](p, ids, e, n, f, g, partial_z, time, vocab, k, c, *smooth, bt, bv, num_warps=4)
    del e, n
    z = partial_z.sum(2)
    del partial_z
    y = torch.cat([ids[:, 1:], ids[:, -1:]], 1).unsqueeze(-1)
    realized = torch.cat([f.gather(-1, y), g.gather(-1, y)], -1).float()
    evidence = (realized/z).log()
    prefix = torch.cat([torch.zeros_like(evidence[:, :1]), evidence[:, :-1].cumsum(1)], 1)
    w = (torch.cat([torch.zeros_like(prefix[:, :, :1]), prefix], -1) + p.new_tensor(prior).log()).softmax(-1)
    coeff = torch.cat([w[:, :, :1], w[:, :, 1:]/z], -1).contiguous()
    out = torch.empty_like(p)
    _output[(batch*time,triton.cdiv(vocab,2048))](p, f, g, coeff, out, vocab, 2048, num_warps=4)
    return out
