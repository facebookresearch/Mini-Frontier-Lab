"""Fused reductions over the vocabulary for the bounded transformer logits."""
import torch
import triton
import triton.language as tl


@triton.jit
def _sums(X, OUT, V: tl.constexpr, CHUNKS: tl.constexpr, INV: tl.constexpr, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    offset = tile*BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + row.to(tl.int64)*V + offset, mask=offset < V, other=-float("inf")).to(tl.float32)
    for k in tl.static_range(len(INV)):
        part = tl.sum(tl.exp(x * INV[k]), 0)
        tl.store(OUT + (row*CHUNKS + tile)*len(INV) + k, part)


@triton.jit
def _mix(X, Z, A, OUT, V: tl.constexpr, INV: tl.constexpr, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    offset = tile*BLOCK + tl.arange(0, BLOCK)
    address = row.to(tl.int64)*V + offset
    x = tl.load(X + address, mask=offset < V, other=0.).to(tl.float32)
    m = tl.full((BLOCK,), 0., tl.float32)
    for k in tl.static_range(len(INV)):
        z = tl.load(Z + row*len(INV) + k)
        a = tl.load(A + row*len(INV) + k)
        m += a * tl.exp(x*INV[k] - z)
    tl.store(OUT + address, m, mask=offset < V)


def log_partitions(x, temperatures):
    b, t, v = x.shape
    block = 2048
    chunks = triton.cdiv(v, block)
    inv = tuple(1./value for value in temperatures)
    partial = torch.empty((b*t, chunks, len(inv)), device=x.device, dtype=torch.float32)
    _sums[(b*t, chunks)](x, partial, v, chunks, inv, block, num_warps=4)
    return partial.sum(1).log_().view(b, t, len(inv))


def softmax_mixture(x, z, a, temperatures):
    b, t, v = x.shape
    block = 2048
    inv = tuple(1./value for value in temperatures)
    out = torch.empty_like(x)
    _mix[(b*t, triton.cdiv(v, block))](x, z.contiguous(), a.contiguous(), out, v, inv, block, num_warps=4)
    return out
