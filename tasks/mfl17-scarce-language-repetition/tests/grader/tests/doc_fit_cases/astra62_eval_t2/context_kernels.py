"""Vocabulary reductions and probability sums, tiled to bound inference memory."""
import torch
import triton
import triton.language as tl
from context_readout import TEMPERATURE_INVERSES


@triton.jit
def _sum_exp(zptr, out, vocab: tl.constexpr, bins: tl.constexpr, betas: tl.constexpr, block: tl.constexpr):
    row, part = tl.program_id(0), tl.program_id(1)
    v = part*block + tl.arange(0, block)
    z = tl.load(zptr + row.to(tl.int64)*vocab + v, mask=v < vocab, other=-float('inf'))
    for k in tl.static_range(len(betas)):
        total = tl.sum(tl.exp(betas[k]*z), axis=0)
        tl.store(out + (row*bins+part)*len(betas) + k, total)


@triton.jit
def _combine(zptr, coeff, out, vocab: tl.constexpr, betas: tl.constexpr, block: tl.constexpr):
    row, part = tl.program_id(0), tl.program_id(1)
    v = part*block + tl.arange(0, block)
    loc = row.to(tl.int64)*vocab + v
    z = tl.load(zptr + loc, mask=v < vocab, other=0.0)
    prob = tl.full((block,), 0.0, tl.float32)
    for k in tl.static_range(len(betas)):
        c = tl.load(coeff + row*len(betas) + k)
        prob += tl.exp(betas[k]*z + c)
    tl.store(out + loc, prob, mask=v < vocab)


def normalizers(logits):
    b, t, v = logits.shape
    block = 1024
    bins = triton.cdiv(v, block)
    sums = logits.new_empty((b*t, bins, len(TEMPERATURE_INVERSES)))
    _sum_exp[(b*t, bins)](logits.contiguous(), sums, v, bins, TEMPERATURE_INVERSES, block)
    return sums.sum(dim=1).log_().view(b, t, -1)


def decoder_probs(logits, log_coeff):
    b, t, v = logits.shape
    block = 1024
    result = torch.empty_like(logits, memory_format=torch.contiguous_format)
    _combine[(b*t, triton.cdiv(v, block))](logits.contiguous(), log_coeff.contiguous(), result,
                                            v, TEMPERATURE_INVERSES, block)
    return result


@triton.jit
def _add_cache(prob, cache, order, starts, counts, symbols, mass, length, groups,
               vocab: tl.constexpr, rows: tl.constexpr, chunk: tl.constexpr):
    group, q_block, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    entry = batch*groups + group
    count = tl.load(counts+entry)
    if count > 0:
        start = tl.load(starts+entry)
        v = tl.load(symbols+entry)
        q = q_block*rows + tl.arange(0,rows)
        lane = tl.arange(0,chunk)
        total = tl.full((rows,),0.0,tl.float32)
        for i in tl.range(0,count,chunk):
            valid = (i+lane)<count
            j = tl.load(order+batch*length+start+i+lane,mask=valid,other=0)
            loc = (batch.to(tl.int64)*length+q[:,None])*length + j[None,:]
            value = tl.load(cache+loc,mask=(q[:,None]<length) & valid[None,:] & (j[None,:]<q[:,None]),other=0.0)
            total += tl.sum(value,axis=1)
        out = (batch.to(tl.int64)*length+q)*vocab+v
        weight = tl.load(mass+batch*length+q,mask=q<length,other=0.0)
        original = tl.load(prob+out,mask=q<length,other=0.0)
        tl.store(prob+out,original+weight*total,mask=q<length)


def add_cache(prob,cache,successors,weight):
    """Sum each token's past successors in a fixed order, with one writer per logit."""
    batch,length,vocab=prob.shape
    order=successors.argsort(dim=1,stable=True)
    labels=successors.gather(1,order)
    first=torch.ones_like(labels,dtype=torch.bool)
    first[:,1:]=labels[:,1:]!=labels[:,:-1]
    group=first.cumsum(1)-1
    group_count=int(group[:,-1].max().item())+1
    counts=torch.zeros((batch,group_count),device=prob.device,dtype=torch.int32)
    counts.scatter_add_(1,group,torch.ones_like(group,dtype=torch.int32))
    starts=counts.cumsum(1,dtype=torch.int32)-counts
    symbols=labels.gather(1,starts.clamp_max(length-1).long())
    _add_cache[(group_count,triton.cdiv(length,64),batch)](prob,cache.contiguous(),order,starts,counts,symbols,
                                                           weight.contiguous(),length,group_count,vocab,64,16)
    return prob
