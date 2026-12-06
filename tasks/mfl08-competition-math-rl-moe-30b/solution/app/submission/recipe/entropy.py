"""Selected-token log probability and full categorical entropy for packed actor updates."""
import torch
import triton
import triton.language as tl


@triton.jit
def _partial(x, peaks, sums, centered_sums, vocab:tl.constexpr, parts:tl.constexpr, block:tl.constexpr):
    row=tl.program_id(0)
    part=tl.program_id(1)
    columns=part*block+tl.arange(0,block)
    active=columns<vocab
    values=tl.load(x+row*vocab+columns,active,other=-float("inf")).to(tl.float32)
    peak=tl.max(values,0)
    centered=tl.where(active,values-peak,0.)
    weights=tl.where(active,tl.exp(centered),0.)
    offset=row*parts+part
    tl.store(peaks+offset,peak)
    tl.store(sums+offset,tl.sum(weights,0))
    tl.store(centered_sums+offset,tl.sum(weights*centered,0))


@triton.jit
def _reduce(x, labels, peaks, sums, centered_sums, log_z, means, logp, entropy,
            vocab:tl.constexpr, parts:tl.constexpr, block:tl.constexpr):
    row=tl.program_id(0)
    p=tl.arange(0,block)
    valid=p<parts
    idx=row*parts+p
    maxima=tl.load(peaks+idx,valid,other=-float("inf"))
    counts=tl.load(sums+idx,valid,other=0.)
    centered=tl.load(centered_sums+idx,valid,other=0.)
    peak=tl.max(maxima,0)
    shift=tl.where(valid,maxima-peak,0.)
    scale=tl.where(valid,tl.exp(shift),0.)
    total=tl.sum(counts*scale,0)
    log_total=tl.log(total)
    mean_delta=tl.sum((centered+shift*counts)*scale,0)/total
    normalizer=peak+log_total
    y=tl.load(labels+row)
    observed=tl.load(x+row*vocab+tl.maximum(y,0),y>=0,other=0.).to(tl.float32)
    tl.store(log_z+row,normalizer)
    tl.store(means+row,peak+mean_delta)
    tl.store(logp+row,tl.where(y>=0,observed-normalizer,0.))
    tl.store(entropy+row,tl.where(y>=0,log_total-mean_delta,0.))


@triton.jit
def _backward(x, labels, log_z, means, dlp, dh, out, vocab:tl.constexpr, block:tl.constexpr):
    row=tl.program_id(0)
    cols=tl.program_id(1)*block+tl.arange(0,block)
    active=cols<vocab
    offset=row*vocab+cols
    z=tl.load(x+offset,active,other=0.).to(tl.float32)
    y=tl.load(labels+row)
    p=tl.exp(z-tl.load(log_z+row))
    grad=tl.load(dlp+row)*((cols==y).to(tl.float32)-p)
    grad+=tl.load(dh+row)*p*(tl.load(means+row)-z)
    tl.store(out+offset,tl.where(y>=0,grad,0.),active)


class TokenStatistics(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels):
        rows,vocab=logits.shape
        block=2048
        parts=triton.cdiv(vocab,block)
        partial=logits.new_empty((3,rows,parts),dtype=torch.float32)
        log_z,means,logp,entropy=logits.new_empty((4,rows),dtype=torch.float32).unbind(0)
        _partial[(rows,parts)](logits,partial[0],partial[1],partial[2],vocab,parts,block)
        _reduce[(rows,)](logits,labels,partial[0],partial[1],partial[2],log_z,means,logp,entropy,
                         vocab,parts,triton.next_power_of_2(parts))
        ctx.save_for_backward(logits,labels,log_z,means)
        return logp,entropy

    @staticmethod
    def backward(ctx,dlp,dh):
        logits,labels,log_z,means=ctx.saved_tensors
        rows,vocab=logits.shape
        grad=torch.empty_like(logits)
        _backward[(rows,triton.cdiv(vocab,2048))](logits,labels,log_z,means,dlp.contiguous(),dh.contiguous(),
                                                  grad,vocab,2048)
        return grad,None
