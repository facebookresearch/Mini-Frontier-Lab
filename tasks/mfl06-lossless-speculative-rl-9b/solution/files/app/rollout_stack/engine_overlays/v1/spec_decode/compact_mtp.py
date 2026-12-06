# SPDX-License-Identifier: Apache-2.0
"""Block verification of a sampled MTP proposal path.

For prefix h with proposal mass Q(h), B(h) is the mass of paths that
match h. The root has unit mass and B(hy) = min(Q(hy), B(h) p(y | h)).
The GPU stores beta = B/Q at each depth of the realized path. Conditional
on failing to match any child, keep the parent with probability
sum((beta*p-q)_+) / sum((q-beta*p)_+). Draw the next token from the
positive residual at that parent. At a matched leaf, draw from p.

Reported probabilities use the same full-vocabulary FP32 log_softmax as
vLLM. A two-stage categorical sampler draws the correction or bonus token.
"""
import torch

from triton.language.extra.cuda import libdevice
from vllm.triton_utils import tl, triton
from vllm.v1.spec_decode.stock_norm import norm, _rows
from vllm.v1.outputs import LogprobsTensors, SamplerOutput
from vllm.v1.sample.logits_processor.builtin import (
    LogitBiasLogitsProcessor,
    MinPLogitsProcessor,
    MinTokensLogitsProcessor,
)


class CompactProposals:
    """Q[d, r, :] is the distribution that actually proposed token (r, d)."""

    def __init__(self, vocab_ids, full_vocab_size, max_batch, depth):
        self.vocab_ids, self.short_order = vocab_ids.sort()
        # Sorting only builds the index; the probability table stays in the
        # original learned vocabulary order.
        limits=torch.arange(0,triton.cdiv(full_vocab_size,2048)+1,device=vocab_ids.device)*2048
        self.vocab_limits=torch.searchsorted(self.vocab_ids,limits).int()
        self.inverse_vocab = vocab_ids.new_full((full_vocab_size,), -1)
        self.inverse_vocab[vocab_ids] = torch.arange(len(vocab_ids), device=vocab_ids.device)
        self.support_mask = self.inverse_vocab >= 0
        self.probs = torch.empty(
            (depth, max_batch, len(vocab_ids)), dtype=torch.float32, device=vocab_ids.device
        )
        self.identity = torch.arange(max_batch, dtype=torch.int32, device=vocab_ids.device)
        self.tokens = None

    def begin(self, metadata, req_ids):
        self.drawn_depth=self.probs.shape[0]
        self.tokens = None
        self.stochastic = metadata.all_random and not metadata.generators
        self.req_ids = tuple(req_ids)

    def verify(self, runner, spec, logits):
        self.echo_source=None
        batch = runner.input_batch
        sampling = batch.sampling_metadata
        if (
            not self.stochastic
            or spec.max_spec_len > self.drawn_depth
            or self.tokens is None
            or self.tokens is not runner._draft_token_ids
            or sampling.max_num_logprobs not in (None, 0)
            or runner.sampler.logprobs_mode not in ("raw_logprobs", "processed_logprobs")
            or sampling.top_k is not None
            or sampling.top_p is not None
            or not sampling.all_random
            or sampling.generators
            or not sampling.no_penalties
            or sampling.bad_words_token_ids
            or sampling.allowed_token_ids_mask is not None
            or not (batch.temperature_cpu[: batch.num_reqs] == 1.0).all()
        ):
            return None
        for proc in sampling.logitsprocs.all:
            if type(proc) is MinPLogitsProcessor and not proc.min_p_count:
                continue
            if type(proc) is LogitBiasLogitsProcessor and not proc.biases:
                continue
            if type(proc) is MinTokensLogitsProcessor and not proc.min_toks:
                continue
            return None

        req_ids = tuple(batch.req_ids)
        if runner.use_async_scheduling:
            # The runner also uses this mapping to gather the proposed IDs.
            previous = batch.prev_req_id_to_index or {}
        else:
            previous = {key: i for i, key in enumerate(self.req_ids)}
        if req_ids == self.req_ids and all(
            previous.get(key) == i for i, key in enumerate(req_ids)
        ):
            source = self.identity
        else:
            rows = [previous.get(key, -1) for key in req_ids]
            if any(
                n and (r < 0 or r >= len(self.req_ids) or self.req_ids[r] != key)
                for key, r, n in zip(req_ids, rows, spec.num_draft_tokens)
            ):
                return None
            source = torch.tensor(rows, dtype=torch.int32, device="cpu").to(
                logits.device, non_blocking=True
            )
        self.echo_source=source
        index=(self.vocab_ids,self.short_order,self.vocab_limits,self.support_mask)
        if (not runner.model_config.enforce_eager and not runner.speculative_config.enforce_eager
                and spec.max_spec_len>0 and min(spec.num_draft_tokens)==spec.max_spec_len
                and logits.is_contiguous() and logits.shape==(batch.num_reqs*(spec.max_spec_len+1),248320)
                and logits.dtype in (torch.bfloat16,torch.float32) and logits.data_ptr()%16==0
                and spec.draft_token_ids.is_contiguous() and spec.cu_num_draft_tokens.is_contiguous()):
            from .verify_graph import VerifyGraphs
            if not hasattr(self,'_graphs'):self._graphs=VerifyGraphs(self)
            result=self._graphs.run(logits,spec,source,sampling.max_num_logprobs is not None,
                                    runner._publish_verified_lengths,index)
            if result is not None:return result
        return verify_drafts(
            logits, spec, self.probs, self.inverse_vocab, source,
            sampling.max_num_logprobs is not None,
            runner._publish_verified_lengths,
            index,
        )


@triton.jit
def _lp(x, mx, z, line, token, valid, vocab: tl.constexpr, RAW: tl.constexpr):
    if RAW:x=_rows(x)
    a = tl.load(x + line.to(tl.int64) * vocab + token, valid, other=-float("inf")).to(tl.float32)
    if RAW:
        # A padded node need not have a corresponding logits row. Callers
        # pass a safe row index independently of the vocabulary tile mask.
        a = (a - tl.load(mx + line)) - tl.load(z + line * 3).to(tl.float32)
    return a


@triton.jit
def _p(x, mx, z, line, token, valid, vocab: tl.constexpr, RAW: tl.constexpr):
    if RAW:
        x=_rows(x)
        a=tl.load(x+line.to(tl.int64)*vocab+token,valid,other=-float("inf")).to(tl.float32)
        weight=tl.div_rn(libdevice.exp(a-tl.load(mx+line)),tl.load(z+line*3+1).to(tl.float32))
        return weight.to(tl.float64)/tl.load(z+line*3+2)
    else:
        return tl.load(mx+line.to(tl.int64)*vocab+token,valid,other=0.).to(tl.float64)


@triton.jit
def _prefix_mass(logp, mx, z, q, inverse, draft, cu, source, beta,
                 vocab: tl.constexpr, shortlist: tl.constexpr,
                 stride_step: tl.constexpr, width: tl.constexpr, RAW: tl.constexpr):
    row = tl.program_id(0)
    start = 0 if row == 0 else tl.load(cu + row - 1)
    n = tl.load(cu + row) - start
    q_row = tl.load(source + row)
    mass = 1.
    tl.store(beta + row * width, mass)
    for d in tl.static_range(width - 1):
        valid = d < n
        token = tl.load(draft + start + d, valid, other=0)
        valid = valid & (token >= 0) & (token < vocab)
        local_id = tl.load(inverse + token, valid, other=-1)
        line = tl.where(valid, start + row + d, 0)
        p = _p(logp, mx, z, line, token, valid, vocab, RAW)
        proposal = tl.load(q + d * stride_step + q_row * shortlist + local_id,
                           valid & (local_id >= 0), other=1.).to(tl.float64)
        mass = tl.where(valid & (local_id >= 0), tl.minimum(1., mass * p / proposal), 0.)
        tl.store(beta + row * width + d + 1, mass)


@triton.jit
def _residual_mass(logp, mx, z, q, inverse, cu, source, beta, uniform, pos, neg,
                   vocab: tl.constexpr, shortlist: tl.constexpr,
                   stride_step: tl.constexpr, width: tl.constexpr,
                   tiles: tl.constexpr, BLOCK: tl.constexpr, RAW: tl.constexpr):
    node, tile = tl.program_id(0), tl.program_id(1)
    row, d = node // width, node % width
    start = 0 if row == 0 else tl.load(cu + row - 1)
    n = tl.load(cu + row) - start
    mass = tl.load(beta + node)
    u = tl.load(uniform + node)
    # The conditional probability is at most the prefix mass. Unit-mass
    # prefixes and leaves also have a known decision without a vocabulary scan.
    if d < n and mass < 1. and u < mass:
        v = tile * BLOCK + tl.arange(0, BLOCK)
        p = _p(logp, mx, z, start+row+d, v, v<vocab, vocab, RAW)
        local = tl.load(inverse + v, v < vocab, other=-1)
        q_row = tl.load(source + row)
        proposal = tl.load(q + d * stride_step + q_row * shortlist + local,
                           local >= 0, other=0.).to(tl.float64)
        difference = mass * p - proposal
        tl.store(pos + node * tiles + tile, tl.sum(tl.maximum(difference, 0.)))
        tl.store(neg + node * tiles + tile, tl.sum(tl.maximum(-difference, 0.)))


@triton.jit
def _short_overlap(x,mx,z,q,ids,order,cu,source,beta,uniform,pos,neg,
                   vocab:tl.constexpr,short:tl.constexpr,stride:tl.constexpr,
                   width:tl.constexpr,tiles:tl.constexpr,BLOCK:tl.constexpr,RAW:tl.constexpr):
    node,tile=tl.program_id(0),tl.program_id(1)
    row,d=node//width,node%width
    start=0 if row==0 else tl.load(cu+row-1)
    n=tl.load(cu+row)-start
    mass=tl.load(beta+node)
    if d<n and mass<1. and tl.load(uniform+node)<mass:
        j=tile*BLOCK+tl.arange(0,BLOCK)
        v=tl.load(ids+j,j<short,other=0)
        idx=tl.load(order+j,j<short,other=0)
        qr=tl.load(source+row)
        proposal=tl.load(q+d*stride+qr*short+idx,j<short,other=0.).to(tl.float64)
        p=_p(x,mx,z,start+row+d,v,j<short,vocab,RAW)
        difference=mass*p-proposal
        tl.store(pos+node*tiles+tile,tl.sum(tl.maximum(difference,0.),0))
        tl.store(neg+node*tiles+tile,tl.sum(tl.maximum(-difference,0.),0))


@triton.jit
def _short_keep(cu,beta,uniform,pos,neg,outrows,alpha,width:tl.constexpr,tiles:tl.constexpr,BLOCK:tl.constexpr):
    row,d=tl.program_id(0),tl.program_id(1)
    start=0 if row==0 else tl.load(cu+row-1)
    n=tl.load(cu+row)-start
    node=row*width+d;mass=tl.load(beta+node);prob=mass
    if d<n and mass<1. and tl.load(uniform+node)<mass:
        j=tl.arange(0,BLOCK)
        # Sum nonnegative numbers for both residuals, including when q and
        # p are nearly identical. All out-of-shortlist mass belongs to p.
        residual=mass*tl.load(outrows+start+row+d)+tl.sum(tl.load(pos+node*tiles+j,j<tiles,other=0.),0)
        unmatched=tl.sum(tl.load(neg+node*tiles+j,j<tiles,other=0.),0)
        prob=tl.where(unmatched>0.,tl.minimum(1.,residual/unmatched),mass)
    tl.store(alpha+node,prob)


@triton.jit
def _indexed_bucket(x,mx,z,full_parts,outside,q,ids,order,limits,cu,source,stops,beta,parts,ptotal,
                    width:tl.constexpr,vocab:tl.constexpr,short:tl.constexpr,stride:tl.constexpr,
                    tiles:tl.constexpr,BLOCK:tl.constexpr):
    row,tile=tl.program_id(0),tl.program_id(1)
    start=0 if row==0 else tl.load(cu+row-1)
    n=tl.load(cu+row)-start
    d=tl.load(stops+row);line=start+row+d
    total=tl.load(full_parts+line*tiles+tile)/tl.load(z+line*3+2)
    weight=total
    if d<n:
        mass=tl.load(beta+row*width+d)
        lo=tl.load(limits+tile);hi=tl.load(limits+tile+1)
        j=lo+tl.arange(0,BLOCK)
        # This target tile has at most BLOCK distinct shortlist entries.
        v=tl.load(ids+j,j<hi,other=0);idx=tl.load(order+j,j<hi,other=0)
        qr=tl.load(source+row)
        proposal=tl.load(q+d*stride+qr*short+idx,j<hi,other=0.).to(tl.float64)
        p=_p(x,mx,z,line,v,j<hi,vocab,True)
        outer=tl.load(outside+line*tiles+tile)/tl.load(z+line*3+2)
        weight=mass*outer+tl.sum(tl.maximum(mass*p-proposal,0.),0)
    tl.store(parts+row*tiles+tile,weight)
    tl.store(ptotal+row*tiles+tile,total)


@triton.jit
def _keep_probability(cu, beta, uniform, pos, neg, alpha,
                      width: tl.constexpr, tiles: tl.constexpr, BLOCK: tl.constexpr):
    row, d = tl.program_id(0), tl.program_id(1)
    start = 0 if row == 0 else tl.load(cu + row - 1)
    n = tl.load(cu + row) - start
    node = row * width + d
    mass = tl.load(beta + node)
    u = tl.load(uniform + node)
    prob = mass
    if d < n and mass < 1. and u < mass:
        i = tl.arange(0, BLOCK)
        residual = tl.sum(tl.load(pos + node * tiles + i, i < tiles, other=0.))
        unmatched = tl.sum(tl.load(neg + node * tiles + i, i < tiles, other=0.))
        prob = tl.where(unmatched > 0., tl.minimum(1., residual / unmatched), mass)
    tl.store(alpha + node, prob)


@triton.jit
def _select_prefix(draft, cu, alpha, uniform, output, stops,
                   width: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    start = 0 if row == 0 else tl.load(cu + row - 1)
    n = tl.load(cu + row) - start
    offset = tl.arange(0, BLOCK)
    valid = offset <= n
    prob = tl.load(alpha + row * width + offset, valid, other=0.)
    u = tl.load(uniform + row * width + offset, valid, other=1.)
    stop = tl.max(tl.where(valid & (u < prob), offset, 0), 0)
    tl.store(stops + row, stop)
    token = tl.load(draft + start + offset, offset < stop, other=-1)
    tl.store(output + row * width + offset, token, offset < width)


@triton.jit
def _weights(logp,mx,z,q,inverse,cu,source,stops,beta,row,tile,
             width:tl.constexpr,vocab:tl.constexpr,short:tl.constexpr,stride:tl.constexpr,
             BLOCK:tl.constexpr, RAW:tl.constexpr):
    start=0 if row==0 else tl.load(cu+row-1)
    n=tl.load(cu+row)-start
    d=tl.load(stops+row)
    v=tile*BLOCK+tl.arange(0,BLOCK)
    p=_p(logp,mx,z,start+row+d,v,v<vocab,vocab,RAW)
    if d<n:
        local=tl.load(inverse+v,v<vocab,other=-1)
        qr=tl.load(source+row)
        prob=tl.load(q+d*stride+qr*short+local,local>=0,other=0.)
        coeff=tl.load(beta+row*width+d)
        res=tl.maximum(coeff*p-prob,0.)
    else:
        res=p
    return p,res


@triton.jit
def _bucket(logp,mx,z,q,inverse,cu,source,stops,beta,parts,ptotal,
            width:tl.constexpr,vocab:tl.constexpr,short:tl.constexpr,stride:tl.constexpr,
            tiles:tl.constexpr,BLOCK:tl.constexpr, RAW:tl.constexpr):
    row=tl.program_id(0); tile=tl.program_id(1)
    p,w=_weights(logp,mx,z,q,inverse,cu,source,stops,beta,row,tile,width,vocab,short,stride,BLOCK,RAW)
    tl.store(parts+row*tiles+tile,tl.sum(w,0))
    tl.store(ptotal+row*tiles+tile,tl.sum(p,0))


@triton.jit
def _choose_tile(parts,ptotal,draw,chosen,fallback,tiles:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0)
    i=tl.arange(0,BLOCK)
    w=tl.load(parts+row*tiles+i,i<tiles,other=0.)
    empty=tl.max(w,0)<=0.
    if empty:
        w=tl.load(ptotal+row*tiles+i,i<tiles,other=0.)
    scan=tl.cumsum(w,0)
    total=tl.max(scan,0)
    target=tl.load(draw+row)*total
    # A possible rounded-up endpoint maps to the last bucket with mass.
    last=tl.max(tl.where(w>0.,i,0),0)
    idx=tl.minimum(tl.sum(((scan<=target)&(i<tiles)).to(tl.int32),0),last)
    tl.store(chosen+row,idx)
    tl.store(fallback+row,empty)


@triton.jit
def _choose_token(logp,mx,z,q,inverse,cu,source,stops,beta,chosen,fallback,draw,output,
                  width:tl.constexpr,vocab:tl.constexpr,short:tl.constexpr,stride:tl.constexpr,
                  BLOCK:tl.constexpr, RAW:tl.constexpr):
    row=tl.program_id(0); tile=tl.load(chosen+row)
    p,w=_weights(logp,mx,z,q,inverse,cu,source,stops,beta,row,tile,width,vocab,short,stride,BLOCK,RAW)
    w=tl.where(tl.load(fallback+row),p,w)
    ps=tl.cumsum(w,0)
    at=tl.load(draw+row)*tl.max(ps,0)
    last=tl.max(tl.where(w>0.,tl.arange(0,BLOCK),0),0)
    tok=tile*BLOCK+tl.minimum(tl.sum((ps<=at).to(tl.int32),0),last)
    tl.store(output+row*width+tl.load(stops+row),tok)


@triton.jit
def _token_logprobs(logp, mx, z, maxima, cu, output, out_lp, ranks, width: tl.constexpr,
                    vocab: tl.constexpr, tiles: tl.constexpr, BLOCK: tl.constexpr, RAW: tl.constexpr):
    i, tile = tl.program_id(0), tl.program_id(1)
    row, d = i // width, i % width
    token = tl.load(output + i)
    if token >= 0:
        start = 0 if row == 0 else tl.load(cu + row - 1)
        line = start + row + d
        lp = _lp(logp, mx, z, line, token, True, vocab, RAW)
        v = tile * BLOCK + tl.arange(0, BLOCK)
        scan=True
        if RAW:
            upper=(tl.load(maxima+line*tiles+tile)-tl.load(mx+line))-tl.load(z+line*3).to(tl.float32)
            scan=upper>=lp
        count=0
        if scan:
            lps = _lp(logp, mx, z, line, v, v<vocab, vocab, RAW)
            count = tl.sum(((v < vocab) & (lps >= lp)).to(tl.int32), 0)
    else:
        lp = 0.
        count = 0
    if tile == 0:
        tl.store(out_lp + i, lp)
    tl.store(ranks + i * tiles + tile, count)


def verify_phases(logits, spec, q, inverse, source, return_logprobs, shortlist_index=None, bound_shape=None):
    """Yield accepted lengths, then complete the residual draw and scores."""
    b = len(spec.num_draft_tokens)
    width = spec.max_spec_len + 1
    vocab = logits.shape[1] if bound_shape is None else bound_shape[1]
    dev = logits.device
    raw = bound_shape is not None or (vocab == 248320 and logits.is_contiguous() and
           logits.dtype in (torch.bfloat16, torch.float32) and logits.data_ptr() % 16 == 0)
    if raw:
        mask=shortlist_index[3] if shortlist_index is not None else inverse>=0
        mx, z, maxima, full_parts, outside, outrows = norm(logits,mask,shape=bound_shape)
        logp = logits
    else:
        logp = torch.log_softmax(logits, -1, dtype=torch.float32)
        mx = torch.softmax(logits, -1, dtype=torch.float32).double()
        mx = mx / mx.sum(dim=-1,keepdim=True)
        if shortlist_index is not None:outrows=mx[:,~shortlist_index[3]].sum(-1)
        maxima = full_parts = z = logp  # unused in the already-normalized specialization
    output = torch.empty((b, width), dtype=torch.int32, device=dev)
    stops = torch.empty((b,), dtype=torch.int32, device=dev)
    cu = spec.cu_num_draft_tokens
    beta = torch.empty((b, width), dtype=torch.float64, device=dev)
    alpha = torch.empty_like(beta)
    u = torch.rand_like(alpha)
    _prefix_mass[(b,)](logp, mx, z, q, inverse, spec.draft_token_ids, cu, source, beta,
                       vocab, q.shape[2], q.stride(0), width, raw)
    block = 2048 if raw else 1024
    tiles = triton.cdiv(vocab, block)
    if shortlist_index is not None:
        ids,order,limits,_=shortlist_index
        nt=triton.cdiv(q.shape[2],256)
        pos=torch.empty((b,width,nt),dtype=torch.float64,device=dev);neg=torch.empty_like(pos)
        _short_overlap[(b*width,nt)](logp,mx,z,q,ids,order,cu,source,beta,u,pos,neg,
            vocab,q.shape[2],q.stride(0),width,nt,256,raw)
        _short_keep[(b,width)](cu,beta,u,pos,neg,outrows,alpha,width,nt,triton.next_power_of_2(nt))
    else:
        pos = torch.empty((b, width, tiles), dtype=torch.float64, device=dev)
        neg = torch.empty_like(pos)
        _residual_mass[(b * width, tiles)](
            logp, mx, z, q, inverse, cu, source, beta, u, pos, neg, vocab, q.shape[2],
            q.stride(0), width, tiles, block, raw
        )
        _keep_probability[(b, width)](
            cu, beta, u, pos, neg, alpha, width, tiles, triton.next_power_of_2(tiles)
        )
    _select_prefix[(b,)](spec.draft_token_ids, cu, alpha, u, output, stops,
                         width, triton.next_power_of_2(width))
    yield stops
    # Independent 53-bit uniforms: one for the tile, one for its conditional
    # token. No FP32 exponential race / truncation of rare residual tokens.
    draw = torch.rand((2,b),device=dev,dtype=torch.float64)
    parts=torch.empty((b,tiles),device=dev,dtype=torch.float64)
    ptotal=torch.empty_like(parts)
    chosen=torch.empty((b,),device=dev,dtype=torch.int32)
    fallback=torch.empty((b,),device=dev,dtype=torch.bool)
    if raw and shortlist_index is not None:
        _indexed_bucket[(b,tiles)](logp,mx,z,full_parts,outside,q,ids,order,limits,cu,source,stops,beta,
                                    parts,ptotal,width,vocab,q.shape[2],q.stride(0),tiles,block)
    else:
        _bucket[(b,tiles)](logp,mx,z,q,inverse,cu,source,stops,beta,parts,ptotal,width,vocab,q.shape[2],q.stride(0),tiles,block,raw)
    _choose_tile[(b,)](parts,ptotal,draw[0],chosen,fallback,tiles,triton.next_power_of_2(tiles))
    _choose_token[(b,)](logp,mx,z,q,inverse,cu,source,stops,beta,chosen,fallback,draw[1],output,width,vocab,q.shape[2],q.stride(0),block,raw)
    logprobs = None
    if return_logprobs:
        lp = torch.empty((b * width, 1), dtype=torch.float32, device=dev)
        ranks = torch.empty((b * width, tiles), dtype=torch.int32, device=dev)
        _token_logprobs[(b * width, tiles)](logp, mx, z, maxima, cu, output, lp, ranks, width,
                                            vocab, tiles, block, raw)
        logprobs = LogprobsTensors(output.view(-1, 1), lp, ranks.sum(-1))
    yield SamplerOutput(output, logprobs)

def verify_drafts(logits,spec,q,inverse,source,return_logprobs,publish_stops=None,shortlist_index=None):
    phases=verify_phases(logits,spec,q,inverse,source,return_logprobs,shortlist_index)
    stops=next(phases)
    if publish_stops is not None:publish_stops(stops)
    return next(phases)
