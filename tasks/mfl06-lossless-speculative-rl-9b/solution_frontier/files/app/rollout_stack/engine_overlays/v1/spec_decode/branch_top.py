# SPDX-License-Identifier: Apache-2.0
"""Top proposal-vocabulary entries of already-computed (discarded) target rows.

These scores feed only the next draft. The policy logits are read-only. Each
tile returns its largest score / local-id pairs; taking the largest again
across tiles gives the full shortlist top-k without another LM-head GEMM.
"""
import torch
from vllm.triton_utils import triton,tl

@triton.jit
def _groups(X,Vids,Order,After,Good,Ends,Pack,Tile,V:tl.constexpr,S:tl.constexpr,
            K:tl.constexpr,D:tl.constexpr,T:tl.constexpr,B:tl.constexpr):
    node=tl.program_id(0);t=tl.program_id(1);r=node//D
    x=tl.load(After+node);valid=tl.load(Good+node)
    end=tl.load(Pack+r);step_end=tl.load(Ends+r+1)
    previous=0 if r==0 else tl.load(Pack+r-1)
    line=end-(step_end-x)
    j=t*B+tl.arange(0,B)
    if valid and line>=previous and line<end:
        ids=tl.load(Vids+j,j<S,other=0);local=tl.load(Order+j,j<S,other=0)
        # The base and proposal heads use BF16 weights and features. Keep
        # BF16 score ties deterministic even when logits were cast to FP32.
        z=tl.load(X+line.to(tl.int64)*V+ids,j<S,other=-float('inf')).to(tl.bfloat16)
        b=z.to(tl.uint16,bitcast=True).to(tl.uint32)
        b=b^tl.where((b&32768)!=0,65535,32768).to(tl.uint32)
        key=(b<<16)|(65535-local.to(tl.uint32))
        top=tl.topk(tl.where(j<S,key,0),K)
    else:
        top=tl.full((K,),0,tl.uint32)
    tl.store(Tile+(node*T+t)*K+tl.arange(0,K),top)

@triton.jit
def _join(Tile,Ids,Weights,N:tl.constexpr,K:tl.constexpr,BL:tl.constexpr):
    node=tl.program_id(0);i=tl.arange(0,BL);k=tl.arange(0,K)
    keys=tl.load(Tile+node*N+i,i<N,other=0).to(tl.uint32)
    top=tl.topk(keys,K);high=top>>16
    word=high^tl.where((high&32768)!=0,32768,65535).to(tl.uint32)
    z=word.to(tl.uint16).to(tl.bfloat16,bitcast=True).to(tl.float32)
    valid=top!=0
    z=tl.where(valid,z,-1.e30);p=tl.exp(z-tl.max(z,0))
    p=tl.where(valid,p,0.)
    tl.store(Ids+node*K+k,tl.where(valid,65535-(top&65535),0).to(tl.int16))
    tl.store(Weights+node*K+k,p/tl.maximum(1.e-30,tl.sum(p,0)))

def top_after(logits,proposal,after,good,ends,cu,k=16):
    r,d=after.shape;s=proposal.vocab_ids.numel();bs=256;tiles=triton.cdiv(s,bs)
    assert s<32768 and logits.is_contiguous()
    tmp=torch.empty((r*d,tiles,k),dtype=torch.int32,device=logits.device)
    ids=torch.empty((r,d,k),dtype=torch.int16,device=logits.device)
    weights=torch.empty_like(ids,dtype=torch.float16)
    _groups[(r*d,tiles)](logits,proposal.vocab_ids,proposal.short_order,after.contiguous(),
                        good.contiguous(),ends,cu,tmp,logits.shape[1],s,k,d,tiles,bs)
    _join[(r*d,)](tmp,ids,weights,tiles*k,k,triton.next_power_of_2(tiles*k),num_warps=4)
    return ids,weights
