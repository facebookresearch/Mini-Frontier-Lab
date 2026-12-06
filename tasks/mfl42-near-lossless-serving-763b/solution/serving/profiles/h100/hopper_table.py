"""A read-through cache of immutable host embedding weights on SM90.

A lookup reads a frozen table of tags and BF16 values. Each miss nominates
one row to install. In the immediately following launch a single winner per
slot copies its just-computed native BF16 output into the cache. No thread
can observe another row's data with a new or old tag; reads and replacements
never overlap. Each embedding owns its own cache on its serial lookup stream.
"""
import torch
from vllm.triton_utils import triton, tl

CAPACITY = 1 << 17
MIN_ROWS = 2048

@triton.jit
def _ids(ids, r, count, a, b, st, sh, START:tl.constexpr, L:tl.constexpr, H:tl.constexpr):
    col=START+r%L
    key=tl.load(ids+(r//L).to(tl.int64)*st+col*sh,(r<count)&(col<H),-1)
    live=(r<count)&(col<H)&(key>=a)&(key<b)
    return tl.where(live,key-a,0),live

@triton.jit(do_not_specialize=['count','a','b','st','sh'])
def _read(w,s,ids,out,tag,claim,buf,count,a,b,st,sh, START:tl.constexpr,
          L:tl.constexpr,H:tl.constexpr,D:tl.constexpr,Q:tl.constexpr,
          SIZE:tl.constexpr,R:tl.constexpr):
    c=tl.arange(0,D)
    for base in tl.range(tl.program_id(0)*R,count,tl.num_programs(0)*R):
        r=base+tl.arange(0,R)
        key,live=_ids(ids,r,count,a,b,st,sh,START,L,H)
        slot=key&(SIZE-1)
        prior=tl.load(tag+slot,live,-1)
        cached=live & (prior==key)
        miss=live & ~cached
        address=key.to(tl.int64)[:,None]
        f=tl.load(w+address*D+c[None,:],miss[:,None],0.)
        e=tl.load(s+address*(D//Q)+(c//Q)[None,:],miss[:,None],0)
        scale=(e.to(tl.int32)<<23).to(tl.float32,bitcast=True)
        value=(f.to(tl.float32)*scale).to(tl.bfloat16)
        hit=tl.load(buf+slot[:,None]*D+c[None,:],cached[:,None],0.)
        tl.store(out+r[:,None]*D+c[None,:],tl.where(cached[:,None],hit,value),(r<count)[:,None])
        tl.atomic_xchg(claim+slot,r,mask=miss,sem='relaxed')

@triton.jit(do_not_specialize=['count','a','b','st','sh'])
def _install(ids,out,tag,claim,buf,count,a,b,st,sh, START:tl.constexpr,
             L:tl.constexpr,H:tl.constexpr,D:tl.constexpr,SIZE:tl.constexpr,R:tl.constexpr):
    c=tl.arange(0,D)
    for base in tl.range(tl.program_id(0)*R,count,tl.num_programs(0)*R):
        r=base+tl.arange(0,R)
        key,live=_ids(ids,r,count,a,b,st,sh,START,L,H)
        slot=key&(SIZE-1)
        # One global row ID wins each slot. Only that row can write the tag
        # and the payload. Stale winner values merely re-install an identical
        # (immutable) row; a miss always replaces the stale winner in _read.
        put=live & (tl.load(claim+slot,live,-1)==r)
        val=tl.load(out+r[:,None]*D+c[None,:],put[:,None],0.)
        tl.store(buf+slot[:,None]*D+c[None,:],val,put[:,None])
        tl.store(tag+slot,key,put)

def allocate(tab,dev,capacity=CAPACITY):
    tab._cache_tag=torch.full((capacity,),-1,device=dev,dtype=torch.int32)
    tab._cache_claim=torch.full_like(tab._cache_tag,-1)
    tab._cache_value=torch.empty((capacity,tab.dim),device=dev,dtype=torch.bfloat16)

def lookup(tab,indices,out,background=False):
    if (not tab.cpu_offload or tab.peer_rows or tab.dp_size!=1 or tab.dim!=256
            or tab.block_size!=32 or out.dtype!=torch.bfloat16 or not out.is_contiguous()
            or indices.shape[0]<MIN_ROWS):
        return False
    w,sc=tab._storage()
    if not hasattr(tab,'_cache_value'):
        if torch.cuda.is_current_stream_capturing():return False
        allocate(tab,indices.device)
    size=tab._cache_tag.numel()
    n=indices.shape[0]*tab.part_n_hash_cols
    r=16; grid=min(triton.cdiv(n,r),tab._num_sms//2 if background else tab._num_sms)
    common=(tab.vocab_start_idx,tab.vocab_end_idx,*indices.stride(),tab.head_start,
            tab.part_n_hash_cols,tab.n_hash_cols,tab.dim)
    mem=(tab._cache_tag,tab._cache_claim,tab._cache_value)
    _read[(grid,)](w,sc,indices,out,*mem,n,*common,tab.block_size,size,r,num_warps=4)
    _install[(grid,)](indices,out,*mem,n,*common,size,r,num_warps=4)
    return True
