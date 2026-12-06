"""Send expert inputs over NVLink to all ranks that can consume them."""
import torch
from vllm.triton_utils import tl,triton
@triton.jit
def _bor(a,b):return a|b

@triton.jit
def _send(dstptr, x, sf, wt, ids, off:tl.constexpr,rank:tl.constexpr,
          h:tl.constexpr,k:tl.constexpr,s0:tl.constexpr,s1:tl.constexpr,
          B:tl.constexpr, GS:tl.constexpr,GK:tl.constexpr, MASK:tl.constexpr):
    i=tl.program_id(0);bx=tl.program_id(1)
    m=tl.num_programs(0)
    row=rank*m+i
    d=bx*B+tl.arange(0,B)
    data=tl.load(x+i.to(tl.int64)*(h//4)+d,d<h//4,0)
    j=tl.arange(0,GK)
    route=tl.load(ids+i*k+j,j<k,-1)
    bits=255
    if MASK:
        bits=tl.reduce(tl.where((j<k)&(route>=0),1<<(route//48),0),0,_bor)
    n=m*8
    z=tl.arange(0,GS)
    w=tl.load(wt+i*k+j,(bx==0)&(j<k),0)
    s=tl.load(sf+i*s0+z*s1,(bx==0)&(z<h//128),0)
    for r in tl.static_range(8):
        pt=tl.load(dstptr+r)+off
        use=(bits & (1<<r)) != 0
        if use:
            dd=pt.to(tl.pointer_type(tl.uint32))
            tl.store(dd+row.to(tl.int64)*(h//4)+d,data,d<h//4)
        if bx==0:
            # All IDs and weights are visible. Only the local Humming expert
            # can read input/scale bytes for a valid route to its rank.
            ss=(pt+n*h).to(tl.pointer_type(tl.float32))
            if use:tl.store(ss+row*(h//128)+z,s,z<h//128)
            ww=ss+n*(h//128)
            tl.store(ww+row*k+j,w,j<k)
            ii=(ww+n*k).to(tl.pointer_type(tl.int32))
            tl.store(ii+row*k+j,route,j<k)

def push(pool,x,s,wt,ids,b=256,mask=True):
    m,h=x.shape;n=m*8;k=ids.shape[1]
    storage=pool.stage.view(torch.uint8).flatten()
    end=n*(h+4*(h//128)+8*k)
    off=pool.packet_offset
    assert off+end<=storage.numel()
    xx,ss,ww,ii=storage[off:off+end].split((n*h,n*(h//128)*4,n*k*4,n*k*4))
    pool.handle.barrier(channel=0)
    _send[(m,triton.cdiv(h//4,b))](pool.ptr,x.view(torch.uint32),s,wt,ids,off,pool.rank,h,k,
                *s.stride(),b,triton.next_power_of_2(h//128),triton.next_power_of_2(k),mask,num_warps=4)
    pool.handle.barrier(channel=1)
    return (xx.view(x.dtype).view(n,h),ss.view(torch.float32).view(n,h//128),
            ww.view(torch.float32).view(n,k),ii.view(torch.int32).view(n,k))
