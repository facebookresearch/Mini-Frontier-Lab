"""Four-stream residual update, collapse and RMSNorm for small Hopper graphs."""
import torch
from vllm.triton_utils import tl,triton

@triton.jit
def _post(x,old,post,comb,pre,weight,new,aux,buf,sq,y,h:tl.constexpr,B:tl.constexpr,
          BLOCKS:tl.constexpr,EPS:tl.constexpr,AUX:tl.constexpr,DIRECT:tl.constexpr):
    r=tl.program_id(0).to(tl.int64);b=tl.program_id(1)
    d=b*B+tl.arange(0,B); valid=d<h
    v=tl.load(x+r*h+d,valid,0).to(tl.float32)
    a=tl.load(old+(4*r+0)*h+d,valid,0).to(tl.float32)
    c=tl.load(old+(4*r+1)*h+d,valid,0).to(tl.float32)
    e=tl.load(old+(4*r+2)*h+d,valid,0).to(tl.float32)
    f=tl.load(old+(4*r+3)*h+d,valid,0).to(tl.float32)
    collapse=tl.full((B,),0,tl.float32)
    mean=tl.full((B,),0,tl.float32)
    for j in tl.static_range(4):
        z=tl.load(post+4*r+j)*v
        z=tl.fma(tl.load(comb+r*16+j),a,z)
        z=tl.fma(tl.load(comb+r*16+4+j),c,z)
        z=tl.fma(tl.load(comb+r*16+8+j),e,z)
        z=tl.fma(tl.load(comb+r*16+12+j),f,z).to(tl.bfloat16)
        tl.store(new+(4*r+j)*h+d,z,valid)
        collapse=tl.fma(z.to(tl.float32),tl.load(pre+4*r+j),collapse)
        if AUX:mean+=z.to(tl.float32)
    if AUX:tl.store(aux+r*h+d,mean*.25,valid)
    collapse=collapse.to(tl.bfloat16).to(tl.float32)
    total=tl.sum(collapse*collapse,0)
    if DIRECT:
        w=tl.load(weight+d,valid,0).to(tl.float32)
        tl.store(y+r*h+d,collapse*tl.rsqrt(total/h+EPS)*w,valid)
    else:
        tl.store(buf+r*h+d,collapse,valid)
        tl.store(sq+r*BLOCKS+b,total)

@triton.jit
def _norm(buf,sq,weight,y,h:tl.constexpr,B:tl.constexpr,BLOCKS:tl.constexpr,K:tl.constexpr,EPS:tl.constexpr):
    r=tl.program_id(0).to(tl.int64);b=tl.program_id(1); d=b*B+tl.arange(0,B)
    k=tl.arange(0,K)
    inv=tl.rsqrt(tl.sum(tl.load(sq+r*BLOCKS+k,k<BLOCKS,0),0)/h+EPS)
    z=tl.load(buf+r*h+d,d<h,0).to(tl.float32)
    w=tl.load(weight+d,d<h,0).to(tl.float32)
    tl.store(y+r*h+d,z*inv*w,d<h)

def update(x,residual,post,comb,pre,weight,eps,capture_aux,block=None,warps=4):
    n,h=x.shape
    if block is None:
        block,warps=(256,4) if n<=8 else ((512,4) if n<=64 else (8192,8))
    assert (h==5120 and residual.is_contiguous() and post.is_contiguous() and comb.is_contiguous()
            and pre.is_contiguous() and x.is_contiguous() and weight.is_contiguous())
    blocks=triton.cdiv(h,block)
    new=torch.empty_like(residual); y=torch.empty_like(x)
    aux=torch.empty_like(x) if capture_aux else x.new_empty(0,h)
    buf=torch.empty_like(x) if blocks>1 else y
    sq=x.new_empty(n,blocks,dtype=torch.float32) if blocks>1 else buf
    _post[(n,blocks)](x,residual,post,comb,pre,weight,new,aux,buf,sq,y,h,block,blocks,eps,
                        capture_aux,blocks==1,num_warps=warps)
    if blocks>1:
        _norm[(n,blocks)](buf,sq,weight,y,h,block,blocks,triton.next_power_of_2(blocks),eps,num_warps=warps)
    return new,y,aux
