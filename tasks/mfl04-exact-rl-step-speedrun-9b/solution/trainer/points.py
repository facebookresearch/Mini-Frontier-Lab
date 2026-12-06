"""Q/K normalization and RoPE, the attention gates, and their derivatives. The projections accumulate
to fp32, so the nonlinearities consume those accumulations before rounding the next tensor-core operand.
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['n'])
def _rope(P,Scale,W,Co,Si,Y,DY,DP,DW,n,EPS:tl.constexpr,H:tl.constexpr,D:tl.constexpr,R:tl.constexpr,
          STEP:tl.constexpr,FULL:tl.constexpr,OFF:tl.constexpr,BACK:tl.constexpr,BS:tl.constexpr):
    block,h=tl.program_id(0),tl.program_id(1)
    t=block*BS+tl.arange(0,BS);d=tl.arange(0,D)
    p=t[:,None]*FULL+OFF+h*STEP+d[None,:]
    raw=tl.load(P+p,t[:,None]<n,0).to(tl.float32)
    sc=tl.load(Scale+t,t<n,1.)[:,None]
    raw*=sc
    w=1+tl.load(W+d).to(tl.float32)
    rs=tl.rsqrt(tl.sum(raw*raw,1)/D+EPS)
    unit=raw*rs[:,None]
    z=unit*w[None,:]
    co=tl.load(Co+t[:,None]*R+d[None,:],(t[:,None]<n)&(d[None,:]<R),0).to(tl.float32)
    si=tl.load(Si+t[:,None]*R+d[None,:],(t[:,None]<n)&(d[None,:]<R),0).to(tl.float32)
    partner=(d+R//2)%R
    rows=(t[:,None]*H+h)*D+d[None,:]
    if not BACK:
        half=tl.gather(z,tl.broadcast_to(partner[None,:],(BS,D)),1)
        y=tl.where(d[None,:]<R,z*co+half*tl.where(d<R//2,-1.,1.)[None,:]*si,z)
        tl.store(Y+rows,y.to(tl.bfloat16),t[:,None]<n)
    else:
        gy=tl.load(DY+rows,t[:,None]<n,0).to(tl.float32)
        pair=tl.gather(gy*si,tl.broadcast_to(partner[None,:],(BS,D)),1)
        dz=tl.where(d[None,:]<R,gy*co+tl.where(d<R//2,1.,-1.)[None,:]*pair,gy)
        du=dz*w[None,:]
        dx=(du-unit*(tl.sum(unit*du,1)/D)[:,None])*rs[:,None]
        tl.store(DP+p,(dx*sc).to(tl.bfloat16),t[:,None]<n)
        tl.store(DW+(block*H+h)*D+d,tl.sum(dz*unit,0))


def rope(raw,w,pe,head,off,step,eps,sc,out=None):
    n,width=raw.shape;d=len(w);co,si=pe;rd=co.shape[-1]
    bs=8
    if out is None:
        y=torch.empty(n,head,d,device=raw.device,dtype=torch.bfloat16);dy=dp=dw=y
    else:
        dy,dp=out
        y=dy;dw=torch.empty(triton.cdiv(n,bs),head,d,device=raw.device,dtype=torch.float32)
    _rope[(triton.cdiv(n,bs),head)](raw,sc,w,co,si,y,dy,dp,dw,n,EPS=eps,H=head,D=d,R=rd,STEP=step,FULL=width,
                     OFF=off,BACK=out is not None,BS=bs,num_warps=4)
    return y if out is None else dw.view(-1,d).sum(0)


@triton.jit(do_not_specialize=['n'])
def _gate(P,Scale,O,Post,Dpost,Do,DP,n,FULL:tl.constexpr,H:tl.constexpr,D:tl.constexpr,BS:tl.constexpr,BACK:tl.constexpr):
    h=tl.program_id(1); t=tl.program_id(0)*BS+tl.arange(0,BS);d=tl.arange(0,D)
    p=t[:,None]*FULL+(2*h+1)*D+d[None,:]
    ix=(t[:,None]*H+h)*D+d[None,:]
    sc=tl.load(Scale+t,t<n,1.)[:,None]
    z=tl.load(P+p,t[:,None]<n,0).to(tl.float32)*sc;o=tl.load(O+ix,t[:,None]<n,0).to(tl.float32)
    s=tl.sigmoid(z);u=o*s
    tl.store(Post+ix,u.to(tl.bfloat16),t[:,None]<n)
    if BACK:
        g=tl.load(Dpost+ix,t[:,None]<n,0).to(tl.float32)
        tl.store(Do+ix,(g*s).to(tl.bfloat16),t[:,None]<n)
        tl.store(DP+p,(u*(1.-s)*g*sc).to(tl.bfloat16),t[:,None]<n)


def gated(p,o,sc,g=None,dp=None):
    n,h,d=o.shape;post=torch.empty_like(o);dy=torch.empty_like(o) if g is not None else post
    _gate[(triton.cdiv(n,8),h)](p,sc,o,post,g if g is not None else post,dy,dp if dp is not None else post,n,
                                FULL=p.shape[1],H=h,D=d,BS=8,BACK=g is not None,num_warps=4)
    return post.view(n,-1),dy


@triton.jit(do_not_specialize=['n'])
def _gn(P,Scale,O,W,Post,Dpost,Do,DP,DW,n,FULL:tl.constexpr,OFF:tl.constexpr,H:tl.constexpr,D:tl.constexpr,
        EPS:tl.constexpr,BS:tl.constexpr,BACK:tl.constexpr):
    h=tl.program_id(1);block=tl.program_id(0)
    t=block*BS+tl.arange(0,BS);d=tl.arange(0,D)
    p=t[:,None]*FULL+OFF+h*D+d[None,:]; ix=(t[:,None]*H+h)*D+d[None,:]
    sc=tl.load(Scale+t,t<n,1.)[:,None]
    z=tl.load(P+p,t[:,None]<n,0).to(tl.float32)*sc;o=tl.load(O+ix,t[:,None]<n,0).to(tl.float32)
    w=tl.load(W+d).to(tl.float32)
    s=tl.sigmoid(z); gate=z*s
    r=tl.rsqrt(tl.sum(o*o,1)/D+EPS)
    u=o*r[:,None];y=(u*w[None,:])*gate
    tl.store(Post+ix,y.to(tl.bfloat16),t[:,None]<n)
    if BACK:
        g=tl.load(Dpost+ix,t[:,None]<n,0).to(tl.float32)
        du=g*(gate*w[None,:])
        tl.store(Do+ix,((du-u*(tl.sum(u*du,1)/D)[:,None])*r[:,None]).to(tl.bfloat16),t[:,None]<n)
        tl.store(DP+p,(g*u*w[None,:]*s*(1.+z*(1.-s))*sc).to(tl.bfloat16),t[:,None]<n)
        tl.store(DW+(block*H+h)*D+d,tl.sum(g*u*gate,0))


def gn(p,o,w,off,eps,sc,g=None,dp=None,idx=None):
    n,h,d=o.shape
    if idx is not None:n=len(idx)
    post=o.new_empty((n,h,d),dtype=torch.bfloat16);dy=torch.empty(o.shape,device=o.device,dtype=torch.bfloat16) if g is not None else post
    if idx is not None and g is not None:dy[n:].zero_()
    bs=16;nb=triton.cdiv(n,bs)
    dw=torch.empty(nb,h,d,device=o.device,dtype=torch.float32) if g is not None else post
    _gn[(nb,h)](p,sc,o,w,post,g if g is not None else post,dy,dp if dp is not None else post,dw,n,
                FULL=p.shape[1],OFF=off,H=h,D=d,EPS=eps,BS=bs,BACK=g is not None,num_warps=4)
    return post.view(n,-1),dy,(dw.view(-1,d).sum(0) if g is not None else None)

@triton.jit(do_not_specialize=['n'])
def _value(X,Sc,Y,n,SX:tl.constexpr,SY:tl.constexpr,C:tl.constexpr,B:tl.constexpr):
    t=tl.program_id(0)*4+tl.arange(0,4);i=tl.program_id(1)*B+tl.arange(0,B)
    sc=tl.load(Sc+t,t<n,1.)
    x=tl.load(X+t[:,None]*SX+i[None,:],t[:,None]<n,0).to(tl.float32)
    tl.store(Y+t[:,None]*SY+i[None,:],(x*sc[:,None]).to(tl.bfloat16),t[:,None]<n)


def value(x,sc,y=None):
    n,c=x.shape
    if y is None:y=torch.empty(n,c,device=x.device,dtype=torch.bfloat16)
    _value[(triton.cdiv(n,4),c//256)](x,sc,y,n,SX=x.stride(0),SY=y.stride(0),C=c,B=256,num_warps=4)
    return y
