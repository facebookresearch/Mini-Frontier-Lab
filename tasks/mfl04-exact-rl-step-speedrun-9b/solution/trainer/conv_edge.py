"""Fuse the SiLU and depthwise convolution adjoints. A tile finishes the input
derivatives of its local edges in registers. For edges crossing a tile or a
fork it exports the child's fp32 adjoint; a second kernel sums them by parent
before rounding. No fp32 tensor of all convolved channels is needed."""
import numpy as np
import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import BlockedLayout, SliceLayout
TILE=16

def graph(anc,it,T=TILE):
    n=anc.shape[1];node=np.arange(n);bits=np.zeros(n,np.int32);ss=[];tt=[];dd=[]
    for j,p in enumerate(anc,1):
        inside=(p>=0)&(node-p==j)&(node//T==p//T)
        bits[p[inside]]|=1<<(j-1)
        outside=(p>=0)&~inside
        ss.append(node[outside]);tt.append(p[outside]);dd.append(np.full(outside.sum(),3-j,np.int32))
    src=np.concatenate(ss);target=np.concatenate(tt);d=np.concatenate(dd)
    exp,ei=np.unique(src,return_inverse=True);dest,ti,cnt=np.unique(target,return_inverse=True,return_counts=True)
    xs=np.full(n,-1,np.int32);xs[exp]=np.arange(len(exp))
    out=np.full(n,-1,np.int32);out[dest]=np.arange(len(dest))
    ix=np.argsort(ti,kind='stable')
    bad=(anc[0]!=node-1)&(node%T!=0)
    reg=~np.logical_or.reduceat(bad,np.arange(0,n,T))
    return (it(bits),it(reg),it(xs),it(out),it(dest),it(np.r_[0,np.cumsum(cnt)]),it(ei[ix]*4+d[ix]),len(exp))

@gluon.jit
def _shift(x,t,c,j:gl.constexpr,T:gl.constexpr):
    i=((t+j+T)%T)[:,None]+(c[None,:]*0)
    return gl.gather(x,i,axis=0)

@gluon.jit(do_not_specialize=['n'])
def _local(X,Sc,K,Dy,P1,P2,P3,Bits,Reg,Export,Dest,Ex,Partial,Dx,Dw,n,
           SX:gl.constexpr,SY:gl.constexpr,SD:gl.constexpr,C:gl.constexpr,T:gl.constexpr,
           B:gl.constexpr,NW:gl.constexpr,VEC:gl.constexpr,GROUP:gl.constexpr):
    bid=gl.program_id(0);nc=C//B
    group=bid//(nc*GROUP)
    size=gl.minimum(gl.cdiv(n,T)-group*GROUP,GROUP)
    block=group*GROUP+bid%(nc*GROUP)%size;col=bid%(nc*GROUP)//size
    L:gl.constexpr=BlockedLayout([1,VEC],[1,32],[1,NW],[1,0])
    t=gl.arange(0,T,layout=gl.constexpr(SliceLayout(1,L)))
    c=col*B+gl.arange(0,B,layout=gl.constexpr(SliceLayout(0,L)))
    root=block*T;r=root+t
    w0=gl.load(K+4*c+3).to(gl.float32);w1=gl.load(K+4*c+2).to(gl.float32)
    w2=gl.load(K+4*c+1).to(gl.float32);w3=gl.load(K+4*c).to(gl.float32)
    sc=gl.load(Sc+r,r<n,0.)
    x=gl.load(X+r[:,None]*SX+c[None,:],r[:,None]<n,0).to(gl.float32)*sc[:,None]
    if gl.load(Reg+block)!=0:
        i=gl.load(P1+root);j=gl.load(P2+root);k=gl.load(P3+root)
        a=gl.load(X+i*SX+c,i>=0,0).to(gl.float32)*gl.load(Sc+i,i>=0,0.)
        b=gl.load(X+j*SX+c,j>=0,0).to(gl.float32)*gl.load(Sc+j,j>=0,0.)
        z=gl.load(X+k*SX+c,k>=0,0).to(gl.float32)*gl.load(Sc+k,k>=0,0.)
        x1=gl.where(t[:,None]==0,a[None,:],_shift(x,t,c,-1,T))
        x2=gl.where(t[:,None]==0,b[None,:],gl.where(t[:,None]==1,a[None,:],_shift(x,t,c,-2,T)))
        x3=gl.where(t[:,None]==0,z[None,:],gl.where(t[:,None]==1,b[None,:],gl.where(t[:,None]==2,a[None,:],_shift(x,t,c,-3,T))))
    else:
        vec_i=gl.load(P1+r,r<n,-1);vec_j=gl.load(P2+r,r<n,-1);vec_k=gl.load(P3+r,r<n,-1)
        x1=gl.load(X+vec_i[:,None]*SX+c[None,:],vec_i[:,None]>=0,0).to(gl.float32)*gl.load(Sc+vec_i,vec_i>=0,0.)[:,None]
        x2=gl.load(X+vec_j[:,None]*SX+c[None,:],vec_j[:,None]>=0,0).to(gl.float32)*gl.load(Sc+vec_j,vec_j>=0,0.)[:,None]
        x3=gl.load(X+vec_k[:,None]*SX+c[None,:],vec_k[:,None]>=0,0).to(gl.float32)*gl.load(Sc+vec_k,vec_k>=0,0.)[:,None]
    u=x*w0[None,:]+x1*w1[None,:]+x2*w2[None,:]+x3*w3[None,:]
    s=1./(1.+gl.exp(-u))
    e=gl.load(Dy+r[:,None]*SY+c[None,:],r[:,None]<n,0).to(gl.float32)*(s*(1.+u*(1.-s)))
    p=Dw+block*4*C+c
    gl.store(p,gl.sum(e*x3,axis=0));gl.store(p+C,gl.sum(e*x2,axis=0))
    gl.store(p+2*C,gl.sum(e*x1,axis=0));gl.store(p+3*C,gl.sum(e*x,axis=0))
    es=gl.load(Export+r,r<n,-1);gl.store(Ex+es[:,None]*C+c[None,:],e,es[:,None]>=0)
    bmask=gl.load(Bits+r,r<n,0)
    a0=e*w0[None,:]
    a0+=gl.where((bmask&1)[:,None]!=0,_shift(e,t,c,1,T)*w1[None,:],0.)
    a0+=gl.where((bmask&2)[:,None]!=0,_shift(e,t,c,2,T)*w2[None,:],0.)
    a0+=gl.where((bmask&4)[:,None]!=0,_shift(e,t,c,3,T)*w3[None,:],0.)
    ds=gl.load(Dest+r,r<n,-1)
    gl.store(Partial+ds[:,None]*C+c[None,:],a0,ds[:,None]>=0)
    gl.store(Dx+r[:,None]*SD+c[None,:],a0*sc[:,None],(r<n)[:,None]&(ds<0)[:,None])

import triton.language as tl
@triton.jit
def _finish(Ex,Partial,Target,Off,Edge,Sc,K,Dx,C:tl.constexpr,SD:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0);c=tl.program_id(1)*B+tl.arange(0,B)
    a=tl.load(Partial+i*C+c)
    for k in range(tl.load(Off+i),tl.load(Off+i+1)):
        v=tl.load(Edge+k)
        a+=tl.load(Ex+v//4*C+c)*tl.load(K+4*c+v%4).to(tl.float32)
    node=tl.load(Target+i)
    tl.store(Dx+node*SD+c,a*tl.load(Sc+node))

def backward(x,w,dy,conv,dx,sc,T=TILE,B=128,NW=2,VEC=2):
    bits,reg,es,ds,tgt,off,ed,ne=conv.tile
    n,c=x.shape
    if dx is None:dx=torch.empty_like(dy)
    ex=torch.empty(ne,c,dtype=torch.float32,device=x.device)
    part=torch.empty(len(tgt),c,dtype=torch.float32,device=x.device)
    dw=torch.empty(triton.cdiv(n,T),4,c,dtype=torch.float32,device=x.device)
    _local[(len(dw)*(c//B),)](x,sc,w,dy,conv.a1,conv.a2,conv.a3,bits,reg,es,ds,ex,part,dx,dw,n,
        SX=x.stride(0),SY=dy.stride(0),SD=dx.stride(0),C=c,T=T,B=B,NW=NW,VEC=VEC,GROUP=4,num_warps=NW)
    if len(tgt):_finish[(len(tgt),c//256)](ex,part,tgt,off,ed,sc,w,dx,C=c,SD=dx.stride(0),B=256,num_warps=4)
    return dx,dw.sum(0).T.reshape(c,1,4).contiguous()
