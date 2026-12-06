"""Depthwise convolution along a piece of a path. A warp owns one head and
several adjacent time rows; neighboring values already loaded by a lane are
shifted in registers. Only values outside the tile are loaded a second time."""
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import BlockedLayout, SliceLayout

@gluon.jit
def _shift(x,t,c,J:gl.constexpr,T:gl.constexpr,C:gl.constexpr):
    i=((t-J+T)%T)[:,None]+c[None,:]*0
    return gl.gather(x,i,axis=0)

@gluon.jit
def pack(X,Sc,K,Src,P1,P2,P3,Y,R,SX:gl.constexpr,H:gl.constexpr,OFF:gl.constexpr,D:gl.constexpr,
         NORM:gl.constexpr,T:gl.constexpr,NW:gl.constexpr):
    tile=gl.program_id(0);head=gl.program_id(1)*NW
    L:gl.constexpr=BlockedLayout([1,4],[1,32],[1,NW],[1,0])
    t=gl.arange(0,T,layout=gl.constexpr(SliceLayout(1,L)))
    c=gl.arange(0,D*NW,layout=gl.constexpr(SliceLayout(0,L)))
    slot=tile*T+t
    n=gl.load(Src+slot)
    ch=OFF+head*D+c
    v=gl.load(X+n[:,None]*SX+ch[None,:],n[:,None]>=0,0).to(gl.float32)*gl.load(Sc+n,n>=0,0)[:,None]
    first=gl.load(Src+tile*T)
    vv=v*gl.load(K+4*ch+3).to(gl.float32)[None,:]
    i1=gl.load(P1+first,first>=0,-1)
    a=gl.load(X+i1*SX+ch,i1>=0,0).to(gl.float32)*gl.load(Sc+i1,i1>=0,0.)
    u=gl.where(t[:,None]==0,a[None,:],_shift(v,t,c,1,T,D*NW))
    vv+=u*gl.load(K+4*ch+2).to(gl.float32)[None,:]
    i2=gl.load(P2+first,first>=0,-1)
    b=gl.load(X+i2*SX+ch,i2>=0,0).to(gl.float32)*gl.load(Sc+i2,i2>=0,0.)
    u=gl.where(t[:,None]==0,b[None,:],gl.where(t[:,None]==1,a[None,:],_shift(v,t,c,2,T,D*NW)))
    vv+=u*gl.load(K+4*ch+1).to(gl.float32)[None,:]
    i3=gl.load(P3+first,first>=0,-1)
    e=gl.load(X+i3*SX+ch,i3>=0,0).to(gl.float32)*gl.load(Sc+i3,i3>=0,0.)
    u=gl.where(t[:,None]==0,e[None,:],gl.where(t[:,None]==1,b[None,:],gl.where(t[:,None]==2,a[None,:],_shift(v,t,c,3,T,D*NW))))
    vv+=u*gl.load(K+4*ch).to(gl.float32)[None,:]
    f=gl.where(n[:,None]>=0,vv/(1.+gl.exp(-vv)),0.)
    base=(tile//(64//T)*H+head)*64
    if NORM:
        v3=gl.reshape(f,(T,NW,D))
        rs=gl.rsqrt(gl.sum(v3*v3,axis=2)+1.e-6)
        z=gl.reshape(v3*rs[:,:,None],(T,D*NW))
        # Generate the same two-dimensional layout as the head reductions.
        r3=gl.arange(0,T,layout=gl.constexpr(SliceLayout(1,L)))[:,None]+gl.arange(0,D*NW,layout=gl.constexpr(SliceLayout(0,L)))[None,:]*0
        r3=gl.reshape(r3,(T,NW,D))
        hh=gl.reshape(t[:,None]*0+(c//D)[None,:],(T,NW,D))
        rr=gl.max(r3,2);head_off=gl.max(hh,2)
        gl.store(R+base+head_off*64+tile*T%64+rr,rs)
    else:z=f
    dst=(base+((c//D)*64))[None,:]*D+(slot%64)[:,None]*D+(c%D)[None,:]
    gl.store(Y+dst,z.to(gl.bfloat16))
