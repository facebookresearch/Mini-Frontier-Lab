"""Checkpoint the operand of each RMSNorm. Rebasing each row's exponent preserves
extra fraction bits; guarded rounding gives the exact bf16 matrix input on replay.
The row inverse RMS also recovers the normalized direction for the adjoint.
"""
from rowscale import choose
import torch
import triton
import triton.language as tl


def alloc(n,c,dev):
    # The trailing 8 shorts keep every row aligned to 16 bytes and carry the
    # format, RMS factor and operand scale with its data in a single collective.
    raw=torch.empty(n,c+8,device=dev,dtype=torch.uint16)
    return raw,raw[:,c:c+4].view(torch.int32),torch.empty(n,device=dev,dtype=torch.float32)


@triton.jit
def _pack(z):
    bits=z.to(tl.uint32,bitcast=True);ab=bits&0x7fffffff;exp=(ab>>23).to(tl.int32)
    hi=tl.max(exp,0);lo=tl.min(tl.where(ab!=0,exp,256),0)
    good=(lo>0)&(hi<255)
    m=tl.where(good&(hi-lo<=13),11,tl.where(good&(hi-lo<=29),10,7))
    base=tl.where(m==7,0,(lo-1)<<23)
    shift=23-m; q=1<<shift
    r=tl.where(exp==255,ab,ab+(q//2-1)+((ab>>shift)&1))&(~(q-1))
    # A rounded midpoint must land on the same side as the original when cast to bf16.
    fix=((r&65535)==32768)&(ab!=r)&(m>7)
    r=tl.where(fix,tl.where(r>ab,r-q,r+q),r)
    code=tl.where(ab!=0,(r.to(tl.int32)-base)>>shift,0)&32767
    meta=(tl.where(m==7,0,lo-1)<<5)|shift
    return (code|((bits>>16)&32768)).to(tl.uint16),meta


@triton.jit
def _decode(z,m):
    z=z.to(tl.uint32);ab=z&32767
    base=(m.to(tl.uint32)>>5)<<23
    return (((z&32768)<<16)|tl.where(ab!=0,base+(ab<<(m&31)),0)).to(tl.float32,bitcast=True)


@triton.jit
def _save(H,M,B0,R0,S0,W0,B1,R1,S1,W,X,IDX,C:tl.constexpr,EPS:tl.constexpr,MIDDLE:tl.constexpr,ADD:tl.constexpr,SAVE:tl.constexpr,SELECT:tl.constexpr):
    r=tl.program_id(0);d=tl.arange(0,C);p=r*C+d
    if MIDDLE:
        i=tl.load(IDX+r).to(tl.int32) if SELECT else r
        pos=i*(C+8)+d
        v=_decode(tl.load(B0+pos),tl.load(R0+i*((C+8)//2)));prev=tl.load(W0+d).to(tl.float32)+1.
        rr=tl.load(R0+i*((C+8)//2)+1).to(tl.float32,bitcast=True)
        res=(v*tl.load(S0+i))/(tl.where(prev==0.,1.,prev)*rr)
        mix=tl.load(M+p)
        h=res+mix
        if ADD:tl.store(M+p,tl.load(H+i*C+d)+mix)
    else:
        h=tl.load(H+p)
    rs=tl.rsqrt(tl.sum(h*h,0)/C+EPS)
    u=h*rs;w=tl.load(W+d).to(tl.float32)+1.
    a=u*w
    sc=choose(a,C)
    tl.store(S1+r,sc)
    a=a/sc
    tl.store(X+p,a.to(tl.bfloat16))
    if SAVE:
        z,m=_pack(tl.where(w==0.,u/sc,a));tl.store(B1+r*(C+8)+d,z)
        tl.store(R1+r*((C+8)//2)+2,sc.to(tl.int32,bitcast=True))
        tl.store(R1+r*((C+8)//2),m);tl.store(R1+r*((C+8)//2)+1,rs.to(tl.int32,bitcast=True))


@triton.jit(do_not_specialize=['n'])
def _read(B,M,W,X,SC,n,C:tl.constexpr,BT:tl.constexpr,BC:tl.constexpr,SCALE:tl.constexpr):
    r=tl.program_id(0)*BT+tl.arange(0,BT);d=tl.program_id(1)*BC+tl.arange(0,BC);p=r[:,None]*C+d[None,:]
    x=_decode(tl.load(B+r[:,None]*(C+8)+d[None,:],r[:,None]<n,0),tl.load(M+r*((C+8)//2),r<n,16)[:,None])
    if SCALE:
        if tl.program_id(1)==0:
            tl.store(SC+r,tl.load(M+r*((C+8)//2)+2,r<n,0).to(tl.float32,bitcast=True),r<n)
    w=tl.load(W+d)
    tl.store(X+p,tl.where(w[None,:]==-1.,0.,x).to(tl.bfloat16),r[:,None]<n)


def forward(h,m,w,eps,buff,halo=None,delay=False):
    n,c=h.shape;x=w.new_empty(n if halo is None else halo.local,c)
    _save[(n,)](h,h,*buff,w,*buff,w,x,x,C=c,EPS=eps,MIDDLE=False,ADD=False,SAVE=True,SELECT=False,num_warps=8)
    if halo is not None:
        job=halo.fetch(buff[0].view(torch.bfloat16),buff[0][n:].view(torch.bfloat16))
        halo.pending=(job,n,w,buff,x)
        if not delay:finish(halo)
    return x,buff[2]


def finish(halo):
    pending=getattr(halo,'pending',None)
    if pending is None:return
    halo.pending=None
    job,n,w,buff,x=pending;job.wait()
    rows=halo.local-n;c=x.shape[1]
    if rows:
        _read[(triton.cdiv(rows,8),c//512)](buff[0][n:],buff[1][n:],w,x[n:],buff[2][n:],rows,
                                          C=c,BT=8,BC=512,SCALE=True,num_warps=4)


def read(ck,w,eps,halo=None):
    n=len(ck[0]);c=len(w);x=w.new_empty(n,c)
    _read[(triton.cdiv(n,8),c//512)](*ck[:2],w,x,ck[2],n,C=c,BT=8,BC=512,SCALE=False,num_warps=4)
    return x


def middle(h,m,ck1,w1,w2,eps,buf,idx=None):
    n,c=m.shape;x=w2.new_empty(n,c)
    dest=buf if buf is not None else (*ck1[:2],torch.empty(n,device=m.device,dtype=torch.float32))
    _save[(n,)](h if h is not None else m,m,*ck1,w1,*dest,w2,x,idx if idx is not None else x,C=c,EPS=eps,SELECT=idx is not None,
                 MIDDLE=True,ADD=h is not None,SAVE=buf is not None,num_warps=8)
    return x,dest[2]


@triton.jit(do_not_specialize=['n'])
def _bwd(B,M,S,W,DY,G,DW,n,C:tl.constexpr,BT:tl.constexpr,IT:tl.constexpr):
    b=tl.program_id(0);d=tl.arange(0,C)
    w=tl.load(W+d).to(tl.float32)+1.;iv=1./tl.where(w==0.,1.,w)
    acc=tl.full((C,),0.,tl.float32)
    for i in tl.static_range(IT):
        r=(b*IT+i)*BT+tl.arange(0,BT);p=r[:,None]*C+d[None,:]
        u=_decode(tl.load(B+r[:,None]*(C+8)+d[None,:],r[:,None]<n,0),tl.load(M+r*((C+8)//2),r<n,16)[:,None])*iv[None,:]
        sc=tl.load(S+r,r<n,1.)
        u*=sc[:,None]
        rs=tl.load(M+r*((C+8)//2)+1,r<n,0).to(tl.float32,bitcast=True)
        dy=tl.load(DY+p,r[:,None]<n,0).to(tl.float32)/sc[:,None];du=dy*w[None,:]
        dx=(du-u*(tl.sum(u*du,1)/C)[:,None])*rs[:,None]
        tl.store(G+p,tl.load(G+p,r[:,None]<n,0)+dx,r[:,None]<n)
        acc+=tl.sum(dy*u,0)
    tl.store(DW+b*C+d,acc)


def backward(ck,w,dy,g,eps):
    n,c=g.shape;bt=4;it=1
    dw=torch.empty(triton.cdiv(n,bt*it),c,device=w.device,dtype=torch.float32)
    _bwd[(len(dw),)](*ck,w,dy,g,dw,n,C=c,BT=bt,IT=it,num_warps=16)
    return dw.sum(0)
