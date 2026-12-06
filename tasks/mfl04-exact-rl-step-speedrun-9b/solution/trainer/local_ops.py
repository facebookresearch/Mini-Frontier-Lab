"""Within-chunk causal attention of the DeltaNet. K and Q are shared within value-head groups.
The output goes to its owning tree node; overlapping chunk-prefix slots have zero output adjoint.
"""
import triton
import triton.language as tl


@triton.jit
def _left(a,b):
    hi=a.to(tl.bfloat16)
    return tl.dot(hi,b)+tl.dot((a-hi.to(tl.float32)).to(tl.bfloat16),b)


@triton.jit
def output(Q,K,G,Hs,Z,Owner,O,H:tl.constexpr,D:tl.constexpr,REP:tl.constexpr,BV:tl.constexpr):
    iv,p=tl.program_id(0),tl.program_id(1)
    ch=p//H;h=p%H;kh=p//REP
    t=tl.arange(0,64);d=tl.arange(0,D);v=iv*BV+tl.arange(0,BV)
    q=tl.load(Q+(kh*64+t[:,None])*D+d[None,:]);k=tl.load(K+(kh*64+t[:,None])*D+d[None,:])
    g=tl.load(G+p*64+t)
    pair=tl.dot(q,tl.trans(k))*tl.exp(tl.minimum(0.,g[:,None]-g[None,:]))
    pair=tl.where(t[:,None]>=t[None,:],pair,0.)
    hs=tl.load(Hs+(p*D+d[:,None])*D+v[None,:]); z=tl.load(Z+(p*64+t[:,None])*D+v[None,:])
    o=(tl.dot(q,hs)*tl.exp(g)[:,None]+_left(pair,z))*(D**-.5)
    ix=tl.load(Owner+ch*64+t)
    tl.store(O+(tl.maximum(ix,0)[:,None]*H+h)*D+v[None,:],o,ix[:,None]>=0)


@triton.jit
def gated_output(Q,K,G,Hs,Z,Owner,O,Gate,Scale,Norm,nq,H:tl.constexpr,D:tl.constexpr,REP:tl.constexpr,BV:tl.constexpr,STRIDE:tl.constexpr,OFFSET:tl.constexpr,EPS:tl.constexpr):
    iv,p=tl.program_id(0),tl.program_id(1)
    ch=p//H;h=p%H;kh=p//REP
    t=tl.arange(0,64);d=tl.arange(0,D);v=iv*BV+tl.arange(0,BV)
    q=tl.load(Q+(kh*64+t[:,None])*D+d[None,:]);k=tl.load(K+(kh*64+t[:,None])*D+d[None,:])
    g=tl.load(G+p*64+t)
    pair=tl.dot(q,tl.trans(k))*tl.exp(tl.minimum(0.,g[:,None]-g[None,:]))
    pair=tl.where(t[:,None]>=t[None,:],pair,0.)
    hs=tl.load(Hs+(p*D+d[:,None])*D+v[None,:]); z=tl.load(Z+(p*64+t[:,None])*D+v[None,:])
    o=(tl.dot(q,hs)*tl.exp(g)[:,None]+_left(pair,z))*(D**-.5)
    ix=tl.load(Owner+ch*64+t)
    good=(ix>=0)&(ix<nq)
    row=tl.maximum(ix,0)
    gate=tl.load(Gate+row[:,None]*STRIDE+OFFSET+h*D+v[None,:],good[:,None],0).to(tl.float32)
    gate*=tl.load(Scale+row,good,0.)[:,None]
    rr=tl.rsqrt(tl.sum(o*o,1)/D+EPS)
    wt=tl.load(Norm+v).to(tl.float32)
    z=(o*rr[:,None]*wt[None,:])*(gate*tl.sigmoid(gate))
    tl.store(O+(row[:,None]*H+h)*D+v[None,:],z.to(tl.bfloat16),good[:,None])


@triton.jit
def value_grad(Q,K,G,Owner,DO,Gy,DV,H:tl.constexpr,D:tl.constexpr,REP:tl.constexpr):
    p=tl.program_id(0);ch=p//H;h=p%H;kh=p//REP
    t=tl.arange(0,64);d=tl.arange(0,D)
    q=tl.load(Q+(kh*64+t[:,None])*D+d[None,:]);k=tl.load(K+(kh*64+t[:,None])*D+d[None,:])
    g=tl.load(G+p*64+t);ix=tl.load(Owner+ch*64+t)
    do=tl.load(DO+(tl.maximum(ix,0)[:,None]*H+h)*D+d[None,:],ix[:,None]>=0,0)
    pair=tl.dot(q,tl.trans(k))*tl.exp(tl.minimum(0.,g[:,None]-g[None,:]))
    pair=tl.where(t[:,None]>=t[None,:],pair,0.)
    dv=_left(tl.trans(pair),do)*(D**-.5)
    dst=(p*64+t[:,None])*D+d[None,:]
    tl.store(Gy+dst,do);tl.store(DV+dst,dv)
