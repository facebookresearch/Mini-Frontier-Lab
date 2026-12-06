"""Invert I+L by solving its sixteen-row diagonal blocks, then join only
the nonzero lower off-diagonal blocks. Compensated bf16 terms reproduce
the fp32 multiply in the final two block updates."""
import triton
import triton.language as tl

@triton.jit
def _twomat(a,b):
    x=a.to(tl.bfloat16);y=b.to(tl.bfloat16)
    return tl.dot(x,y)+(tl.dot((a-x.to(tl.float32)).to(tl.bfloat16),y)+tl.dot(x,(b-y.to(tl.float32)).to(tl.bfloat16)))

@triton.jit
def _parts(x,B:tl.constexpr):
    x=tl.permute(tl.reshape(x,(2,B,2,B)),(1,3,0,2))
    left,right=tl.split(x)
    a,c=tl.split(left);b,d=tl.split(right)
    return a,b,c,d

@triton.jit
def _build(a,c,d,B:tl.constexpr):
    z=tl.full((B,B),0.,tl.float32)
    l=tl.join(a,c);r=tl.join(z,d)
    return tl.reshape(tl.permute(tl.join(l,r),(2,0,3,1)),(2*B,2*B))

@triton.jit
def _diag(L):
    i=tl.arange(0,16)
    inv=(i[:,None]==i[None,:]).to(tl.float32)-L
    for j in tl.static_range(1,15):
        col=tl.gather(L,tl.full((16,1),j,tl.int32),1)
        row=tl.gather(inv,tl.full((1,16),j,tl.int32),0)
        inv-=tl.where((i[:,None]>j)&(i[None,:]<j),col*row,0.)
    return inv

@triton.jit
def _solve32(l):
    a,b,c,d=_parts(l,16)
    ai=_diag(a);di=_diag(d)
    return _build(ai,-_twomat(_twomat(di,c),ai),di,16)

@triton.jit
def inverse(K,Beta,G,A,H:tl.constexpr,D:tl.constexpr,REP:tl.constexpr):
    h=tl.program_id(0);t=tl.arange(0,64);d=tl.arange(0,D)
    k=tl.load(K+((h//REP*64+t[:,None])*D+d[None,:]))
    g=tl.load(G+h*64+t);beta=tl.load(Beta+h*64+t)
    gram=tl.dot(k,tl.trans(k))*tl.exp(tl.minimum(0.,g[:,None]-g[None,:]))*beta[:,None]
    L=tl.where(t[:,None]>t[None,:],gram,0.)
    a,b,c,d2=_parts(L,32)
    ai=_solve32(a);di=_solve32(d2)
    out=_build(ai,-_twomat(_twomat(di,c),ai),di,32)
    tl.store(A+(h*64+t[:,None])*64+t[None,:],out.to(tl.bfloat16))
