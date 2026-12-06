"""Within-chunk key/query and decay derivatives. Pairwise derivatives are
rounded to bf16 and consumed in registers by the same CTA."""
import torch
import triton
import triton.language as tl
@triton.jit
def joint(Q,K,G,H,DH,Z,Do,Vb,DQ,DK,DG,D:tl.constexpr,BK:tl.constexpr,REP:tl.constexpr):
    c,h=tl.program_id(0),tl.program_id(1)
    d=c*BK+tl.arange(0,BK);v=tl.arange(0,D);t=tl.arange(0,64)
    p=(h*64+t[:,None])*D+d[None,:];pv=(h*64+t[:,None])*D+v[None,:]
    ph=(h*D+d[:,None])*D+v[None,:]
    pk=((h//REP)*64+t[:,None])*D+d[None,:]
    q=tl.load(Q+pk);k=tl.load(K+pk)
    g=tl.load(G+h*64+t);gl=tl.load(G+h*64+63);ag=tl.exp(g);f=tl.exp(gl-g)
    z=tl.load(Z+pv);do=tl.load(Do+pv);vb=tl.load(Vb+pv)
    s=tl.dot(do,tl.trans(z));r=tl.dot(vb,tl.trans(z));dec=tl.exp(tl.minimum(0.,g[:,None]-g[None,:]))
    s=tl.where(t[:,None]>=t[None,:],s*((D**-.5)*dec),0.).to(tl.bfloat16)
    r=tl.where(t[:,None]>t[None,:],r*dec,0.).to(tl.bfloat16)
    h0=tl.load(H+ph);dh=tl.load(DH+ph)
    dq=tl.dot(do,tl.trans(h0))*(ag*(D**-.5))[:,None]+tl.dot(s,k)
    read=-tl.dot(vb,tl.trans(h0))*ag[:,None]-tl.dot(r,k)
    kw=tl.dot(z,tl.trans(dh))*f[:,None]
    add=kw+tl.dot(tl.trans(s),q)-tl.dot(tl.trans(r),k)
    tl.store(DQ+p,dq.to(tl.bfloat16));tl.store(DK+p,(read+add).to(tl.bfloat16))
    carry=tl.exp(gl)*tl.sum(tl.sum(h0.to(tl.float32)*dh.to(tl.float32),1),0)+tl.sum(tl.sum(k.to(tl.float32)*kw,1),0)
    dg=tl.cumsum(tl.sum(q.to(tl.float32)*dq+k.to(tl.float32)*(read-add),1),0,reverse=True)
    tl.store(DG+(h*(D//BK)+c)*64+t,dg+carry)

def local_grads(q,k,g,hs,dh,z,do,vb):
    ct,h,bt,d=z.shape;bk=64
    dq=torch.empty_like(z);dk=torch.empty_like(z);dg=g.new_empty(ct,h,d//bk,bt)
    joint[(d//bk,ct*h)](q,k,g,hs,dh,z,do,vb,dq,dk,dg,D=d,BK=bk,REP=h//q.shape[1],num_warps=4,num_stages=1)
    return dq,dk,dg.sum(2)
