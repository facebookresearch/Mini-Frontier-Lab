"""One triangular solve of the value innovation per chunk, and its transposed solve in reverse.
Only recurrent state (and its adjoint) crosses chunks; both are carried in fp32.
"""
import triton
import triton.language as tl


@triton.jit
def _right(a,b,COMP:tl.constexpr):
    hi=b.to(tl.bfloat16)
    p=tl.dot(a,hi)
    if COMP:p+=tl.dot(a,(b-hi.to(tl.float32)).to(tl.bfloat16))
    return p


@triton.jit(do_not_specialize=['lo'])
def forward_segments(K,V,A,G,B,Hs,Z,Snap,Segments,lo,H:tl.constexpr,D:tl.constexpr,BV:tl.constexpr,COMP:tl.constexpr,REP:tl.constexpr):
    iv,p=tl.program_id(0),tl.program_id(1)
    seq,h=lo+p//H,p%H
    a=tl.load(Segments+seq*4);b=tl.load(Segments+seq*4+1);sid=tl.load(Segments+seq*4+2)
    d=tl.arange(0,D);v=iv*BV+tl.arange(0,BV);t=tl.arange(0,64)
    dx=d[:,None]*D+v[None,:]
    st=tl.load(Snap+(tl.maximum(sid,0)*H+h)*D*D+dx,sid>=0,0.).to(tl.float32)
    for i in range(a,b):
        ch=i*H+h;start=ch*64*D
        tl.store(Hs+ch*D*D+dx,st.to(tl.bfloat16))
        k=tl.load(K+(ch//REP)*64*D+t[:,None]*D+d[None,:])
        val=tl.load(V+start+t[:,None]*D+v[None,:]).to(tl.float32)
        inv=tl.load(A+(ch*64+t[:,None])*64+t[None,:])
        g=tl.load(G+ch*64+t);last=tl.load(G+ch*64+63)
        beta=tl.load(B+ch*64+t).to(tl.float32)
        inn=(val-tl.exp(g)[:,None]*_right(k,st,COMP))*beta[:,None]
        z=_right(inv,inn,COMP)
        tl.store(Z+start+t[:,None]*D+v[None,:],z.to(tl.bfloat16))
        st=st*tl.exp(last)+_right(tl.trans(k),z*tl.exp(last-g)[:,None],COMP)

    out=tl.load(Segments+4*seq+3)
    tl.store(Snap+(tl.maximum(out,0)*H+h)*D*D+dx,st,out>=0)

@triton.jit(do_not_specialize=['lo'])
def backward_segments(Q,K,A,G,B,Do,Z,DV,DH,VB,DB,Snap,Segments,lo,H:tl.constexpr,D:tl.constexpr,
             BV:tl.constexpr,COMP:tl.constexpr,REP:tl.constexpr):
    iv,p=tl.program_id(0),tl.program_id(1)
    seq,h=lo+p//H,p%H
    a=tl.load(Segments+seq*4);b=tl.load(Segments+seq*4+1)
    d=tl.arange(0,D);v=iv*BV+tl.arange(0,BV);t=tl.arange(0,64)
    dx=d[:,None]*D+v[None,:]
    out=tl.load(Segments+4*seq+3)
    st=tl.load(Snap+(tl.maximum(out,0)*H+h)*D*D+dx,out>=0,0.)
    for j in range(b-a):
        i=b-1-j;ch=i*H+h;start=ch*64*D
        tl.store(DH+ch*D*D+dx,st.to(tl.bfloat16))
        g=tl.load(G+ch*64+t);last=tl.load(G+ch*64+63);ag=tl.exp(g)
        beta=tl.load(B+ch*64+t).to(tl.float32)
        k=tl.load(K+(ch//REP)*64*D+t[:,None]*D+d[None,:])
        do=tl.load(Do+start+t[:,None]*D+v[None,:]).to(tl.float32)
        dz=tl.load(DV+start+t[:,None]*D+v[None,:]).to(tl.float32)+tl.exp(last-g)[:,None]*_right(k,st,COMP)
        inv=tl.load(A+(ch*64+t[:,None])*64+t[None,:])
        lam=_right(tl.trans(inv),dz,COMP)
        z=tl.load(Z+start+t[:,None]*D+v[None,:]).to(tl.float32)
        tl.store(DB+(ch*(D//BV)+iv)*64+t,tl.sum(z*lam,1)/tl.where(beta>0.,beta,1.))
        vb=lam*beta[:,None]
        tl.store(VB+start+t[:,None]*D+v[None,:],vb.to(tl.bfloat16))
        q=tl.load(Q+(ch//REP)*64*D+t[:,None]*D+d[None,:])
        st=st*tl.exp(last)+(_right(tl.trans(q),do*ag[:,None],COMP)*(D**-.5)
                            -_right(tl.trans(k),vb*ag[:,None],COMP))
    sid=tl.load(Segments+4*seq+2)
    tl.atomic_add(Snap+(tl.maximum(sid,0)*H+h)*D*D+dx,st,sid>=0,sem='relaxed')
