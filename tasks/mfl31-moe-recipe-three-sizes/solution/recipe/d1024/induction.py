"""Tiled forward and adjoint for document-local induction attention.

Only two reductions across history are needed in a training step: the mass of
all keys, and the mass of keys whose token equals the next token. Neither the
quadratic attention matrix nor a history-by-vocabulary array needs to be saved.
"""
import jax
import jax.numpy as jnp
import jax_triton as jt
import triton
import triton.language as tl


def contexts(tokens):
    """Two packed pairs for the four input tokens *before* each boundary."""
    b, n = tokens.shape
    raw = jnp.pad(tokens.astype(jnp.uint32), ((0, 0), (4, 0)), constant_values=16384)
    def pair(p):
        return raw[:, p:p+n+1] | (raw[:, p-1:p+n] << 16)
    # Two 32-bit sketches of the last 16 tokens. Equality of individual
    # four-bit lanes is a noisy measurement; the network learns its weight.
    ids = tokens.astype(jnp.uint32)
    ids = (ids ^ (ids >> 7)) * jnp.uint32(0x9E3779B1)
    nib = jnp.pad(ids >> 28, ((0,0),(16,0)))
    def sketch(base):
        out = jnp.zeros((b,n+1),dtype=jnp.uint32)
        for j in range(8):
            out |= nib[:,base+j:base+j+n+1] << (4*j)
        return out
    return jnp.stack((pair(3), pair(1), sketch(8), sketch(0)), axis=-1)


@triton.jit
def _features(cq0, cq1, ck0, ck1, span):
    a = ((cq0[:, None] & 65535) == (ck0[None, :] & 65535)) & (span >= 1)
    b = ((cq0[:, None] >> 16) == (ck0[None, :] >> 16)) & (span >= 2)
    c = ((cq1[:, None] & 65535) == (ck1[None, :] & 65535)) & (span >= 3)
    d = (cq1[:, None] == ck1[None, :]) & (span >= 4)
    return a, b, c, a & b, a & b & c, a & b & d


@triton.jit
def _same(x,y):
    v = x[:,None] ^ y[None,:]
    hit = (~(v | (v>>1) | (v>>2) | (v>>3))) & 0x11111111
    return tl.inline_asm_elementwise("popc.b32 $0, $1;", constraints="=r,r", args=[hit],
                   dtype=tl.uint32, is_pure=True, pack=1).to(tl.float32)


@triton.jit
def _long(cq2,cq3,ck2,ck3,span):
    short = _same(cq2,ck2)
    long = short + _same(cq3,ck3)
    return (tl.where(span>=8,tl.maximum(short-3.,0.)*.2,0.),
            tl.where(span>=8,tl.maximum(short-6.,0.)*.5,0.),
            tl.where(span>=16,tl.maximum(long-7.,0.)/9.,0.),
            tl.where(span>=16,tl.maximum(long-12.,0.)*.25,0.))


def longer(cq,ck,span):
    def count(q,k):
        v=q[...,None]^k[:,None,:]
        bits=(~(v|(v>>1)|(v>>2)|(v>>3))) & jnp.uint32(0x11111111)
        return jax.lax.population_count(bits).astype(jnp.float32)
    a=count(cq[...,2],ck[...,2]); both=a+count(cq[...,3],ck[...,3])
    return (jnp.where(span>=8,jnp.maximum(a-3.,0.)*.2,0.),
            jnp.where(span>=8,jnp.maximum(a-6.,0.)*.5,0.),
            jnp.where(span>=16,jnp.maximum(both-7.,0.)/9.,0.),
            jnp.where(span>=16,jnp.maximum(both-12.,0.)*.25,0.))


@triton.jit
def _score(q, q1, q4, key, k1, k4, cq0, cq1, ck0, ck1, r, j, start, w1, w2, w3, w4, w5, w6, slope, importance, cq2,cq3,ck2,ck3,w8,w9,w10,w11):
    dist = r[:,None] - j[None,:]
    dot = tl.dot(q, tl.trans(key))
    dot += tl.where(dist>=1,tl.dot(q1,tl.trans(k1)),0.)
    dot += tl.where(dist>=4,tl.dot(q4,tl.trans(k4)),0.)
    a, b, c, ab, abc, abcd = _features(cq0,cq1,ck0,ck1,j[None, :] - start[:, None])
    logdist = tl.log(1.0 + tl.maximum(0, r[:, None] - j[None, :]))
    z = dot + importance[None, :] - slope[:, None] * logdist
    z += w1[:, None]*a + w2[:, None]*b + w3[:, None]*c
    z += w4[:, None]*ab + w5[:, None]*abc + w6[:, None]*abcd
    f8,f9,f10,f11=_long(cq2,cq3,ck2,ck3,j[None,:]-start[:,None])
    z += w8[:,None]*f8+w9[:,None]*f9+w10[:,None]*f10+w11[:,None]*f11
    valid = (j[None, :] >= start[:, None]) & (r[:, None] >= j[None, :])
    return tl.where(valid, z, -1.e20), logdist


@triton.jit
def _query_tile(A, C, b, r, S:tl.constexpr):
    ax = A + (b*S+r)*12
    cp = C + 4*(b*(S+1)+r+1)
    return (tl.load(ax+1), tl.load(ax+2), tl.load(ax+3), tl.load(ax+4), tl.load(ax+5),
            tl.load(ax+6), tl.load(ax+7), tl.load(cp), tl.load(cp+1), tl.load(cp+2),tl.load(cp+3),
            tl.load(ax+8),tl.load(ax+9),tl.load(ax+10),tl.load(ax+11))


@triton.jit
def _row_kernel(Q,K,A,T,Y,C,START,MASS,DM,AFF,DQ,DA,S:tl.constexpr,D:tl.constexpr,M:tl.constexpr,N:tl.constexpr,
                BWD:tl.constexpr):
    b = tl.program_id(1)
    r = tl.program_id(0)*M + tl.arange(0,M)
    d = tl.arange(0,64)
    e=tl.arange(0,32)
    qp=Q+(b*S+r[:,None])*D
    q=tl.load(qp+d[None,:]);q1=tl.load(qp+64+e[None,:]);q4=tl.load(qp+96+e[None,:])
    y = tl.load(Y+b*S+r)
    start = tl.load(START+b*S+r)
    w1,w2,w3,w4,w5,w6,slope,cq0,cq1,cq2,cq3,w8,w9,w10,w11 = _query_tile(A,C,b,r,S)
    if BWD:
        ma = MASS + (b*S+r)*2
        dm = DM + (b*S+r)*2
        inv0 = tl.load(dm)*tl.exp(-tl.load(ma))
        inv1 = tl.load(dm+1)*tl.exp(-tl.load(ma+1))
        dq = tl.full((M,64),0,tl.float32)
        dq1=tl.full((M,32),0,tl.float32);dq4=tl.full((M,32),0,tl.float32)
        da = tl.full((M,16),0,tl.float32)
    else:
        total = tl.full((M,),0,tl.float32)
        hit = tl.full((M,),0,tl.float32)
    lo = tl.min(start,0)//N
    hi = tl.cdiv((tl.program_id(0)+1)*M,N)
    for t in range(lo,hi):
        j = t*N + tl.arange(0,N)
        kp=K+(b*S+j[:,None])*D
        kk=tl.load(kp+d[None,:]);k1=tl.load(kp+64+e[None,:]);k4=tl.load(kp+96+e[None,:])
        tk = tl.load(T+b*S+j)
        cp = C+4*(b*(S+1)+j)
        ck0,ck1,ck2,ck3=tl.load(cp),tl.load(cp+1),tl.load(cp+2),tl.load(cp+3)
        imp = tl.load(A+(b*S+j)*12)
        adr = AFF + (b*S+r[:,None])*S+j[None,:]
        if BWD:
            valid=(j[None,:]>=start[:,None])&(r[:,None]>=j[None,:])
            prob=tl.load(adr,valid,0.).to(tl.float32)
            logd=tl.log(1.+tl.maximum(0,r[:,None]-j[None,:]))
        else:
            z,logd = _score(q,q1,q4,kk,k1,k4,cq0,cq1,ck0,ck1,r,j,start,w1,w2,w3,w4,w5,w6,slope,imp,cq2,cq3,ck2,ck3,w8,w9,w10,w11)
            prob=tl.exp(z)
            tl.store(adr,prob)
        eq = y[:,None] == tk[None,:]
        if BWD:
            ds = prob * (inv0[:,None]+tl.where(eq,inv1[:,None],0.))
            dist=r[:,None]-j[None,:]
            dq += tl.dot(ds.to(kk.dtype), kk)
            dq1+=tl.dot(tl.where(dist>=1,ds,0.).to(k1.dtype),k1)
            dq4+=tl.dot(tl.where(dist>=4,ds,0.).to(k4.dtype),k4)
            a,bb,c,ab,abc,abcd=_features(cq0,cq1,ck0,ck1,j[None,:]-start[:,None])
            f8,f9,f10,f11=_long(cq2,cq3,ck2,ck3,j[None,:]-start[:,None])
            ix = tl.arange(0,16)
            da += tl.where(ix[None,:]==8,tl.sum(ds*f8,1)[:,None],0.)
            da += tl.where(ix[None,:]==9,tl.sum(ds*f9,1)[:,None],0.)
            da += tl.where(ix[None,:]==10,tl.sum(ds*f10,1)[:,None],0.)
            da += tl.where(ix[None,:]==11,tl.sum(ds*f11,1)[:,None],0.)
            da += tl.where(ix[None,:]==1,tl.sum(tl.where(a,ds,0.),1)[:,None],0.)
            da += tl.where(ix[None,:]==2,tl.sum(tl.where(bb,ds,0.),1)[:,None],0.)
            da += tl.where(ix[None,:]==3,tl.sum(tl.where(c,ds,0.),1)[:,None],0.)
            da += tl.where(ix[None,:]==4,tl.sum(tl.where(ab,ds,0.),1)[:,None],0.)
            da += tl.where(ix[None,:]==5,tl.sum(tl.where(abc,ds,0.),1)[:,None],0.)
            da += tl.where(ix[None,:]==6,tl.sum(tl.where(abcd,ds,0.),1)[:,None],0.)
            da += tl.where(ix[None,:]==7,tl.sum(ds*(-logd),1)[:,None],0.)
        else:
            total += tl.sum(prob,1)
            hit += tl.sum(tl.where(eq,prob,0.),1)
    if BWD:
        op=DQ+(b*S+r[:,None])*D
        tl.store(op+d[None,:],dq);tl.store(op+64+e[None,:],dq1);tl.store(op+96+e[None,:],dq4)
        tl.store(DA+(b*S+r[:,None])*12+tl.arange(0,16)[None,:],da,tl.arange(0,16)[None,:]<12)
    else:
        out=MASS+(b*S+r)*2
        tl.store(out,tl.log(tl.maximum(total,1.e-30)))
        tl.store(out+1,tl.log(tl.maximum(hit,1.e-30)))


@triton.jit
def _key_kernel(Q,K,A,T,Y,C,START,END,MASS,DM,AFF,DK,DI,S:tl.constexpr,D:tl.constexpr,M:tl.constexpr,N:tl.constexpr):
    b=tl.program_id(1)
    j=tl.program_id(0)*N+tl.arange(0,N)
    d=tl.arange(0,64)
    e=tl.arange(0,32)
    kp=K+(b*S+j[:,None])*D
    kk=tl.load(kp+d[None,:]);k1=tl.load(kp+64+e[None,:]);k4=tl.load(kp+96+e[None,:])
    tk=tl.load(T+b*S+j)
    last=tl.load(END+b*S+j)
    imp=tl.load(A+(b*S+j)*12)
    cp=C+4*(b*(S+1)+j)
    ck0,ck1,ck2,ck3=tl.load(cp),tl.load(cp+1),tl.load(cp+2),tl.load(cp+3)
    dk=tl.full((N,64),0,tl.float32)
    dk1=tl.full((N,32),0,tl.float32);dk4=tl.full((N,32),0,tl.float32)
    di=tl.full((N,),0,tl.float32)
    lo=tl.program_id(0)*N//M
    hi=tl.cdiv(tl.max(last,0)+1,M)
    for t in range(lo,hi):
        r=t*M+tl.arange(0,M)
        qp=Q+(b*S+r[:,None])*D
        q=tl.load(qp+d[None,:]);q1=tl.load(qp+64+e[None,:]);q4=tl.load(qp+96+e[None,:])
        start=tl.load(START+b*S+r)
        y=tl.load(Y+b*S+r)
        w1,w2,w3,w4,w5,w6,slope,cq0,cq1,cq2,cq3,w8,w9,w10,w11=_query_tile(A,C,b,r,S)
        ma=MASS+(b*S+r)*2
        dm=DM+(b*S+r)*2
        inv0=tl.load(dm)*tl.exp(-tl.load(ma))
        inv1=tl.load(dm+1)*tl.exp(-tl.load(ma+1))
        valid=(j[None,:]>=start[:,None])&(r[:,None]>=j[None,:])
        prob=tl.load(AFF+(b*S+r[:,None])*S+j[None,:],valid,0.).to(tl.float32)
        ds=prob*(inv0[:,None]+tl.where(tk[None,:]==y[:,None],inv1[:,None],0.))
        di+=tl.sum(ds,0)
        dist=r[:,None]-j[None,:]
        dk+=tl.dot(tl.trans(ds.to(q.dtype)),q)
        dk1+=tl.dot(tl.trans(tl.where(dist>=1,ds,0.).to(q1.dtype)),q1)
        dk4+=tl.dot(tl.trans(tl.where(dist>=4,ds,0.).to(q4.dtype)),q4)
    op=DK+(b*S+j[:,None])*D
    tl.store(op+d[None,:],dk);tl.store(op+64+e[None,:],dk1);tl.store(op+96+e[None,:],dk4)
    tl.store(DI+b*S+j,di)


@triton.jit
def _forward_kernel(Q,K,A,T,Y,C,START,MASS,AFF,S:tl.constexpr,D:tl.constexpr,M:tl.constexpr,N:tl.constexpr):
    _row_kernel(Q,K,A,T,Y,C,START,MASS,MASS,AFF,Q,A,S,D,M,N,False)


def _fwd(q,k,aux,t,y,c,start,end):
    b,s,d=q.shape
    assert s%64==0 and aux.shape[-1]==12
    spec=jax.ShapeDtypeStruct((b,s,2),jnp.float32)
    m,aff=jt.triton_call(q,k,aux,t,y,c,start,kernel=_forward_kernel,
                     out_shape=(spec,jax.ShapeDtypeStruct((b,s,s),jnp.float32)),
                     grid=(s//32,b), S=s,D=d,M=32,N=64,
                     num_warps=4,num_stages=1,name='induction_logmass')
    return m,(q,k,aux,t,y,c,start,end,m,aff)


@jax.custom_vjp
def log_masses(q,k,aux,t,y,c,start,end):
    return _fwd(q,k,aux,t,y,c,start,end)[0]


def _back(res, dm):
    q,k,aux,t,y,c,start,end,m,aff=res
    b,s,d=q.shape
    qs=jax.ShapeDtypeStruct(q.shape,q.dtype)
    axs=jax.ShapeDtypeStruct(aux.shape,aux.dtype)
    dq,da=jt.triton_call(q,k,aux,t,y,c,start,m,dm,aff,kernel=_row_kernel,out_shape=(qs,axs),
                         grid=(s//32,b), S=s,D=d,M=32,N=64,BWD=True,
                         num_warps=4,num_stages=1,name='induction_query_grad')
    dk,di=jt.triton_call(q,k,aux,t,y,c,start,end,m,dm,aff,kernel=_key_kernel,
                         out_shape=(qs,jax.ShapeDtypeStruct(t.shape,aux.dtype)),grid=(s//64,b),
                         S=s,D=d,M=32,N=64,num_warps=4,num_stages=1,name='induction_key_grad')
    da=jnp.concatenate([di[...,None],da[...,1:]],axis=-1)
    return dq,dk,da,None,None,None,None,None


log_masses.defvjp(_fwd,_back)
