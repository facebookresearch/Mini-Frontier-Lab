# SPDX-License-Identifier: Apache-2.0
"""Full-precision speculative GDN on the Qwen3.5 TP1 layout.

A warp owns contiguous groups of four keys per lane, as in vLLM's
recurrent kernel. This fixes the dot-product reduction order and avoids
repacking state and token vectors inside the verification loop.
"""
from triton.experimental import gluon
import triton.experimental.gluon.language as gl
from triton.experimental.gluon.language._layouts import BlockedLayout, SliceLayout

@gluon.jit
def _v(Q,Key,Value,G,Beta,Out,S,J,Starts,Slots,Acc,SQ:gl.constexpr,SK:gl.constexpr,SV:gl.constexpr,
       RS:gl.constexpr,SS:gl.constexpr,JS:gl.constexpr,H:gl.constexpr,HV:gl.constexpr,K:gl.constexpr,V:gl.constexpr,
       D:gl.constexpr,E:gl.constexpr,BV:gl.constexpr,Layout:gl.constexpr):
    part=gl.program_id(0);nh=gl.program_id(1);r=nh//HV;h=nh%HV;kh=h//(HV//H)
    st=gl.load(Starts+r);end=gl.load(Starts+r+1);p=gl.load(Slots+r*RS).to(gl.int64)
    if st==end or p<0:return
    k=gl.arange(0,K,layout=gl.constexpr(SliceLayout(0,Layout)))
    y=gl.arange(0,BV,layout=gl.constexpr(SliceLayout(1,Layout)))
    v=part*BV+y
    sp=S+p*SS+h*V*K+v[:,None]*K+k[None,:]
    hp=gl.load(sp)
    jp=J+p*JS+(h*(V//BV)+part)*D*E
    num=gl.load(Acc+r)-1
    for j in range(num):
        saved=jp+j*E;k0=gl.load(saved+k);delta=gl.load(saved+K+y);g=gl.load(saved+K+BV)
        hp=gl.fma(delta[:,None],k0[None,:],hp*g)
    for t in range(st,end):
        q=gl.load(Q+t*SQ+kh*K+k).to(gl.float32)
        k0=gl.load(Key+t*SK+kh*K+k).to(gl.float32)
        q=q/gl.sqrt(gl.sum(q*q,0)+1.e-6)*(K**-.5)
        k0=k0/gl.sqrt(gl.sum(k0*k0,0)+1.e-6)
        value=gl.load(Value+t*SV+h*V+v).to(gl.float32)
        beta=gl.load(Beta+t*HV+h).to(gl.float32)
        g=gl.exp(gl.load(G+t*HV+h).to(gl.float32))
        hp*=g
        proj=gl.sum(hp*k0[None,:],1)
        delta=(value-proj)*beta
        hp=gl.fma(delta[:,None],k0[None,:],hp)
        o=gl.sum(hp*q[None,:],1)
        gl.store(Out+(t*HV+h)*V+v,o)
        if t==st:
            gl.store(sp,hp)
        else:
            saved=jp+(t-st-1)*E
            gl.store(saved+k,k0);gl.store(saved+K+y,delta);gl.store(saved+K+BV,g)


def run(q,k,v,g,beta,out,state,journal,starts,slots,accepted):
    heads,K=k.shape[-2:];hv,V=v.shape[-2:];rows=starts.numel()-1
    bv=V//journal.shape[2];nw=2 if rows<=4 else 1
    layout=BlockedLayout([1,4],[1,32],[nw,1],[1,0])
    _v[(V//bv,rows*hv)](q,k,v,g,beta,out,state,journal,starts,slots,accepted,
            q.stride(1),k.stride(1),v.stride(1),
            slots.stride(0),state.stride(0),journal.stride(0),heads,hv,K,V,journal.shape[-2],
            journal.shape[-1],bv,layout,num_warps=nw)
    return out
