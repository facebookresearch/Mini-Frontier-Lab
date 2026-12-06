# SPDX-License-Identifier: Apache-2.0
"""Proposal-only reads of the target's already-computed, committed GDN memory.
Neither the base state nor its speculative journal is mutated."""
import torch
from vllm.triton_utils import tl,triton
LAYERS=(1,5,10,17,22,29)
@triton.jit
def _project(Base,Journal,Slots,Starts,Take,PK,PV,Mat,Sc,
             SS:tl.constexpr,JS:tl.constexpr,RS:tl.constexpr,DEPTH:tl.constexpr,
             ENTRY:tl.constexpr,BV:tl.constexpr,LAYER:tl.constexpr,OFFSET:tl.constexpr):
    r=tl.program_id(0);j=tl.program_id(1);h=OFFSET+4*j;slot=tl.load(Slots+r*RS).to(tl.int64)
    i=tl.arange(0,128);d=tl.arange(0,16)
    m=tl.full((16,16),0.,tl.float32)
    if slot>=0:
        # S maps a normalized query (key coordinates) to value coordinates.
        S=tl.load(Base+slot*SS+h*128*128+i[:,None]*128+i[None,:]).to(tl.bfloat16)
        k=tl.load(PK+((LAYER*8+j)*128+i[:,None])*16+d[None,:]).to(tl.bfloat16)
        v=tl.load(PV+((LAYER*8+j)*128+i[:,None])*16+d[None,:]).to(tl.bfloat16)
        m=tl.dot(tl.trans(v),tl.dot(S,k).to(tl.bfloat16))
        jp=Journal+slot*JS+h*(128//BV)*DEPTH*ENTRY
        accepted=tl.minimum(tl.maximum(tl.load(Take+r)-tl.load(Starts+r),0),DEPTH)
        for t in range(accepted):
            key=tl.load(jp+t*ENTRY+i)
            delta=tl.load(jp+(i//BV)*DEPTH*ENTRY+t*ENTRY+128+i%BV)
            decay=tl.load(jp+t*ENTRY+128+BV)
            kc=tl.sum(k.to(tl.float32)*key[:,None],0)
            vc=tl.sum(v.to(tl.float32)*delta[:,None],0)
            m=tl.fma(vc[:,None],kc[None,:],m*decay)
    rms=tl.sqrt(tl.sum(tl.sum(m*m,1),0)/256.+1.e-10)
    at=r*48+8*LAYER+j
    tl.store(Mat+at*256+d[:,None]*16+d[None,:],m/rms)
    tl.store(Sc+at,tl.log(rms))

def project_committed(sampler,engine,meta,ix):
    dev=ix.device;b=ix.numel();net=sampler.student.policy_memory
    if not hasattr(sampler,'_linear_state_layers'):
        static=engine.runner.compilation_config.static_forward_context
        layers=[]
        for n in LAYERS:
            matches=[(k,v) for k,v in static.items() if k.endswith(f'layers.{n}.linear_attn')]
            if len(matches)!=1:raise RuntimeError(f'cannot locate unique policy GDN layer {n}')
            layers.append(matches[0])
        sampler._linear_state_layers=layers
    matrices=torch.empty((b,48,16,16),dtype=torch.bfloat16,device=dev)
    scale=torch.empty((b,48),dtype=torch.bfloat16,device=dev)
    metadata=getattr(engine.runner,'_proposal_state_metadata',None)
    if not isinstance(metadata,dict):
        return matrices.zero_(),scale.fill_(-3.)
    for i,(name,module) in enumerate(sampler._linear_state_layers):
        a=metadata[name]
        if a.num_prefills or a.num_decodes or a.num_spec_decodes!=b:
            return matrices.zero_(),scale.fill_(-3.)
        _,state,journal=module.kv_cache[0]
        rows=a.spec_state_indices_tensor
        _project[(b,8)](state,journal,rows,meta.query_start_loc,ix,net.basis_k,net.basis_v,matrices,scale,
                       state.stride(0),journal.stride(0),rows.stride(0),journal.shape[-2],
                       journal.shape[-1],128//journal.shape[2],i,(3*LAYERS[i])%4,num_warps=4)
    return matrices,scale
