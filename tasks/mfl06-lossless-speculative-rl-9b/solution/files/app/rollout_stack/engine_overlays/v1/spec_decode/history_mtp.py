# SPDX-License-Identifier: Apache-2.0
"""GPU-side committed-prefix memory and proposal sampling for HistoryDraft."""
import torch
from torch.nn import functional as F
from vllm.triton_utils import tl, triton

@triton.jit
def _write_history(IDs, Shifted, Pos, Memory, Starts, Take, Slots, Text, Ring, Tags,
                   L:tl.constexpr,W:tl.constexpr,M:tl.constexpr,CH:tl.constexpr):
    row=tl.program_id(0); i=tl.program_id(1)
    first=tl.load(Starts+row); take=tl.load(Take+row)
    ix=first+i; r=tl.load(Slots+row)
    if ix<=take and ix<tl.load(Starts+row+1):
        p=tl.load(Pos+ix).to(tl.int32)
        if p>=0 and p<L:
            tl.store(Text+r*L+p,tl.load(IDs+ix))
            if ix==take and p+1<L:
                tl.store(Text+r*L+p+1,tl.load(Shifted+ix))
            if ix>take-W:
                at=(r*W+p%W)
                m=tl.arange(0,CH)
                tl.store(Ring+at*M+m,tl.load(Memory+ix*M+m,m<M,other=0),m<M)
                tl.store(Tags+at,p)

@triton.jit
def _suffix_scores(Text, Slots, Anchor, Best, L:tl.constexpr, TILES:tl.constexpr, BL:tl.constexpr):
    row=tl.program_id(0); tile=tl.program_id(1)
    # Anchor is the last target input. The newly sampled token is at t.
    t=tl.load(Anchor+row).to(tl.int32)+1; slot=tl.load(Slots+row)
    pos=tile*BL+tl.arange(0,BL)
    text=Text+slot*L
    match=(pos<t)&(t<L)
    length=tl.full((BL,),0,tl.int32)
    if tile*BL<t:
        for k in tl.static_range(8):
            x=tl.load(text+t-k,(t>=k)&(t<L),other=-2)
            y=tl.load(text+pos-k,(pos>=k)&(pos<t)&(pos<L),other=-1)
            match=match & (pos>=k)&(x>=0)&(x==y)
            length+=match.to(tl.int32)
    rank=tl.where(length>0,length*L+pos,-1)
    top=tl.topk(rank,8)
    tl.store(Best+(row*TILES+tile)*8+tl.arange(0,8),top)

@triton.jit
def _integer_draw(Prob,Noise,Stored,Local,Tokens,Vids,Step:tl.constexpr,
                  V:tl.constexpr,N:tl.constexpr,BL:tl.constexpr):
    """Inverse CDF on a 2^24 grid. Store differences of the very same endpoints."""
    r=tl.program_id(0); i=tl.arange(0,BL)
    p=tl.load(Prob+r*V+i,i<V,other=0.).to(tl.float64)
    prefix=tl.cumsum(p,0)
    total=tl.max(prefix,0)
    hi=tl.minimum(16777216.,tl.floor(prefix*(16777216./total)+0.5)).to(tl.int32)
    # Guarantees a terminal endpoint even if the floating point reciprocal rounded down.
    hi=tl.where(i>=V-1,16777216,hi)
    lo=tl.where(i>0,tl.gather(hi,tl.maximum(i-1,0),0),0)
    tl.store(Stored+r*V+i,(hi-lo).to(tl.float32)*(1./16777216.),i<V)
    u=tl.load(Noise+r)
    j=tl.sum(((hi<=u)&(i<V)).to(tl.int32),0)
    tl.store(Local+r,j)
    tl.store(Tokens+r*N+Step,tl.load(Vids+j))

class HistorySampler:
    def __init__(self,draft,proposals,use_cudagraphs,engine):
        self.model=draft; self.student=draft.student; self.proposals=proposals
        self.depth,self.capacity,self.vocab=proposals.probs.shape
        self.use_graphs=use_cudagraphs
        self.window=self.student.window
        self.length=engine.vllm_config.model_config.max_model_len+2
        dev=proposals.probs.device
        self.text=torch.full((self.capacity,self.length),-1,device=dev,dtype=torch.int32)
        self.cache=torch.zeros((self.capacity,self.window,self.student.nh*self.student.hd*2),device=dev,dtype=torch.bfloat16)
        self.tags=torch.full((self.capacity,self.window),-1,device=dev,dtype=torch.int32)
        self.locations={}; self.req=(); self.slots=None
        self.recent=torch.arange(self.window,device=dev)
        self.future=torch.arange(1,self.depth+1,device=dev)
        self.graphs={};self.pool=None

    def request_slots(self,req):
        if self.req==req:return self.slots
        active={r:self.locations[r] for r in req if r in self.locations}
        free=iter(sorted(set(range(self.capacity))-set(active.values())))
        reset=[]
        for r in req:
            if r not in active:
                slot=next(free);active[r]=slot;reset.append(slot)
        dev=self.text.device
        if reset:
            idx=torch.tensor(reset,dtype=torch.long,pin_memory=True).to(dev,non_blocking=True)
            self.text.index_fill_(0,idx,-1);self.tags.index_fill_(0,idx,-1)
        self.slots=torch.tensor([active[r] for r in req],dtype=torch.int32,pin_memory=True).to(dev,non_blocking=True)
        self.req=req;self.locations=active
        return self.slots

    def memory(self,meta,ix,slots,ids,shifted,pos,taps,hidden):
        p=pos[0] if pos.ndim==2 else pos
        inv=self.proposals.inverse_vocab
        v=self.vocab
        def local(ids):
            ix=inv[ids.long().clamp(0,inv.numel()-1)]
            return torch.where((ids>=0)&(ids<inv.numel())&(ix>=0),ix,v)
        mem=self.student.make_memory(self.student.memory_inputs(taps,hidden),local(shifted))
        b=slots.numel();w=self.window;l=self.length
        _write_history[(b,meta.max_query_len)](ids,shifted,p,mem,meta.query_start_loc,ix,slots,self.text,self.cache,self.tags,
                                               l,w,mem.shape[-1],triton.next_power_of_2(mem.shape[-1]))
        anchor=p[ix].contiguous()
        pos=anchor[:,None]-self.recent
        s=slots.long()
        at=s[:,None]*w+pos.remainder(w)
        recent=self.cache.view(-1,mem.shape[-1])[at]
        ok=(self.tags.view(-1)[at]==pos)&(pos>=0)
        tiles=triton.cdiv(l,256)
        best=torch.empty((b,tiles*8),device=ids.device,dtype=torch.int32)
        _suffix_scores[(b,tiles)](self.text,slots,anchor,best,l,tiles,256)
        top=best.topk(8,dim=-1).values
        starts=top.clamp_min(0).remainder(l)
        ends=starts[:,:,None]+self.future
        raw=self.text.view(-1)[s[:,None,None]*l+ends.clamp(max=l-1)]
        candidates=torch.where((top[:,:,None]>=0)&(ends<=anchor[:,None,None]+1),local(raw),v)
        nmatch=(top.clamp_min(0)//l).float()
        dist=(anchor[:,None]+1-starts).float().clamp_min_(1).log_()
        return recent,ok,candidates,nmatch,dist

    def path(self,h,z,f,latest,recent,ok,ptr,nmatch,dist,stochastic):
        m=self.student
        ctx=m.initial(h,z,f,latest)
        kv=m.keys_values(recent)
        state=ctx
        native=F.linear(z,self.model.draft_head.weight)
        b=h.shape[0];V=self.vocab;D=self.depth
        ids=self.model.draft_vocab_ids
        tokens=torch.zeros((b,D),device=z.device,dtype=ids.dtype)
        # One independent, uniform *integer* per node of the proposal path.
        noise=torch.randint(1<<24,(D,b),dtype=torch.int32,device=h.device) if stochastic else None
        local=latest
        alive=nmatch>0
        for d in range(self.horizon):
            if d:state=m.step(state,ctx,local,d-1,kv,ok)
            cand=ptr[:,:,d]
            scores,g,weights=m.scores(state,native,d,cand,alive,nmatch,dist)
            q=scores.float().softmax(-1)*(1.-g[:,None])
            q.scatter_add_(1,cand.clamp(max=V-1),weights)
            if stochastic:
                local=torch.empty_like(latest)
                _integer_draw[(b,)](q,noise[d],self.proposals.probs[d],local,tokens,ids,d,V,D,
                                    triton.next_power_of_2(V),num_warps=16)
            else:
                local=q.argmax(-1);tokens[:,d]=ids[local]
            alive=alive & (cand==local[:,None])
        return tokens

    def __call__(self,engine,hidden,z,feat,next_ids,token_ids,ix,meta):
        req=self.proposals.req_ids
        slots=self.request_slots(req)
        args=self.memory(meta,ix,slots,token_ids,engine.input_ids[:token_ids.numel()],
                         engine._get_positions(token_ids.numel()),feat,engine.hidden_states[:token_ids.numel()])
        v=self.vocab;inv=self.proposals.inverse_vocab
        loc=inv[next_ids.long().clamp(0,inv.numel()-1)]
        latest=torch.where((next_ids>=0)&(next_ids<inv.numel())&(loc>=0),loc,v)
        inputs=(hidden,z,feat[ix],latest,*args)
        self.horizon=min(self.depth,getattr(engine.runner,'_proposal_horizon',self.depth))
        self.proposals.drawn_depth=self.horizon
        stochastic=self.proposals.stochastic
        if not self.use_graphs or not stochastic:
            return self.path(*inputs,stochastic)
        b=slots.numel();size=min(self.capacity,1<<(b-1).bit_length())
        key=(size,self.horizon)
        if key not in self.graphs:
            buf=tuple(x.new_zeros((size,*x.shape[1:])) for x in inputs)
            from .history_kernels import fast_path
            fast_path(self,*buf)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,pool=self.pool):
                tokens=fast_path(self,*buf)
            self.pool=graph.pool()
            self.graphs[key]=buf,tokens,graph
        buf,tokens,g=self.graphs[key]
        for dst,src in zip(buf,inputs):dst[:b].copy_(src)
        g.replay()
        return tokens[:b].clone()
