# SPDX-License-Identifier: Apache-2.0
"""Dynamic suffix retrieval in the proposal path. Physical policy KV is never touched."""
import torch
from torch.nn import functional as F
from vllm.triton_utils import tl, triton
from .history_mtp import HistorySampler, _integer_draw
from .history_kernels import _entry, _pick
from .mtp_continuation import _gated, _rms_norm

@triton.jit
def _store(IDs,Next,Pos,Mem,Starts,Take,Slots,Text,Bank,Live,L:tl.constexpr,H:tl.constexpr,D:tl.constexpr):
    r=tl.program_id(0);j=tl.program_id(1);a=tl.load(Starts+r);e=tl.load(Take+r);ix=a+j
    if ix<=e and ix<tl.load(Starts+r+1):
        p=tl.load(Pos+ix).to(tl.int32);s=tl.load(Slots+r)
        if p>=0 and p<L:
            pos=s*L+p
            tl.store(Text+pos,tl.load(IDs+ix))
            if ix==e and p+1<L:tl.store(Text+pos+1,tl.load(Next+ix))
            h=tl.arange(0,2*H);k=tl.arange(0,D)
            m=tl.load(Mem+(ix*(2*H)+h[:,None])*D+k[None,:]).to(tl.float32)
            m=tl.where(h[:,None]<H,m*tl.rsqrt(tl.sum(m*m,1)[:,None]/D+1.e-6),m)
            tl.store(Bank+(pos*(2*H)+h[:,None])*D+k[None,:],tl.minimum(448.,tl.maximum(-448.,m)))
            tl.store(Live+pos,1)

@triton.jit
def _index(Text,Hash,Pos,Starts,Take,Slots,L:tl.constexpr,NB:tl.constexpr,BL:tl.constexpr):
    r=tl.program_id(0);i=tl.program_id(1)*BL+tl.arange(0,BL)
    ix=tl.load(Starts+r)+i;end=tl.minimum(tl.load(Take+r)+1,tl.load(Starts+r+1))
    pos=tl.load(Pos+ix,ix<end,other=-1).to(tl.int32);slot=tl.load(Slots+r)
    valid=(ix<end)&(pos>=0)&(pos<L)
    h=tl.full((BL,),2166136261,tl.uint32)
    for k in tl.static_range(8):
        x=tl.load(Text+slot*L+pos-k,valid&(pos>=k),other=-1)
        valid=valid & (x>=0)
        h=(h^(x+1).to(tl.uint32))*16777619
        if k<4 or k==5 or k==7:
            n=k if k<4 else (4 if k==5 else 5)
            bucket=((h^(h>>16)) & (NB-1)).to(tl.int32)
            offset=((slot*6+n)*NB+bucket)*8
            # Insertion into eight descending places. Each atomic displaces
            # exactly the smaller endpoint, even if several new tokens share
            # the same n-gram during a prefill.
            pending=pos
            write=valid
            for place in tl.static_range(8):
                old=tl.atomic_max(Hash+offset+place,pending,mask=write,sem="relaxed")
                write=write & (old>=0) & (old!=pending)
                pending=tl.minimum(old,pending)

@triton.jit
def _retrieve(Text,Hash,Slots,Anchor,Tokens,Near,Lens,Dist,Local,Valid,Inv,
              L:tl.constexpr,NB:tl.constexpr,D:tl.constexpr,STEP:tl.constexpr,V:tl.constexpr,VFULL:tl.constexpr):
    r=tl.program_id(0);slot=tl.load(Slots+r);a=tl.load(Anchor+r).to(tl.int32);t=a+1
    idx=tl.arange(0,64);lane=idx%8
    h=tl.full((),2166136261,tl.uint32)
    ends=tl.full((64,),-1,tl.int32)
    for k in tl.static_range(8):
        if k<STEP:x=tl.load(Tokens+r*D+STEP-1-k).to(tl.int32)
        else:x=tl.load(Text+slot*L+t+STEP-k,(t+STEP-k>=0)&(t+STEP-k<L),other=-2)
        h=(h^(x+1).to(tl.uint32))*16777619
        if k<4 or k==5 or k==7:
            n=k if k<4 else (4 if k==5 else 5)
            b=((h^(h>>16)) & (NB-1)).to(tl.int32)
            u=tl.load(Hash+((slot*6+n)*NB+b)*8+lane)
            ends=tl.where(idx//8==n,u,ends)
    live=(ends>=0)&(ends<t)&(idx<48)
    length=tl.full((64,),0,tl.int32)
    for k in tl.static_range(8):
        if k<STEP:x=tl.load(Tokens+r*D+STEP-1-k).to(tl.int32)
        else:x=tl.load(Text+slot*L+t+STEP-k,(t+STEP-k>=0)&(t+STEP-k<L),other=-2)
        y=tl.load(Text+slot*L+ends-k,(ends>=k)&(ends<t),other=-1)
        live=live&(x==y)&(x>=0)
        length+=live.to(tl.int32)
    scores=tl.sort(tl.where(length>0,length*L+ends,-1),descending=True)
    other=tl.gather(scores,tl.maximum(idx-1,0),0)
    best=tl.topk(tl.where((idx==0)|(scores!=other),scores,-1),8)
    u=tl.maximum(best,0)%L;n=tl.maximum(best,0)//L
    tok=tl.load(Text+slot*L+u+1,(best>=0)&(u+1<L),other=-1)
    local=tl.load(Inv+tok,(tok>=0)&(tok<VFULL),other=-1)
    j=tl.arange(0,8)
    tl.store(Near+r*8+j,u)
    tl.store(Lens+r*8+j,n.to(tl.float32))
    tl.store(Dist+r*8+j,tl.log(tl.maximum(1,t+STEP-u).to(tl.float32)))
    tl.store(Local+r*8+j,tl.where(local>=0,local,V))
    tl.store(Valid+r*8+j,best>=0)

@triton.jit
def _attn(Q,Bank,Live,Slots,Anchor,Near,Nmatch,Dist,Rel,Rbias,Slopes,GB,NB,NG,NP,NSC,NF,Out,
          L:tl.constexpr,W:tl.constexpr,R:tl.constexpr,H:tl.constexpr,D:tl.constexpr,GL:tl.constexpr,NS:tl.constexpr,STEP:tl.constexpr,BL:tl.constexpr):
    row=tl.program_id(0);head=tl.program_id(1);slot=tl.load(Slots+row);a=tl.load(Anchor+row).to(tl.int32)
    j=tl.arange(0,BL);k=tl.arange(0,D)
    i=j-W
    prev=tl.load(Near+8*row+i//R,(i>=0)&(i<8*R),other=0)
    n=tl.load(Nmatch+8*row+i//R,(i>=0)&(i<8*R),other=0.)
    ld=tl.load(Dist+8*row+i//R,(i>=0)&(i<8*R),other=0.)
    p=tl.where(j<W,a-j,prev+i%R-1)
    valid=(p>=0)&(p<=a)&(p<L)&((j<W)|((i<8*R)&(n>0)))
    if GL>0:
        idx=j-W-8*R
        pg=tl.where(idx<GL,idx,GL+((idx-GL)*tl.maximum(a+1-GL,0))//GL)
        gv=(idx>=0)&(idx<2*GL)&(pg>=0)&(pg<=a-W)&(pg<L)
        p=tl.where(idx>=0,pg,p)
        valid=tl.where(idx>=0,gv,valid)
    if NS:
        sj=j-W-8*R-2*GL
        neighbor=tl.load(NP+row*16+sj//NS,(sj>=0)&(sj<16*NS),other=-1)
        sp=neighbor+STEP+sj%NS-1
        sv=(neighbor>=0)&(sp>=0)&(sp<=a)&(sp<L)&(sj<16*NS)
        p=tl.where(sj>=0,sp,p);valid=tl.where(sj>=0,sv,valid)
    valid=tl.load(Live+slot*L+p,valid,other=0).to(tl.int1)&valid
    keyp=Bank+((slot*L+p[:,None])*(2*H)+head)*D+k[None,:]
    key=tl.load(keyp,valid[:,None],other=0.).to(tl.float32)
    query=tl.load(Q+(row*H+head)*D+k).to(tl.float32)
    query=query*tl.rsqrt(tl.sum(query*query,0)/D+1.e-6)
    logit=tl.sum(key*query[None,:],1)*D**-.5
    bias1=tl.load(Rel+head*W+j,j<W,other=0.).to(tl.float32)
    bias2=tl.load(Rbias+head*R+(i%R),i>=0,other=0.).to(tl.float32)
    bias2+=n*tl.load(Slopes+head*2)+ld*tl.load(Slopes+head*2+1)
    bias=tl.where(j<W,bias1,bias2)
    if GL>0:
        bias=tl.where(j>=W+8*R,tl.load(GB+head*2+(j>=W+8*R+GL).to(tl.int32)),bias)
    if NS:
        valid_s=(sj>=0)&(sj<16*NS)
        sc=tl.load(NSC+row*16+sj//NS,valid_s,other=0.).to(tl.float32)
        run=tl.load(NF+row*16+sj//NS,valid_s,other=0.).to(tl.float32)
        nb=tl.load(NB+(head*2+(sj//(8*NS)))*NS+sj%NS,valid_s,other=0.).to(tl.float32)
        nb+=tl.load(NG+head*2)*(sc-520.)/96.+tl.load(NG+head*2+1)*run
        bias=tl.where(sj>=0,nb,bias)
    logit=tl.where(valid,logit+bias,-1.e6)
    aexp=tl.where(valid,tl.exp(logit-tl.max(logit,0)),0.)
    weight=aexp/tl.maximum(tl.sum(aexp,0),1.e-20)
    value=tl.load(keyp+H*D,valid[:,None],other=0.).to(tl.float32)
    tl.store(Out+(row*H+head)*D+k,tl.sum(value*weight[:,None],0))

class SearchSampler(HistorySampler):
    def __init__(self,draft,proposals,use_cudagraphs,engine):
        # Own speculative scratch only. It can be dropped and rebuilt after engine sleep.
        self.model=draft;self.student=draft.student;self.proposals=proposals
        self.depth,self.capacity,self.vocab=proposals.probs.shape
        cfg = draft.vllm_config.speculative_config.draft_model_config.hf_text_config
        self.weight_bits = getattr(draft.vllm_config.speculative_config, "mtp_proposal_bits", 0)
        self.echo=None
        if self.student.echo is not None and self.vocab==16384 and self.student.calibration is None:
            from .echo_memory import EchoMemory
            self.echo=EchoMemory(self)
        self.window=self.student.window;self.use_graphs=use_cudagraphs
        self.length=engine.vllm_config.model_config.max_model_len+2
        dev=proposals.probs.device;c=self.capacity;l=self.length;self.buckets=8192
        self.text=torch.empty((c,l),device=dev,dtype=torch.int32)
        self.tags=torch.empty((c,l),device=dev,dtype=torch.uint8)
        self.cache=torch.empty((c,l,2*self.student.nh*self.student.hd),device=dev,dtype=torch.float8_e4m3fn)
        if self.student.neighbor_span:
            self.signatures=torch.empty((c,l,8),device=dev,dtype=torch.int32)
        self.index=torch.empty((c,6,self.buckets,8),device=dev,dtype=torch.int32)
        self.locations={};self.req=();self.slots=None;self.graphs={};self.pool=None

    def request_slots(self,req):
        if self.req==req:return self.slots
        active={r:self.locations[r] for r in req if r in self.locations}
        free=iter(sorted(set(range(self.capacity))-set(active.values())))
        reset=[]
        for r in req:
            if r not in active:
                active[r]=next(free);reset.append(active[r])
        if reset:
            ix=torch.tensor(reset,dtype=torch.long,pin_memory=True).to(self.text.device,non_blocking=True)
            if self.echo is not None:self.echo.reset(ix)
            self.text.index_fill_(0,ix,-1);self.tags.index_fill_(0,ix,0);self.index.index_fill_(0,ix,-1)
        self.slots=torch.tensor([active[r] for r in req],dtype=torch.int32,pin_memory=True).to(self.text.device,non_blocking=True)
        self.req=req;self.locations=active
        return self.slots

    def _prepare_projection_weights(self):
        # The packed checkpoint already holds the calibrated merged matrices.
        # Load them directly: materializing the large BF16 merges here would
        # add temporary memory during the first rollout on every worker.
        m=self.student;v=self.vocab;bits=self.weight_bits
        packed=m.packed if bits==4 else None
        if bits:
            from .proposal_linear import GroupLinear
        def projection(name, make_weight):
            if packed is not None and name in packed:
                return GroupLinear.from_checkpoint(packed[name])
            weight=make_weight()
            return GroupLinear(weight,bits) if bits else weight
        def readout(delta=None):
            h=m.head.weight
            out=h.new_zeros((v+128,h.shape[1]))
            out[:v].copy_(h if delta is None else delta.head.merge(h))
            out[v:v+96].copy_(m.ptr_q.weight)
            out[v+96:v+97].copy_(m.ptr_gate.weight)
            if m.calibration is not None:
                out[v+97:v+115].copy_(m.calibration.project.weight)
            return out
        self.projected_tokens=F.linear(m.embed.weight,m.token_proj.weight)
        if m.deltas is None:
            self.readout=projection("readout",readout)
        else:
            self.depth_matrices=[]
            for j,delta in enumerate(m.deltas):
                first=m.blocks_at(0 if j==0 else 1)[0]
                up=projection(f"gate{j}",lambda:delta.gate_up.merge(first.gate_up.weight))
                head=projection(f"head{j}",lambda:readout(delta))
                self.depth_matrices.append((up,delta.down.merge(first.down.weight),head))
        if bits:
            self._q_native=projection("native",lambda:self.model.draft_head.weight)
            self._q_gates={}
            for j,bl in enumerate((*m.blocks,m.anchor_block,m.early_block)):
                if bl is None or bl.gate_up.weight.numel()<16_000_000:continue
                # A depth-specific gate overrides the first block in every step.
                if m.deltas is not None and (bl is m.blocks[0] or bl is m.early_block):continue
                name="anchor" if bl is m.anchor_block else "shared" if j==1 else ""
                self._q_gates[id(bl)]=projection(name,lambda:bl.gate_up.weight)

    def generate_path(self,h,z,f,latest,slots,anchor,*policy,stochastic):
        m=self.student;rows=h.shape[0];v=self.vocab;D=self.depth;w=m.norm.weight.numel()
        dev=h.device;ids=self.model.draft_vocab_ids;inv=self.proposals.inverse_vocab
        if z.shape[-1]==2*h.shape[-1]:
            z=self.model.model.finish_proposal(z)
        if not hasattr(self,'projected_tokens'):self._prepare_projection_weights()
        def project(x,weight):
            return F.linear(x,weight) if isinstance(weight,torch.Tensor) else weight(x)
        def norm(x,weight):
            o=torch.empty_like(x)
            _rms_norm[(rows,)](x,weight,o,w,1.e-6,True,triton.next_power_of_2(w))
            return o
        def block(x,bl,pair=None):
            gate_w=self._q_gates.get(id(bl),bl.gate_up.weight) if self.weight_bits else bl.gate_up.weight
            gate=project(norm(x,bl.norm.weight),gate_w if pair is None else pair[0]);e=gate.shape[1]//2
            g=x.new_empty((rows,e))
            _gated[(rows,)](gate,g,e,triton.next_power_of_2(e))
            return torch.addmm(x,g,(bl.down.weight if pair is None else pair[1]).t())
        x=m.anchor(torch.cat((F.rms_norm(h,(4096,),eps=1.e-6),F.rms_norm(z,(4096,),eps=1.e-6),f[:,:3072],m.embed(latest)),-1))
        if m.full_taps:x=x+m.full_out(F.silu(m.full_in(f[:,3072:])))
        ctx=norm(block(norm(x,m.anchor_norm.weight),m.anchor_block),m.context_norm.weight)
        if m.policy_memory is not None:
            ctx=ctx+m.policy_memory.seed(*policy[-2:])
        native=self._q_native(z) if self.weight_bits else F.linear(z,self.model.draft_head.weight)
        noise=torch.randint(1<<24,(D,rows),device=dev,dtype=torch.int32) if stochastic else None
        out=torch.zeros((rows,D),device=dev,dtype=ids.dtype)
        near=torch.empty((rows,8),device=dev,dtype=torch.int32)
        nmatch=torch.empty_like(near,dtype=torch.float32);ldist=torch.empty_like(nmatch)
        candidate=torch.empty_like(near,dtype=torch.long);alive=torch.empty_like(near,dtype=torch.bool)
        local=torch.empty_like(latest);state=ctx
        neighbors,nscores=latest,latest
        if m.bank is not None:
            wt,latent,ci,cw=policy[-4:];policy=policy[:-4]
            valid_cf=wt>=0;wt=wt.long();ci=ci.long()
            from .bank_fast import prepare as bank_prepare
            cw=cw.float();cw=cw/cw.sum(-1,keepdim=True).clamp_min(1.e-20)
            cf=bank_prepare(self,latent.contiguous().view(torch.float8_e4m3fn).bfloat16(),wt,ci,cw)
        if m.neighbor_span:
            neighbors,nscores=policy[:2];policy=policy[2:]
            from .semantic_neighbors import _follow
            nfollow=torch.empty((rows,16),device=dev,dtype=torch.float32)
        else:nfollow=latest
        em=self.echo.prepare(slots) if self.echo is not None and stochastic else None
        for d in range(self.horizon):
            _retrieve[(rows,)](self.text,self.index,slots,anchor,out,near,nmatch,ldist,candidate,alive,
                               inv,self.length,self.buckets,D,d,v,inv.numel())
            if d:
                entered=torch.empty_like(ctx)
                _entry[(rows,)](state,m.norm.weight,self.projected_tokens,local,ctx,m.context_gate[d-1],m.step_embed[d-1],
                                entered,w,triton.next_power_of_2(w))
            else:entered=ctx
            q=m.query(entered);pool=torch.empty_like(q)
            if m.neighbor_span:
                _follow[(rows,)](self.text,slots,anchor,neighbors,out,nfollow,self.length,d,D)
            _attn[(rows,m.nh)](q,self.cache,self.tags,slots,anchor,near,nmatch,ldist,m.rel,m.remote_bias,
                               m.remote_slopes,m.global_bias if m.landmarks else m.rel,
                               m.neighbor_bias if m.neighbor_span else m.rel,m.neighbor_gain if m.neighbor_span else m.rel,
                               neighbors,nscores,nfollow,pool,self.length,self.window,m.remote,m.nh,m.hd,m.landmarks,m.neighbor_span,d if m.neighbor_span else 0,
                               triton.next_power_of_2(self.window+8*m.remote+2*m.landmarks+16*m.neighbor_span))
            state=torch.addmm(entered,pool,m.value_out.weight.t())
            if policy:state=state+m.policy_memory.read(entered,*policy)
            pair=self.depth_matrices[0 if d<=1 else 1 if d<=3 else 2] if m.deltas is not None else None
            if d:
                for bi,bl in enumerate(m.blocks_at(d-1)):state=block(state,bl,pair if bi==0 else None)
            else:
                ctx=norm(state,m.plan_norm.weight);state=ctx
            bg=local;prior=local
            if m.bank is not None:
                tok=local if d else latest
                from .bank_fast import consult as bank_consult
                state,prior,bg=bank_consult(self,state,tok,wt,cf,d)
            if stochastic:
                weight=self.readout if pair is None else pair[2]
                head=project(norm(state,m.out_norm.weight),weight)
                if v==16384 and m.calibration is None:
                    from .tile_proposal import pick
                    pick(head,native,m,m.ptr_emb.weight,candidate,alive,nmatch,ldist,noise[d],
                         self.proposals.probs[d],local,out,ids,d,D,prior,bg,self.echo if em is not None and d<self.echo.d else None)
                    if em is not None and d<self.echo.d:self.echo.calibrate(em,state,latest if d==0 else local,anchor,d,noise[d],local,out)
                else:
                    _pick[(rows,)](head,native,m.ptr_emb.weight,candidate,alive,nmatch,ldist,m.ptr_stats,m.ptr_gate.bias,
                                   m.ptr_depth,m.first_gain,m.first_temp,m.proposal_scale if m.proposal_scale is not None else m.first_gain,noise[d],self.proposals.probs[d],local,out,ids,
                                   d,v,D,1,head.stride(0),triton.next_power_of_2(v),m.proposal_scale is not None,
                                   prior,bg,m.bank is not None,m.calibration.bias if m.calibration is not None else m.ptr_depth,
                                   m.calibration is not None,num_warps=16)
            else:
                scores,g,ptr=m.scores(state,native,d,candidate,alive,nmatch,ldist)
                q=scores.float().softmax(-1)*(1.-g[:,None])
                q.scatter_add_(1,candidate.clamp(max=v-1),ptr)
                if m.bank is not None:
                    prior=prior*(bg[:,1:]*(scores.float()-scores.float().amax(-1,keepdim=True))).exp()
                    prior=prior/prior.sum(-1,keepdim=True).clamp_min(1.e-30)
                    q=q*(1.-bg[:,:1])+bg[:,:1]*prior
                local=q.argmax(-1);out[:,d]=ids[local]
        return out

    def __call__(self,engine,h,z,feat,next_ids,token_ids,ix,meta):
        req=self.proposals.req_ids;slots=self.request_slots(req)
        v=self.vocab;inv=self.proposals.inverse_vocab
        def local(ids):
            j=inv[ids.long().clamp(0,inv.numel()-1)]
            return torch.where((ids>=0)&(ids<inv.numel())&(j>=0),j,v)
        shifted=engine.input_ids[:token_ids.numel()]
        pos=engine._get_positions(token_ids.numel())
        if pos.ndim==2:pos=pos[0]
        if self.echo is not None:self.echo.observe(engine,slots,token_ids,pos,ix,meta)
        raw=self.student.memory_inputs(feat,engine.hidden_states[:token_ids.numel()])
        mem=self.student.make_memory(raw,local(shifted))
        b=len(req)
        _store[(b,meta.max_query_len)](token_ids,shifted,pos,mem,meta.query_start_loc,ix,slots,self.text,self.cache,self.tags,
                                      self.length,self.student.nh,self.student.hd)
        _index[(b,triton.cdiv(meta.max_query_len,32))](self.text,self.index,pos,meta.query_start_loc,ix,slots,
                                                     self.length,self.buckets,32)
        if self.student.neighbor_span and z.shape[-1]==2*h.shape[-1]:
            z=self.model.model.finish_proposal(z)
        xs=(h,z,feat[ix],local(next_ids),slots,pos[ix])
        if self.student.neighbor_span:
            from .semantic_neighbors import bits,search,_write_sigs
            m=self.student
            x=raw[:,384:].to(torch.float8_e4m3fn).to(torch.bfloat16)
            q=F.rms_norm(F.linear(z,m.memory_basis).float(),(512,),eps=1.e-6).to(torch.bfloat16)
            v0=bits(F.linear(x,m.planes_sig_w,m.planes_sig_bias))
            v1=bits(F.linear(q,m.planes_query_w,m.planes_query_bias))
            _write_sigs[(b,triton.cdiv(meta.max_query_len,16))](v0,pos,meta.query_start_loc,ix,slots,self.signatures,self.length)
            pp,ss=search(self.signatures,self.text,slots,xs[-1],next_ids,v1,limit=meta.max_seq_len,live=self.tags)
            xs=(*xs,pp,ss)
        if self.student.policy_memory is not None:
            from .policy_memory import project_committed
            xs=(*xs,*project_committed(self,engine,meta,ix))
        if self.student.bank is not None:
            assert self.student.policy_memory is None
            from .counterfactual_bank import summarize
            side=summarize(engine,token_ids,ix,engine.hidden_states[:token_ids.numel()],meta,min(self.depth,6),raw=raw)
            xs=(*xs,*side)
        self.horizon=getattr(engine, "_proposal_depth_limit", None) or self.depth
        self.proposals.drawn_depth=self.horizon
        stochastic=self.proposals.stochastic
        if not self.use_graphs or not stochastic:return self.generate_path(*xs,stochastic=stochastic)
        size=min(self.capacity,1<<(b-1).bit_length())
        key=(size,self.horizon)
        if key not in self.graphs:
            buf=tuple(x.new_zeros((size,*x.shape[1:])) for x in xs)
            self.generate_path(*buf,stochastic=True)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,pool=self.pool):out=self.generate_path(*buf,stochastic=True)
            self.pool=graph.pool();self.graphs[key]=buf,out,graph
        buf,out,graph=self.graphs[key]
        for dst,src in zip(buf,xs):dst[:b].copy_(src)
        graph.replay()
        return out[:b].clone()
