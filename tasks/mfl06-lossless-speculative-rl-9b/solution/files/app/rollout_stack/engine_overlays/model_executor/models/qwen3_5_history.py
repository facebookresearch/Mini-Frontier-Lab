# SPDX-License-Identifier: Apache-2.0
"""Small autoregressive proposal model. Its two sources of memory are causal:
recent backbone activations, and passages following earlier matching suffixes."""
import torch
from torch import nn
from torch.nn import functional as F

def unit(x):
    return F.rms_norm(x.float(), (x.shape[-1],), eps=1e-6).to(torch.bfloat16)

class Block(nn.Module):
    def __init__(self,w,e):
        super().__init__()
        self.norm=nn.RMSNorm(w,eps=1e-6)
        self.gate_up=nn.Linear(w,2*e,bias=False)
        self.down=nn.Linear(e,w,bias=False)

    def forward(self,x):
        g,u=self.gate_up(self.norm(x)).chunk(2,-1)
        return x+self.down(F.silu(g)*u)

class BranchAdapter(nn.Module):
    """Proposal-side attention to a previous, discarded verifier branch."""
    def __init__(self,w,e,rank):
        super().__init__()
        self.proj=nn.Linear(4096,2*rank,bias=False)
        self.token=nn.Linear(e,rank,bias=False)
        self.query=nn.Linear(w,rank,bias=False)
        self.out=nn.Linear(rank,w,bias=False)
        self.gate=nn.Linear(w+rank,1)
        self.mix=nn.Parameter(torch.arange(10).view(-1,1).sub(torch.arange(10).view(1,-1)).abs().float().mul(-1.2))
        self.depth=nn.Parameter(torch.zeros(10))
        self.out.weight.data.mul_(.02)
        self.gate.bias.data.fill_(-2.5);self.gate.weight.data.mul_(.1)
    def prepare(self,wh,emb):
        k,v=self.proj(unit(wh)).chunk(2,-1)
        return unit(k+self.token(emb)),v
    def apply_at(self,state,prepared,valid,d):
        k,v=prepared; u=unit(state)
        q=unit(self.query(u))
        scores=(k*q[:,None,:]).float().sum(-1)*k.shape[-1]**-.5+self.mix.float()[d,:k.shape[1]]
        w=scores.masked_fill(~valid,-1.e5).softmax(-1)*valid
        att=(w.to(v.dtype).unsqueeze(-1)*v).sum(1)
        gain=(self.gate(torch.cat((u,att),-1)).flatten().float()+self.depth[d].float()).sigmoid()*valid.any(-1)
        return state+self.out(att),w,gain

class PolicyMemory(nn.Module):
    """Learned reads of low-dimensional snapshots of committed GDN states."""
    def __init__(self,w):
        super().__init__()
        self.basis_k=nn.Parameter(torch.empty(6,8,128,16),requires_grad=False)
        self.basis_v=nn.Parameter(torch.empty(6,8,128,16),requires_grad=False)
        self.summary=nn.Linear(48*(16*16+1),384,bias=False)
        self.to_anchor=nn.Linear(384,w,bias=False)
        self.q=nn.Linear(w,48*16,bias=False)
        self.out=nn.Linear(48*16,w,bias=False)
        self.slopes=nn.Parameter(torch.zeros(48))
        self.to_anchor.weight.data.mul_(.02);self.out.weight.data.mul_(.02)
    def seed(self,x,scale):
        flat=torch.cat((x.flatten(1),(scale+3.).clamp(-8.,8.).to(x.dtype)),1)
        return self.to_anchor(F.silu(self.summary(flat)))
    def read(self,state,x,scale):
        q=unit(self.q(state).reshape(-1,48,16))
        y=(x*q.unsqueeze(2)).float().sum(-1)*.25
        gate=2.*torch.sigmoid((scale.float()+3.)*self.slopes.float())
        return self.out((y*gate.unsqueeze(-1)).to(torch.bfloat16).flatten(1))

class WeightDelta(nn.Module):
    """Low-rank depth specialization. Merge into frozen BF16 matrices for inference."""
    def __init__(self,input_dim,output_dim,rank):
        super().__init__()
        self.in_proj=nn.Linear(input_dim,rank,bias=False)
        self.out_proj=nn.Linear(rank,output_dim,bias=False)
        nn.init.zeros_(self.out_proj.weight)
    def forward(self,x):return self.out_proj(self.in_proj(x))
    def merge(self,weight):
        return (weight.float()+self.out_proj.weight.float()@self.in_proj.weight.float()).to(weight.dtype)

class DepthDelta(nn.Module):
    def __init__(self,w,e,v,rank):
        super().__init__()
        self.gate_up=WeightDelta(w,2*e,rank);self.down=WeightDelta(e,w,rank)
        self.head=WeightDelta(w,v,min(rank,64))
    def block(self,x,base):
        y=base.norm(x);g,u=(base.gate_up(y)+self.gate_up(y)).chunk(2,-1);y=F.silu(g)*u
        return x+base.down(y)+self.down(y)

def depth_group(d):return 0 if d<=1 else 1 if d<=3 else 2

class CounterfactualBank(nn.Module):
    """Condition proposals on policy forwards already paid for on the preceding
    rejected path. These are side information: the verifier never reads them."""
    def __init__(self,w,e):
        super().__init__()
        self.read=nn.Linear(896,384,bias=False)
        self.lex_value=nn.Linear(128,256,bias=False)
        self.selector=nn.Linear(w,256,bias=False)
        nn.init.zeros_(self.lex_value.weight)
        nn.init.zeros_(self.selector.weight)
        self.token=nn.Linear(e,128,bias=False)
        self.query=nn.Linear(w,128,bias=False)
        self.out=nn.Linear(256,w,bias=False)
        self.gate=nn.Linear(w+256,3)
        self.position=nn.Parameter(-1.1*(torch.arange(10)[:,None]-torch.arange(8)[None,:]).abs().float())
        self.agreement=nn.Parameter(torch.tensor([.9,.3]))
        self.bias=nn.Parameter(torch.zeros(10,3))
        self.out.weight.data.mul_(.05)
        self.gate.weight.data.mul_(.05)
        self.gate.bias.data.copy_(torch.tensor([-1.,-2.8,-1.6]))

    def prepare(self,latent,tokens,embed):
        k,v=self.read(latent).split((128,256),dim=-1)
        e=unit(self.token(embed(tokens.clamp(0,embed.num_embeddings-1))))
        return unit(k+e),v+self.lex_value(e),e

    def consult(self,state,prepared,valid,current,run,d):
        k,v,e=prepared
        x=unit(state);q=unit(self.query(x))
        a=(q[:,None,:]*k).float().sum(-1)*128**-.5
        a=a+self.position.float()[d,:k.shape[1]]
        a=a+self.agreement[0].float()*run+self.agreement[1].float()*(current[:,None,:]*e).float().mean(-1)
        att=a.masked_fill(~valid,-1.e5).softmax(-1)*valid
        read=(att.to(v.dtype).unsqueeze(-1)*v).float().sum(1).to(torch.bfloat16)
        gate=(self.gate(torch.cat((x,read),-1)).float()+self.bias[d].float()).sigmoid()*valid.any(1,keepdim=True)
        read=read*(2.*torch.sigmoid(self.selector(x).float())).to(read.dtype)
        return state+self.out(read)*gate[:,:1].to(state.dtype),att,gate[:,1:].contiguous()

class GapCalibration(nn.Module):
    """Proposal-only context-dependent calibration of logit gaps.

    Four positive slopes (gaps from the best logit), a copy-odds shift,
    and the relative strength of the first native MTP correction. Its
    small projection is folded into otherwise unused proposal head rows.
    """
    def __init__(self,width):
        super().__init__()
        self.project=nn.Linear(width,18,bias=False)
        nn.init.zeros_(self.project.weight)
        self.bias=nn.Parameter(torch.zeros(10,6))

    def factors(self,u,d):
        y=self.project(u)[...,6*depth_group(d):6*(depth_group(d)+1)].float()+self.bias[d].float()
        return torch.tanh(y)

    @staticmethod
    def gaps(logits,params):
        gap=(logits.float().amax(-1,keepdim=True)-logits.float())
        slope=1.+.55*params[:,:4]
        return -(gap.clamp(max=1.25)*slope[:,:1]
               +(gap-1.25).clamp(min=0.,max=2.25)*slope[:,1:2]
               +(gap-3.5).clamp(min=0.,max=3.5)*slope[:,2:3]
               +(gap-7.).clamp_min(0.)*slope[:,3:4])

class PackedProjection(nn.Module):
    """Frozen group-64 INT4 proposals, in logical GPTQ packing order."""
    def __init__(self, n, k):
        super().__init__()
        self.codes = nn.Parameter(torch.empty(k // 8, n, dtype=torch.int32), requires_grad=False)
        self.scales = nn.Parameter(torch.empty(k // 64, n, dtype=torch.bfloat16), requires_grad=False)


class HistoryDraft(nn.Module):
    def __init__(self,c):
        super().__init__()
        w=c.mtp_continuation_width; e=c.mtp_continuation_embedding
        v=c.mtp_draft_vocab_size; ex=c.mtp_continuation_expansion
        self.window=c.mtp_history_window; self.vocab=v
        self.calibration=GapCalibration(w) if getattr(c,"mtp_gap_calibration",False) else None
        self.full_taps=getattr(c,"mtp_full_taps",0)
        if self.full_taps:
            self.full_in=nn.Linear(3*3072,self.full_taps,bias=False)
            self.full_out=nn.Linear(self.full_taps,w,bias=False)
            self.full_out.weight.data.mul_(.02)
        rank=getattr(c,"mtp_delta_rank",0)
        self.deltas=nn.ModuleList([DepthDelta(w,ex,v,rank) for _ in range(3)]) if rank else None
        self.bank=CounterfactualBank(w,e) if getattr(c,"mtp_counterfactual_bank",False) else None
        native_rank=getattr(c,"mtp_build_native_rank",0)
        self.native_adapter=nn.Linear(native_rank,4096,bias=False) if native_rank else None
        if native_rank:
            nn.init.zeros_(self.native_adapter.weight)
            self.native_gain=nn.Parameter(torch.ones(4096),requires_grad=False)
        hint=getattr(c,"mtp_branch_rank",0)
        self.policy_memory=PolicyMemory(w) if getattr(c,"mtp_policy_memory",False) else None
        self.branch=BranchAdapter(w,e,hint) if hint else None
        self.nh=4; self.hd=64; hd=self.nh*self.hd
        self.packed = None
        if getattr(c, "mtp_packed_readout", False):
            self.packed = nn.ModuleDict({f"head{i}": PackedProjection(v + 128, w) for i in range(3)})
            self.packed["native"] = PackedProjection(v, 4096)
            if getattr(c, "mtp_packed_gates", False):
                for key in ("anchor", "shared", "gate0", "gate1", "gate2"):
                    self.packed[key] = PackedProjection(2 * ex, w)
        self.echo=None
        if getattr(c, 'mtp_echo_memory', False):
            self.echo=nn.Module()
            self.echo.a=nn.Linear(22,28)
            self.echo.c=nn.Linear(28,9)
        self.embed=nn.Embedding(v+1,e)
        self.anchor=nn.Linear(4096*2+3072+e,w,bias=False)
        self.anchor_norm=nn.RMSNorm(w,eps=1e-6)
        self.anchor_block=Block(w,ex)
        self.context_norm=nn.RMSNorm(w,eps=1e-6)
        self.norm=nn.RMSNorm(w,eps=1e-6)
        self.token_proj=nn.Linear(e,w,bias=False)
        self.context_gate=nn.Parameter(torch.full((10,w),.35))
        self.step_embed=nn.Parameter(torch.zeros(10,w))
        self.mem=nn.Linear(384,hd*2,bias=False)
        self.extra_memory=getattr(c,'mtp_semantic_memory',False)
        if self.extra_memory:
            self.memory_basis=nn.Parameter(torch.empty(512,4096),requires_grad=False)
            self.mem_lat=nn.Linear(512,hd*2,bias=False)
        self.mem_tok=nn.Embedding(v+1,hd*2)
        self.query=nn.Linear(w,hd,bias=False)
        self.value_out=nn.Linear(hd,w,bias=False)
        self.rel=nn.Parameter(-torch.log1p(torch.arange(self.window).float())[None,:].repeat(self.nh,1)*.15)
        self.blocks=nn.ModuleList([Block(w,ex) for _ in range(c.mtp_continuation_blocks)])
        self.early_block=Block(w,ex) if getattr(c,'mtp_separate_transition',False) else None
        self.out_norm=nn.RMSNorm(w,eps=1e-6)
        self.head=nn.Linear(w,v,bias=False)
        self.proposal_scale=nn.Parameter(torch.ones(10),requires_grad=False) if getattr(c,"mtp_calibrated_scale",False) else None
        self.first_gain=nn.Parameter(torch.tensor(.1))
        self.first_temp=nn.Parameter(torch.tensor(1.))
        self.ptr_q=nn.Linear(w,96,bias=False)
        self.ptr_emb=nn.Embedding(v+1,96)
        self.ptr_gate=nn.Linear(w,1)
        self.ptr_depth=nn.Parameter(torch.zeros(10))
        self.ptr_stats=nn.Parameter(torch.tensor([.7,-.13,.52,-.07]))
        self.ptr_gate.bias.data.fill_(-3.)
        self.ptr_gate.weight.data.mul_(.05)
        self.landmarks=getattr(c,'mtp_landmarks',0)
        if self.landmarks:
            self.global_bias=nn.Parameter(torch.full((self.nh,2),-1.))
        self.neighbor_span=getattr(c,"mtp_neighbor_span",0)
        if self.neighbor_span:
            self.neighbor_bias=nn.Parameter(torch.full((self.nh,2,self.neighbor_span),-2.5))
            self.neighbor_gain=nn.Parameter(torch.tensor([[.8,.22]]).repeat(self.nh,1))
            for name,shape in (("sig_w",(256,512)),("sig_bias",(256,)),("query_w",(256,512)),("query_bias",(256,))):
                self.register_parameter("planes_"+name,nn.Parameter(torch.empty(shape),requires_grad=False))
        self.remote=getattr(c,'mtp_remote_span',0)
        if self.remote:
            # One learned position bias per offset around a retrieved suffix,
            # and per-head slopes for suffix length and logarithmic distance.
            self.remote_bias=nn.Parameter(torch.zeros(self.nh,self.remote))
            self.remote_slopes=nn.Parameter(torch.tensor([[.12,-.09]]).repeat(self.nh,1))
            self.plan_norm=nn.RMSNorm(w,eps=1e-6)

    def initial(self,h,z,f,x):
        ctx=self.anchor(torch.cat((unit(h),unit(z),f[:,:3072],self.embed(x).to(torch.bfloat16)),-1))
        if self.full_taps:ctx=ctx+self.full_out(F.silu(self.full_in(f[:,3072:])))
        return self.context_norm(self.anchor_block(self.anchor_norm(ctx))).to(torch.bfloat16)

    def make_memory(self,m,tok):
        value=self.mem(m[...,:384])+self.mem_tok(tok).to(torch.bfloat16)
        if self.extra_memory:value=value+self.mem_lat(m[...,384:])
        return value.to(torch.bfloat16)

    def memory_inputs(self,taps,hidden):
        m=taps[:,:3072].reshape(-1,3,1024)[:,:,:128].reshape(-1,384)
        if self.extra_memory:m=torch.cat((m,unit(F.linear(hidden,self.memory_basis))),-1)
        return m

    def keys_values(self,m):
        # [batch, recent positions from newest to oldest, heads, channels]
        k,v=m.reshape(*m.shape[:-1],2,self.nh,self.hd).unbind(-3)
        return unit(k).transpose(1,2).contiguous(), v.transpose(1,2).contiguous()

    def consult(self,x,kv,ok,remote=None,global_kv=None,neighbors=None):
        k,v=kv
        q=unit(self.query(x).view(-1,self.nh,self.hd))
        # Float32 softmax keeps remote matches usable even for a sharp query.
        scores=(q.unsqueeze(2)*k).float().sum(-1)*self.hd**-.5+self.rel.float().unsqueeze(0)
        scores=scores.masked_fill(~ok[:,None,:],-1.e5)
        if remote is not None:
            kr,vr,valid,nmatch,ldist=remote
            sr=(q.unsqueeze(2)*kr).float().sum(-1)*self.hd**-.5
            bias=(self.remote_bias.float()[None,:,None,:]
                  +nmatch[:,None,:,None]*self.remote_slopes[None,:,None,0,None]
                  +ldist[:,None,:,None]*self.remote_slopes[None,:,None,1,None])
            sr=(sr+bias.flatten(2)).masked_fill(~valid[:,None,:],-1.e5)
            scores=torch.cat((scores,sr),2)
            v=torch.cat((v,vr),2)
        if global_kv is not None:
            gk,gv,gm=global_kv
            sg=(q.unsqueeze(2)*gk).float().sum(-1)*self.hd**-.5
            gb=self.global_bias.float().repeat_interleave(self.landmarks,-1)
            scores=torch.cat((scores,(sg+gb).masked_fill(~gm[:,None,:],-1.e5)),2)
            v=torch.cat((v,gv),2)
        if neighbors is not None:
            nk,nv,valid,sim,follow=neighbors
            a=(q.unsqueeze(2)*nk).float().sum(-1)*self.hd**-.5
            nb=self.neighbor_bias.float().repeat_interleave(8,1)
            nb=nb[None]+(self.neighbor_gain[None,:,0,None]*sim[:,None]+self.neighbor_gain[None,:,1,None]*follow[:,None])[:,:,:,None]
            a=(a+nb.flatten(2)).masked_fill(~valid[:,None],-1.e5)
            scores=torch.cat((scores,a),2);v=torch.cat((v,nv),2)
        a=torch.softmax(scores,-1).to(v.dtype)
        pooled=(a.unsqueeze(-1)*v).float().sum(2).to(torch.bfloat16).flatten(1)
        return self.value_out(pooled)

    def blocks_at(self,d):
        # The transition out of a target-anchored state can use a different
        # first block than a transition out of a recursively predicted state.
        if self.early_block is not None and d==0:return (self.early_block,*list(self.blocks)[1:])
        return self.blocks

    def step(self,state,ctx,token,d,kv,ok,remote=None,global_kv=None,policy=None,neighbors=None):
        x=(self.norm(state)+self.token_proj(self.embed(token))
            +self.context_gate[d].to(ctx.dtype)*ctx+self.step_embed[d].to(ctx.dtype)).to(torch.bfloat16)
        att=self.consult(x,kv,ok,remote,global_kv,neighbors)
        if policy is not None:att=att+self.policy_memory.read(x,*policy)
        x=x+att
        for i,block in enumerate(self.blocks_at(d)):
            if i==0 and self.deltas is not None:
                x=self.deltas[depth_group(d+1)].block(x,block)
            else:
                x=block(x)
        return x

    def scores(self,state,native,d,candidates,alive,nmatch,dist):
        u=self.out_norm(state).to(torch.bfloat16)
        logits=self.head(u)
        if self.deltas is not None:logits=logits+self.deltas[depth_group(d)].head(u)
        cf=self.calibration.factors(u,d) if self.calibration is not None else None
        if d==0:
            gain=self.first_gain.float()
            if cf is not None:gain=gain*(1.+.85*cf[:,5:6])
            logits=native.float()*self.first_temp.float()+logits.float()*gain
        if self.proposal_scale is not None:logits=logits.float()*self.proposal_scale[d].float()
        if cf is not None:logits=self.calibration.gaps(logits,cf)
        # A learned mixture with the continuations that *still* match the
        # realized draft path. Each includes only tokens already in the prefix.
        match=nmatch.float()+d
        valid=alive & (candidates<self.vocab)
        ptr_logits=(unit(self.ptr_q(u)).unsqueeze(1)*self.ptr_emb(candidates).to(torch.bfloat16)).float().sum(-1)*(96**-.5)
        w=(ptr_logits+match*self.ptr_stats[0].float()+dist*self.ptr_stats[1].float()).masked_fill(~valid,-1.e5)
        best=match.masked_fill(~valid,0.).amax(-1)
        distance=dist.masked_fill(~valid,16.).amin(-1)
        gate=(self.ptr_gate(u).flatten().float()+self.ptr_depth[d].float()+best*self.ptr_stats[2].float()
              +distance*self.ptr_stats[3].float())
        if cf is not None:gate=gate+1.7*cf[:,4]
        g=gate.sigmoid()*valid.any(-1)
        ptr=w.softmax(-1)*g.unsqueeze(1)
        return logits,g,ptr
