"""Train the proposal on target-sampled prefixes. The target network is never updated."""
import argparse, collections, json, math, os, random, sys, time
from pathlib import Path
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

stack=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(stack/'engine_overlays/model_executor/models'))
from qwen3_5_history import HistoryDraft

def inputs(paths,cap,remote=False,hints=None,inv=None,latent=False,state_mem=False,track=False,neighbors=False,full_taps=False,bank=False,native_rank=0):
    # Preallocate per-rank GPU storage. Histories do not cross a sample boundary.
    rows=[]; A=0; S=0
    for p in paths:
        with safe_open(p,framework='pt') as f:
            na=f.get_slice('h').get_shape()[0]; ns=f.get_slice('seq').get_shape()[0]
        if A+na>cap:continue
        rows.append((p,na,ns)); A+=na; S+=ns
    data={}; ai=0; si=0; layout=[]
    for path,na,ns in rows:
        with safe_open(path,framework='pt') as f:
            keys=['h','z','f','m','seq','a','y','top','p','py','ptr','nmatch','dist']
            extra_native=native_rank and 'native_proj' not in f.keys()
            if native_rank and not extra_native:keys+=['native_resid','native_proj']
            for k in keys:
                val=f.get_tensor(k); seq=k in ('m','seq')
                if k not in data:
                    data[k]=torch.empty(((S if seq else A),)+val.shape[1:],dtype=val.dtype,device='cuda')
                data[k][(slice(si,si+ns) if seq else slice(ai,ai+na))]=val.to('cuda')
            if 'pos' not in data:
                data['pos']=torch.empty(A,device='cuda',dtype=torch.int16)
                data['cap']=torch.empty(A,device='cuda',dtype=torch.bool)
            if full_taps:
                with safe_open(path.parents[1]/'full_taps'/path.name,framework='pt') as sf:
                    x=sf.get_tensor('extra')
                    if 'extra' not in data:data['extra']=torch.empty((A,*x.shape[1:]),dtype=x.dtype,device='cuda')
                    data['extra'][ai:ai+na]=x.to('cuda')
                    if extra_native:
                        for k in ('native_resid','native_proj'):
                            x=sf.get_tensor(k)
                            if k not in data:data[k]=torch.empty((A,*x.shape[1:]),device='cuda',dtype=x.dtype)
                            data[k][ai:ai+na]=x.to('cuda')
            if bank:
                with safe_open(path.parents[1]/'anchors'/path.name,framework='pt') as bf:
                    if not torch.equal(bf.get_tensor('a'),f.get_tensor('a')):
                        raise ValueError('counterfactual data and teacher forcing differ in token position')
                    for k in ('token','latent','ids','weights'):
                        x=bf.get_tensor(k);name='cf_'+k
                        if name not in data:data[name]=torch.empty((A,*x.shape[1:]),device='cuda',dtype=x.dtype)
                        data[name][ai:ai+na]=x.to('cuda')
            if neighbors:
                with safe_open(path.parents[1]/'neighbors'/path.name,framework='pt') as sf:
                    for key in ['pos','score']:
                        x=sf.get_tensor(key);dk='nb_'+key
                        if dk not in data:data[dk]=torch.empty((A,*x.shape[1:]),dtype=x.dtype,device='cuda')
                        data[dk][ai:ai+na]=x.to('cuda')
            if state_mem:
                with safe_open(path.parents[1]/'policy'/path.name,framework='pt') as sf:
                    for key in ['mat','sc']:
                        x=sf.get_tensor(key)
                        if key not in data:data[key]=torch.empty((A,*x.shape[1:]),dtype=x.dtype,device='cuda')
                        data[key][ai:ai+na]=x.to('cuda')
            if latent:
                with safe_open(path.parents[1]/'latent'/path.name,framework='pt') as sf:
                    x=sf.get_tensor('latent')
                    if 'latent' not in data:data['latent']=torch.empty((S,512),dtype=x.dtype,device='cuda')
                    data['latent'][si:si+ns]=x.to('cuda')
            if hints is not None:
                with safe_open(hints/path.name,framework='pt') as hf:
                    aa=hf.get_tensor('a')
                    if not torch.equal(aa,f.get_tensor('a')):raise ValueError('branch dataset position mismatch')
                    wt=hf.get_tensor('wt').cuda().long()
                    lh=torch.where(wt>=0,inv[wt.clamp(min=0)],-1).short()
                    for k,x in [('wt',lh),('wh',hf.get_tensor('wh'))]:
                        if k not in data:data[k]=torch.empty((A,*x.shape[1:]),dtype=x.dtype,device='cuda')
                        data[k][ai:ai+na]=x.cuda()
            if remote:
                with safe_open(path.parents[1]/'lookup'/path.name,framework='pt') as look:
                    for k in ['near','match']:
                        x=look.get_tensor(k)
                        if k not in data:data[k]=torch.empty((A,*x.shape[1:]),dtype=x.dtype,device='cuda')
                        data[k][ai:ai+na]=x.to('cuda')
            if track:
                if 'group' not in data:data['group']=torch.empty(A,device='cuda',dtype=torch.int16)
                data['group'][ai:ai+na]=len(layout); layout.append((ai,na,int(f.get_tensor('meta')[2])))
            data['pos'][ai:ai+na]=data['a'][ai:ai+na].short()
            data['a'][ai:ai+na]+=si
            data['cap'][ai:ai+na]=bool(f.get_tensor('meta')[2])
        ai+=na;si+=ns
    if track:data["layout"]=torch.tensor(layout,device="cuda",dtype=torch.long)
    assert A>0
    print('loaded',len(rows),'trajectories',A,'anchors',S,'tokens',flush=True)
    return data

class Objective(torch.nn.Module):
    def __init__(self,net,head,depth,weights,copy=True,stable=False,aux=0.,semantic=0.,block_grad=0.):
        super().__init__()
        self.net=net; self.register_buffer('nativehead',head)
        self.depth=depth; self.weights=weights; self.copy=copy;self.stable=stable;self.aux=aux
        self.semantic=semantic
        self.block_grad=block_grad
        self.future_proj=torch.nn.Linear(net.head.in_features,512,bias=False,device=head.device) if semantic else None
        self.aux_proj=torch.nn.Linear(net.head.in_features,384,bias=False,device=head.device) if aux else None
    def forward(self,ds,ix,coeff,metrics=False):
        m=self.net; D=self.depth; win=m.window
        ixpos=ds['a'][ix].long(); rel=torch.arange(win,device='cuda').view(1,-1)
        mid=(ixpos[:,None]-rel).clamp_min(0)
        ok=ds['pos'][ix,None].long()>=rel
        def decode(x): return x.contiguous().view(torch.float8_e4m3fn).bfloat16()
        def memory(index):
            x=decode(ds['m'][index])
            if m.extra_memory:x=torch.cat((x,decode(ds['latent'][index])),-1)
            return m.make_memory(x,ds['seq'][index+1].long())
        y=ds['y'][ix,:D+1].long()
        kv=m.keys_values(memory(mid))
        globalkv=None
        if m.landmarks:
            gl=m.landmarks
            relpos=ds['pos'][ix].long()
            gi=torch.arange(gl,device='cuda')[None,:].expand(len(ix),-1)
            sample=gl+gi*(relpos[:,None]+1-gl).clamp_min(0)//gl
            gpos=torch.cat((gi,sample),1)
            gm=(gpos<=relpos[:,None]-win)
            gr=(ixpos-relpos)[:,None]+gpos.minimum(relpos[:,None])
            globalkv=(*m.keys_values(memory(gr)),gm)
        f=decode(ds['f'][ix])
        if m.full_taps:f=torch.cat((f,decode(ds['extra'][ix])),-1)
        z=ds['z'][ix]
        if m.native_adapter is not None:
            raw=decode(ds['native_resid'][ix]).float()
            delta=m.native_adapter(decode(ds['native_proj'][ix])).float()
            norm=lambda a:F.rms_norm(a,(4096,),eps=1.e-6)
            z=(z.float()+(norm(raw+delta)-norm(raw))*m.native_gain.float()).bfloat16()
        ctx=m.initial(decode(ds['h'][ix]),z,f,y[:,0])
        policy=None
        if m.policy_memory is not None:
            matrix=decode(ds['mat'][ix]);amp=ds['sc'][ix].to(torch.bfloat16)
            if not metrics:
                available=(torch.rand(len(ix),device='cuda')>.035)
                matrix=matrix*available[:,None,None,None];amp=torch.where(available[:,None],amp,-3.)
            policy=(matrix,amp)
            ctx=ctx+m.policy_memory.seed(*policy)
        if m.neighbor_span:
            pos=ds['nb_pos'][ix].long();ns=m.neighbor_span
            sim=(ds['nb_score'][ix].float()-520.)/96.
            first=ixpos-ds['pos'][ix].long()
            inc=pos[:,:,None]+torch.arange(D+ns-1,device='cuda')[None,None,:]-1
            ni=first[:,None,None]+inc
            valid_n=(pos[:,:,None]>=0)&(inc>=0)&(ni<=ixpos[:,None,None])
            ni=ni.clamp_min(0).minimum(ixpos[:,None,None])
            nk,nv=m.keys_values(memory(ni).flatten(1,2))
            nk=nk.unflatten(2,(16,D+ns-1));nv=nv.unflatten(2,(16,D+ns-1))
            ntoks=ds['seq'][ni].long()
            follow=torch.zeros_like(sim);neighbors=None
        else:neighbors=None
        native=F.linear(z,self.nativehead)
        if m.bank is not None:
            wt=ds['cf_token'][ix].long();valid_cf=wt>=0
            cf=m.bank.prepare(decode(ds['cf_latent'][ix]),wt,m.embed)
            ci=ds['cf_ids'][ix].long();cw=ds['cf_weights'][ix].float()
            cw=cw/cw.sum(-1,keepdim=True).clamp_min(1.e-20)
            run=torch.zeros_like(wt,dtype=torch.float32)
            if not metrics:
                valid_cf=valid_cf&(torch.rand((len(ix),1),device=ix.device)>.025)
        state=ctx
        ptr=ds['ptr'][ix,:,:D].long(); lens=ds['nmatch'][ix].float()
        ldist=ds['dist'][ix].float().clamp_min(1).log()
        alive=lens>0
        if m.remote:
            match=ds['match'][ix,:D].float()
            distance=ds['near'][ix,:D].long()
            ends=ixpos[:,None,None]+1+torch.arange(D,device='cuda')[None,:,None]-distance
            # All selected endpoints and their visible continuations are in the
            # root's committed prefix. Clamp missing candidates before gathering.
            ends=ends.minimum(ixpos[:,None,None])
            yptr=ds['seq'][ends+1].long()
            rem_ix=ends[:,:,:,None]+torch.arange(m.remote,device='cuda')[None,None,None,:]-1
            valid=((match>0)[:,:,:,None]&(rem_ix<=ixpos[:,None,None,None])
                   &(rem_ix>=(ixpos-ds['pos'][ix].long())[:,None,None,None]))
            rem_ix=rem_ix.clamp_min(0).minimum(ixpos[:,None,None,None])
            chunk=rem_ix.shape[2]*rem_ix.shape[3]
            rk,rv=m.keys_values(memory(rem_ix).reshape(-1,chunk,2*m.nh*m.hd))
            rk=rk.view(len(ix),D,*rk.shape[1:]);rv=rv.view(len(ix),D,*rv.shape[1:])
            lr=distance.float().clamp_min(1.).log()
        if m.branch is not None:
            wt=ds['wt'][ix].long();wh=decode(ds['wh'][ix])
            validbranch=wt>=0
            branchkv=m.branch.prepare(wh,m.embed(wt.clamp(min=0)))
            past_p=F.linear(wh,self.nativehead).float().softmax(-1)
        top=ds['top'][ix,:D].long(); teacher=ds['p'][ix,:D].float()
        py=ds['py'][ix,:D].float().clamp_min(1.e-20)
        r=torch.ones_like(py[:,0]); b=r; mix=coeff.float()
        ce_l=[]; ov_l=[]; block_l=[]; aux_l=[]; sem_l=[]
        record = {} if getattr(self, "cache_readout", False) else None
        for d in range(D):
            if m.remote:
                lens=match[:,d];ldist=lr[:,d];alive=lens>0;cand=yptr[:,d]
                remote=(rk[:,d],rv[:,d],valid[:,d].flatten(1),lens,ldist)
                if m.neighbor_span:
                    follow=(follow+1.)*((ntoks[:,:,d+1]==y[:,d,None])&valid_n[:,:,d+1])
                    window=slice(d,d+ns)
                    neighbors=(nk[:,:,:,window].flatten(2,3),nv[:,:,:,window].flatten(2,3),
                               valid_n[:,:,window].flatten(1),sim,follow)
                if d:state=m.step(state,ctx,y[:,d],d-1,kv,ok,remote,globalkv,policy,neighbors)
                else:
                    att=m.consult(ctx,kv,ok,remote,globalkv,neighbors)
                    if policy is not None:att=att+m.policy_memory.read(ctx,*policy)
                    ctx=m.plan_norm(ctx+att).to(torch.bfloat16)
                    state=ctx
            else:
                if d:state=m.step(state,ctx,y[:,d],d-1,kv,ok)
                cand=ptr[:,:,d]
            u=state
            if m.bank is not None:
                tok=y[:,d];run=(1.+F.pad(run[:,:-1],(1,0)))*((wt==tok[:,None])&valid_cf&(wt<m.vocab))
                current=F.rms_norm(m.bank.token(m.embed(tok)).float(),(128,),eps=1.e-6).to(torch.bfloat16)
                state,ba,bg=m.bank.consult(state,cf,valid_cf,current,run,d)
                u=state
            if m.branch is not None:u,bweight,hgain=m.branch.apply_at(state,branchkv,validbranch,d)
            logits,g,pp=m.scores(u,native,d,cand,alive,lens,ldist)
            if record is not None:
                # Build-only: the hidden trajectory under teacher forcing is
                # independent of the proposal readout being calibrated.
                for name,part in (("u",m.out_norm(u).bfloat16()),("g",g.half()),
                                  ("ptr",pp.half()),("cand",cand.short())):
                    record.setdefault(name,[]).append(part)
                if m.bank is not None:
                    record.setdefault("cw",[]).append((ba[:,:,None]*cw).half())
                    record.setdefault("bg",[]).append(bg.half())
                alive=alive & (cand==y[:,d+1,None])
                continue
            if getattr(self,'cache_root',False):
                # Build-only sufficient features for fitting a correction to
                # the frozen proposal LM head. With the ordinary trainer
                # this branch is absent from the compiled graph.
                assert d==0
                out=dict(z=z.bfloat16(),u=m.out_norm(u).bfloat16(),g=g,pp=pp,cand=cand,
                         top=top[:,0],p=teacher[:,0],yy=y[:,1],py=py[:,0],cap=ds['cap'][ix])
                if m.bank is not None:
                    out.update(ci=ci,cw=ba[:,:,None]*cw,bg=bg)
                return out
            if not self.copy: g=g*0; pp=pp*0
            yy=y[:,d+1]
            read=torch.cat((top[:,d],yy[:,None].clamp(max=m.vocab-1)),1)
            lq=logits.float().gather(1,read)-torch.logsumexp(logits.float(),-1,keepdim=True)
            q=lq.exp()*(1-g[:,None]) + ((cand[:,:,None]==read[:,None,:])*pp[:,:,None]).sum(1)
            if m.bank is not None:
                # A losing branch supplies a sparse prior. Temper each
                # candidate by the continuation head's own support for it.
                score=logits.float().gather(1,ci.flatten(1)).view_as(cw)
                mass=ba[:,:,None]*cw*(bg[:,1,None,None]*(score-logits.float().amax(1)[:,None,None])).exp()
                mass=mass/mass.sum((1,2),keepdim=True).clamp_min(1.e-30)
                prior=((ci[:,:,:,None]==read[:,None,None,:])*mass[:,:,:,None]).sum((1,2))
                q=q*(1.-bg[:,:1])+bg[:,:1]*prior
            if m.branch is not None:
                old=past_p.gather(2,read[:,None,:].expand(-1,wt.shape[1],-1))
                side=(old*bweight[:,:,None]).sum(1)
                q=q*(1.-hgain[:,None])+hgain[:,None]*side
            if getattr(self,"observe_recall",None) is not None:
                # Optional build-only fit of the memory mixture against the
                # actual teacher-forced, frozen proposal distribution.
                base=logits.float().softmax(1)*(1.-g[:,None])
                base.scatter_add_(1,cand.clamp(max=m.vocab-1),pp)
                if m.bank is not None:
                    base=base*(1.-bg[:,:1])
                    base.scatter_add_(1,ci.flatten(1),(mass*bg[:,0,None,None]).flatten(1))
                self.observe_recall(ds,ix,d,ends[:,d],match[:,d],lr[:,d],
                                    top[:,d],teacher[:,d],yy,py[:,d],base)
            qy=torch.where(yy<m.vocab,q[:,-1],0.)
            q=q[:,:-1]; p=teacher[:,d]
            # Top-32 soft target plus an unbiased sampled tail term, ignoring
            # target tokens outside proposal support (where q is defined as zero).
            tail=(~(top[:,d]==yy[:,None]).any(1) & (yy<m.vocab))
            ce=-(p*q.clamp_min(1e-18).log()).sum(1)-tail*qy.clamp_min(1.e-18).log()
            ov=torch.minimum(p,q).sum(1)
            bk=torch.minimum(b[:,None]*p,r[:,None]*q).sum(1)
            if self.stable:
                # Importance-sampled remainder outside the top-k teacher labels.
                # q_y / p_y is evaluated on a fresh sample drawn from the teacher.
                ratio=qy/py[:,d]
                ov=ov+tail*torch.minimum(torch.ones_like(ratio),ratio)
                bk=bk+tail*torch.minimum(b,r*ratio)
            ce_l.append(ce);ov_l.append(ov);block_l.append(bk)
            if self.aux and not metrics:
                # Dense auxiliary supervision of the latent dynamics. The
                # training-only readout predicts slices of true future residuals.
                pred=self.aux_proj(F.rms_norm(state.float(),(state.shape[-1],),eps=1.e-6).bfloat16()).float()
                label=decode(ds['m'][ixpos+d+1]).float()
                aux_l.append(F.smooth_l1_loss(pred,label,reduction='none').mean(-1))
            if self.semantic and not metrics:
                inferred=self.future_proj(F.rms_norm(state.float(),(state.shape[-1],),eps=1.e-6).bfloat16()).float()
                truth=decode(ds['latent'][ixpos+d+1]).float()
                sem_l.append(1.-F.cosine_similarity(inferred,truth,dim=-1))
            r=(r*qy/py[:,d]).clamp(max=32.)
            if self.stable:
                # Optionally propagate part of each downstream block-mass
                # gradient through earlier proposal probabilities. The forward
                # value is always the same clipped importance weight.
                if self.block_grad:r=r.detach()+self.block_grad*(r-r.detach())
                else:r=r.detach()
            b=torch.minimum(b,r)
            alive=alive & (cand==yy[:,None])
        if record is not None:
            out={name:torch.stack(arr,1) for name,arr in record.items()}
            out.update(z=z.bfloat16(),top=top.short(),p=teacher.half(),py=py,yy=y[:,1:D+1].short(),cap=ds["cap"][ix])
            if m.bank is not None:out["ci"]=ci.short()
            return out
        ce,ov,bk=[torch.stack(x,1) for x in (ce_l,ov_l,block_l)]
        if metrics:return ce,ov,bk
        cap=ds['cap'][ix].float()
        loss=(ce*mix[0]-ov*mix[1]-bk*mix[2])*self.weights
        if self.semantic:loss=loss+self.semantic*torch.stack(sem_l,1)*self.weights
        if self.aux:loss=loss+self.aux*torch.stack(aux_l,1)*self.weights
        if m.native_adapter is not None:loss=loss+.012*delta.square().mean(-1,keepdim=True)*self.weights
        scale=1.+cap*mix[3]
        if 'focus_weight' in ds:scale=scale*ds['focus_weight'][ds['group'][ix].long()]
        return (loss.sum(1)*scale).mean()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('work',type=Path);ap.add_argument('run')
    ap.add_argument('--refresh-at',type=int,default=0,
                    help='switch to the reverse end of each independently shuffled local shard')
    ap.add_argument('--span-finetune',action='store_true',
                    help='ramp the objective toward verified span; include the starting model in selection')
    ap.add_argument('--steps',type=int,default=26000);ap.add_argument('--batch',type=int,default=384)
    ap.add_argument('--cap',type=int,default=2250000)
    ap.add_argument('--width',type=int,default=2048);ap.add_argument('--expansion',type=int,default=4096)
    ap.add_argument('--embed',type=int,default=768);ap.add_argument('--blocks',type=int,default=2)
    ap.add_argument('--window',type=int,default=96);ap.add_argument('--depth',type=int,default=7)
    ap.add_argument('--eval-only',action='store_true');ap.add_argument('--calibrate',action='store_true')
    ap.add_argument('--stable-loss',action='store_true');ap.add_argument('--expert',action='store_true');ap.add_argument('--aux',type=float,default=0.)
    ap.add_argument('--hint-dir',type=Path);ap.add_argument('--hint',type=int,default=0);ap.add_argument('--hint-only',action='store_true')
    ap.add_argument('--focus',type=float,default=0.)
    ap.add_argument('--full-taps',type=int,default=0);ap.add_argument('--delta-rank',type=int,default=0)
    ap.add_argument('--bank',action='store_true');ap.add_argument('--dataset',type=Path)
    ap.add_argument('--native-rank',type=int,default=0)
    ap.add_argument('--neighbor-span',type=int,default=0)
    ap.add_argument('--block-grad',type=float,default=0.)
    ap.add_argument('--state-memory',action='store_true');ap.add_argument('--state-only',action='store_true')
    ap.add_argument('--landmarks',type=int,default=0)
    ap.add_argument('--memory-latents',action='store_true');ap.add_argument('--semantic',type=float,default=0.)
    ap.add_argument('--val-mod',type=int,default=53)
    ap.add_argument('--remote',type=int,default=0);ap.add_argument('--lr',type=float,default=4e-4);ap.add_argument('--resume',type=Path)
    ap.add_argument('--val-every',type=int,default=1000);ap.add_argument('--val',type=int,default=30000)
    ap.add_argument('--val-cap',type=int,default=180000)
    ap.add_argument('--seed',type=int,default=952);ap.add_argument('--no-copy',action='store_true')
    ap.add_argument('--rank',type=int,default=0);ap.add_argument('--shards',type=int,default=1)
    ap.add_argument('--eager',action='store_true');ap.add_argument('--warm',type=float,default=.32)
    ap.add_argument('--average-checkpoints',action='store_true',
                    help='compare the late-iterate mean and EMA on held-out training problems')
    a=ap.parse_args()
    world=int(os.environ.get('WORLD_SIZE','1'));rank=int(os.environ.get('RANK','0'));local=int(os.environ.get('LOCAL_RANK','0'))
    torch.cuda.set_device(local)
    if world>1:torch.distributed.init_process_group('nccl',device_id=torch.device(f'cuda:{local}'))
    torch.manual_seed(a.seed);torch.set_float32_matmul_precision('high')
    out=a.work/'runs'/a.run;out.mkdir(parents=True,exist_ok=True)
    with safe_open(a.work/'ckpt/vocab/model.safetensors',framework='pt') as f:
        ids=f.get_tensor('draft_vocab_ids')
        head=f.get_tensor('draft_head.weight').cuda()
    cfg=dict(mtp_build_native_rank=a.native_rank,mtp_counterfactual_bank=a.bank,mtp_full_taps=a.full_taps,mtp_delta_rank=a.delta_rank,mtp_neighbor_span=a.neighbor_span,mtp_policy_memory=a.state_memory,mtp_landmarks=a.landmarks,mtp_semantic_memory=a.memory_latents,mtp_branch_rank=a.hint,mtp_separate_transition=a.expert,mtp_remote_span=a.remote,mtp_draft_vocab_size=len(ids),mtp_history_window=a.window,mtp_continuation_width=a.width,
             mtp_continuation_expansion=a.expansion,mtp_continuation_embedding=a.embed,mtp_continuation_blocks=a.blocks)
    net=HistoryDraft(SimpleNamespace(**cfg)).cuda()
    if a.resume:
        miss,extra=net.load_state_dict(load_file(str(a.resume)),strict=False)
        assert not extra and all(k.startswith(('remote_','plan_norm.','early_block.','branch.','mem_lat.','memory_basis','global_bias','policy_memory.','neighbor_','planes_','full_','deltas.','bank.','native_')) for k in miss), (miss,extra)
    else:
        with torch.no_grad():
            w=head.float(); _,_,basis=torch.pca_lowrank(w,q=a.width,center=False,niter=2)
            net.head.weight.copy_(w@basis)
            net.anchor.weight.mul_(.5);net.anchor.weight[:,4096:8192]+=basis.T
            ix=json.loads(Path('/model-cache/base/model.safetensors.index.json').read_text())['weight_map']
            name='model.language_model.embed_tokens.weight'
            with safe_open(Path('/model-cache/base')/ix[name],framework='pt') as f:e=f.get_tensor(name)[ids].cuda().float()
            _,_,ev=torch.pca_lowrank(e,q=a.embed,niter=2,center=False)
            net.embed.weight[:-1].copy_(F.rms_norm(e@ev,(a.embed,)));net.embed.weight[-1].zero_()
            net.out_norm.weight.fill_(2.)
            net.value_out.weight.mul_(.4)
            for bl in list(net.blocks)+[net.anchor_block]:bl.down.weight.mul_(.3)
    if net.native_adapter is not None:
        with safe_open(a.work/'ckpt/vocab/model.safetensors',framework='pt') as f:
            net.native_gain.data.copy_(1.+f.get_tensor('mtp.norm.weight').float())
    if net.neighbor_span:
        assert a.remote and net.neighbor_span>=2 and net.extra_memory
        for name,v in load_file(a.work/'ckpt/semantic_planes.safetensors').items():
            getattr(net,"planes_"+name).data.copy_(v)
    if net.policy_memory is not None:
        assert a.remote
        basis=load_file(a.work/'ckpt/state_basis.safetensors')
        net.policy_memory.basis_k.data.copy_(basis['k']);net.policy_memory.basis_v.data.copy_(basis['v'])
        if a.state_only:
            for name,v in net.named_parameters():
                v.requires_grad_(name.startswith('policy_memory.') and 'basis_' not in name)
    if net.extra_memory:
        with torch.no_grad(), safe_open(a.work/'ckpt/latent_basis.safetensors',framework='pt') as f:
            net.memory_basis.copy_(f.get_tensor('basis'))
        if not a.resume or 'mem_lat.weight' in miss:net.mem_lat.weight.data.mul_(.1)
    if net.early_block is not None and (not a.resume or 'early_block.norm.weight' in miss):
        net.early_block.load_state_dict(net.blocks[0].state_dict())
    data_root=a.dataset or a.hint_dir or a.work
    paths=sorted((data_root/'features').glob('*.safetensors'))
    tr=[p for p in paths if int(p.stem)%a.val_mod];va=[p for p in paths if int(p.stem)%a.val_mod==0]
    random.Random(913).shuffle(tr);random.Random(701).shuffle(va)
    hintpath=data_root/'anchors' if a.hint else None
    inv=torch.full((248320,),len(ids),device='cuda',dtype=torch.long);inv[ids.cuda()]=torch.arange(len(ids),device='cuda')
    if a.hint_only:
        for name,v in net.named_parameters():v.requires_grad_(name.startswith('branch.'))
    shard=tr[(rank+a.rank*world)::world*a.shards]
    def pool(paths):
        return inputs(paths,a.cap,a.remote,hintpath,inv,a.semantic or a.memory_latents,a.state_memory,bool(a.focus),a.neighbor_span,a.full_taps,a.bank,a.native_rank)
    train=None if a.eval_only else pool(shard)
    val=inputs(va,max(a.val+5000,a.val_cap),a.remote,hintpath,inv,a.semantic or a.memory_latents,a.state_memory,bool(a.focus),a.neighbor_span,a.full_taps,a.bank,a.native_rank)
    weights=torch.tensor([.93**i for i in range(a.depth)],device='cuda');weights/=weights.sum()
    model=Objective(net,head,a.depth,weights,not a.no_copy,a.stable_loss,a.aux,a.semantic,a.block_grad)
    compiled=model if a.eager else torch.compile(model,dynamic=False)
    trainmodel=compiled
    if world>1:trainmodel=torch.nn.parallel.DistributedDataParallel(compiled,device_ids=[local],gradient_as_bucket_view=True,broadcast_buffers=False,static_graph=True)
    torch.manual_seed(a.seed+rank+783)
    params=model.parameters()
    if net.native_adapter is not None:
        adapted=net.native_adapter.weight
        params=[{'params':[p for p in params if p is not adapted],'lr_factor':1.},
                {'params':[adapted],'lr_factor':.55}]
    optim=torch.optim.AdamW(params,lr=a.lr,betas=(.9,.98),weight_decay=.008,fused=True)
    ixv=torch.linspace(0,len(val['h'])-1,min(a.val,len(val['h'])),device='cuda').long()
    @torch.no_grad()
    def focus(ds):
        # Estimate each capped trajectory's pace using the starting drafter,
        # then overweight the difficult capped examples. Estimates use only
        # its sampled training/validation prefix, never benchmark prompts.
        lt=ds['layout'];n=96
        ids=lt[:,:1]+lt[:,1:2]*torch.arange(n,device='cuda')[None,:]//n
        vals=[]
        for group in ids.flatten().split(a.batch):
            with torch.autocast('cuda',torch.bfloat16):
                v=model(ds,group,torch.ones(4,device='cuda'),True)[2][:,:6].sum(1)
            vals.append(v)
        pace=torch.cat(vals).reshape(-1,n).mean(1)
        cap=lt[:,2].bool()
        if cap.any():
            low,mid,hi=torch.quantile(pace[cap],torch.tensor([.15,.35,.75],device='cuda'))
            weight=1.+a.focus*(1.-((pace-low)/(hi-low).clamp_min(.04)).clamp(0,1)).square()*cap
            slow=cap&(pace<=mid)
            print('pace capped 15/35/75 percentiles',float(low),float(mid),float(hi),'slow caps',int(slow.sum()),flush=True)
        else:
            weight=torch.ones_like(pace);slow=cap
        ds['focus_weight']=weight/(weight*lt[:,1]).sum()*lt[:,1].sum()
        ds['slow']=slow
    if a.focus:
        if train is not None:focus(train)
        focus(val)
    @torch.no_grad()
    def validate():
        ag=[[],[],[]]
        # Keep validation independent from compiled training graphs.
        for ii in ixv.split(a.batch):
            with torch.autocast('cuda',torch.bfloat16): vals=model(val,ii,torch.ones(4,device='cuda'),True)
            for arr,v in zip(ag,vals):arr.append(v)
        c,o,b=[torch.cat(x) for x in ag]
        cap=val['cap'][ixv]
        cv=lambda x:[round(v,5) for v in x.mean(0).tolist()]
        result=dict(ce=cv(c),overlap=cv(o),block=cv(b),block_cap=cv(b[cap]) if cap.any() else cv(b),N=len(ixv))
        if 'slow' in val:
            hard=val['slow'][val['group'][ixv].long()]
            if hard.any():result['block_slow_cap']=cv(b[hard])
        return result
    if a.eval_only:
        # Native/continuation interpolation and temperature calibration, on validation only.
        def show(label):
            values=validate();print('EVAL',label,json.dumps(values),flush=True)
        show('as_trained')
        if a.calibrate:
            gain,temp,pdepth=[float(t) for t in (net.first_gain,net.first_temp,net.ptr_depth[0])]
            with torch.no_grad():
                net.first_gain.mul_(0.);net.first_temp.fill_(1.);net.ptr_depth[0].fill_(-100.)
                show('native')
                for scale in (.25,.5,.75):
                    net.first_gain.fill_(gain*scale);net.first_temp.fill_(1.+(temp-1.)*scale)
                    net.ptr_depth[0].fill_(pdepth+math.log(scale));show('root_'+str(scale))
        return
    if a.hint_only and rank==0:
        print('INIT',json.dumps(validate()),flush=True)
    # For the boundary fits only, average parameter values across late
    # validation intervals. This is outside both the optimizer and the
    # inference graph; selection uses the same held-out prefix criterion.
    late_count=0;late_mean={};late_ema={}
    def consider(metrics,tag,step):
        nonlocal best
        score=sum(metrics['block'][:6])+.5*sum(metrics['block_cap'][:6])
        if 'block_slow_cap' in metrics:score+=.75*sum(metrics['block_slow_cap'][:6])
        print(tag,step,json.dumps(metrics),round(score,5),flush=True)
        if score>best:
            best=score;tmp=out/'student.tmp'
            save_file({k:v.detach().cpu().bfloat16() for k,v in net.state_dict().items()},str(tmp))
            tmp.replace(out/'student.safetensors')
            (out/'arch.json').write_text(json.dumps(dict(config=cfg,step=step,metrics=metrics,selection=tag),indent=1))
    def update_average():
        nonlocal late_count
        late_count+=1
        for k,v in net.state_dict().items():
            x=v.detach().cpu().float()
            if late_count==1:
                late_mean[k]=x;late_ema[k]=x.clone()
            else:
                late_mean[k].lerp_(x,1./late_count);late_ema[k].lerp_(x,.22)
    best=0;t0=time.monotonic()
    if a.span_finetune and rank==0:
        consider(validate(),'INITIAL',0)
    if a.span_finetune and world>1:torch.distributed.barrier()
    for step in range(1,a.steps+1):
        if step==a.refresh_at and step>1:
            # Training resident labels are capped by physical GPU memory. The
            # first and reversed pools together cover the shuffled rank shard;
            # keep the optimizer, LR schedule, and validation set unchanged.
            if world>1:torch.distributed.barrier()
            optim.zero_grad(set_to_none=True)
            del loss, train
            torch.cuda.empty_cache()
            train=pool(list(reversed(shard)))
            if a.focus:focus(train)
            if world>1:torch.distributed.barrier()
        frac=step/a.steps
        phase=1. if a.resume else min(1.,max(0.,(frac-a.warm)/.18))
        coeff=torch.tensor([1.-(.58 if a.stable_loss else .80)*phase,.55*phase,.65*phase,.28*phase],device='cuda')
        if a.span_finetune:
            t=min(1.,frac/.32)
            coeff=torch.tensor([.42-.12*t,.55-.08*t,.65+.46*t,.28+.1*t],device='cuda')
        ix=torch.randint(len(train['h']),(a.batch,),device='cuda')
        with torch.autocast('cuda',torch.bfloat16):loss=trainmodel(train,ix,coeff)
        optim.zero_grad(set_to_none=True);loss.backward()
        for group in optim.param_groups:
            group['lr']=group.get('lr_factor',1.)*a.lr*min(1.,step/240)*(.08+.92*(math.cos(math.pi*frac)+1.)/2)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optim.step()
        if step in (1,20,100) or step%200==0:
            if rank==0:print('step',step,'loss',round(loss.item(),5),'seconds',round(time.monotonic()-t0,1),flush=True)
        if step%a.val_every==0 or step==a.steps:
            if rank==0:
                consider(validate(),'VAL',step)
                if a.average_checkpoints and step>=a.steps*.30:
                    update_average()
            if world>1:torch.distributed.barrier()
    if rank==0 and a.average_checkpoints and late_count>=2:
        for tag,weights in [('LATE_MEAN',late_mean),('LATE_EMA',late_ema)]:
            net.load_state_dict(weights)
            consider(validate(),tag,a.steps)
    if rank==0 and a.span_finetune and a.resume:
        # Neighboring fits have the same architecture and parameterization.
        # A held-out comparison can retain part of the earlier fit without a
        # second network (or any interpolation cost) at generation time.
        parent=load_file(str(a.resume));chosen=load_file(str(out/'student.safetensors'))
        if parent.keys()==chosen.keys() and all(parent[k].shape==v.shape for k,v in chosen.items()):
            for alpha in (.35,.7):
                weights={k:torch.lerp(parent[k].float(),v.float(),alpha).bfloat16()
                         for k,v in chosen.items()}
                net.load_state_dict(weights)
                consider(validate(),f'PARENT_MIX_{alpha:g}',a.steps)
    if world>1:torch.distributed.destroy_process_group()
if __name__=='__main__':main()
