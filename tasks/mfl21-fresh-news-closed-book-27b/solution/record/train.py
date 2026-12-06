#!/usr/bin/env python3
"""DDP all-language-linear LoRA, assistant-masked CE and optional frozen-base forward KL.
The reference pass disables the adapter; vision, embeddings and output head remain frozen.
Full-vocabulary KL/CE uses a chunked frozen-head analytic backward to bound memory.
"""
import argparse,os,json,time,math,random,datetime,contextlib,shutil
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForImageTextToText,AutoConfig
from peft import get_peft_model,PeftModel,LoraConfig

class FrozenHeadLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx,h,ref,w,labels,ce_weight,kl_weight,chunk_size):
        n=h.shape[0];grad=torch.empty_like(h);total=torch.zeros((),device=h.device,dtype=torch.float32)
        ce_total=torch.zeros_like(total);kl_total=torch.zeros_like(total)
        for start in range(0,n,chunk_size):
            end=min(n,start+chunk_size);hs=h[start:end];y=labels[start:end]
            logits=(hs@w.T).float();logp=torch.log_softmax(logits,dim=-1);p=logp.exp()
            ce=-logp.gather(1,y[:,None]).sum();ce_total+=ce
            if kl_weight:
                rlogp=torch.log_softmax((ref[start:end]@w.T).float(),dim=-1);rp=rlogp.exp()
                kl=(rp*(rlogp-logp)).sum();kl_total+=kl
                dg=(ce_weight+kl_weight)*p-kl_weight*rp
                del rlogp,rp
            else:dg=ce_weight*p
            dg.scatter_add_(1,y[:,None],torch.full((end-start,1),-ce_weight,device=h.device,dtype=torch.float32))
            dg.div_(n)
            grad[start:end]=dg.to(w.dtype)@w
            del logits,logp,p,dg
        ctx.save_for_backward(grad)
        total=(ce_weight*ce_total+kl_weight*kl_total)/n
        # Diagnostics are detached and do not contribute gradients independently.
        return total,ce_total/n,kl_total/n
    @staticmethod
    def backward(ctx,g,unused_ce,unused_kl):
        grad,=ctx.saved_tensors
        return grad*g,None,None,None,None,None,None

class LossModel(torch.nn.Module):
    def __init__(self,net,chunk):
        super().__init__();self.net=net;self.chunk=chunk
        self.frozen_adapter_params=[p for n,p in net.named_parameters() if 'lora_' in n and not p.requires_grad]
    def forward(self,x,labels,ce=1.,kl=0.):
        core=self.net.get_base_model().model
        mask=labels[:,1:].reshape(-1)!=-100
        ys=labels[:,1:].reshape(-1)[mask]
        ref=None
        if kl:
            with torch.no_grad(),self.net.disable_adapter():
                ref=core(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False)[0]
                ref=ref[:,:-1,:].reshape(-1,ref.shape[-1])[mask].contiguous()
            # PEFT enable_adapter resets requires_grad on all active adapter tensors.
            # Restore intentional partial-layer freezing before the student pass.
            for p in self.frozen_adapter_params:p.requires_grad_(False)
        hs=core(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False)[0]
        hs=hs[:,:-1,:].reshape(-1,hs.shape[-1])[mask].contiguous()
        w=self.net.get_base_model().lm_head.weight
        loss,hard,soft=FrozenHeadLoss.apply(hs,ref,w,ys,ce,kl,self.chunk)
        return loss,hard.detach(),soft.detach()

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',default='/models/Qwen3.8-27B');p.add_argument('--data',required=True);p.add_argument('--out',required=True)
    p.add_argument('--steps',type=int,default=1400);p.add_argument('--stop-after',type=int,default=0,help='Stop at this update without changing the planned LR schedule.');p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--warmup',type=int,default=50);p.add_argument('--min-lr',type=float,default=.15)
    p.add_argument('--train-top-layers',type=int,default=0);p.add_argument('--train-module-set',choices=['all','attention','mlp'],default='all')
    p.add_argument('--rank',type=int,default=64);p.add_argument('--seed',type=int,default=20261110);p.add_argument('--resume-adapter');p.add_argument('--save-every',type=int,default=500)
    p.add_argument('--grad-accum',type=int,default=1);p.add_argument('--loss-chunk',type=int,default=128);p.add_argument('--attn',default='sdpa')
    p.add_argument('--coverage-weight',type=float,default=0.0)
    p.add_argument('--knowledge-weight',type=float,default=.70);p.add_argument('--negative-weight',type=float,default=.15);p.add_argument('--retention-weight',type=float,default=.15)
    p.add_argument('--onpolicy-weight',type=float,default=0.);p.add_argument('--onpolicy-kl',type=float,default=1.0)
    p.add_argument('--retention-kl',type=float,default=1.0);p.add_argument('--negative-kl',type=float,default=.3);p.add_argument('--retention-ce',type=float,default=.3)
    p.add_argument('--max-norm',type=float,default=1.0);a=p.parse_args()
    os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
    local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
    torch.set_num_threads(4)
    dist.init_process_group('nccl',timeout=datetime.timedelta(hours=2),device_id=torch.device(f'cuda:{local}'))
    rank,world=dist.get_rank(),dist.get_world_size();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(a.seed);random.seed(a.seed);np.random.seed(a.seed)
    def log(x):
        if rank==0:
            x['unix']=time.time();print(json.dumps(x),flush=True)
            with (out/'log.jsonl').open('a') as f:f.write(json.dumps(x)+'\n')
    t=time.time();data={}
    manifest=json.load(open(Path(a.data)/'manifest.json'))
    for kind in ['knowledge','negative','retention','onpolicy','coverage']:
        f=Path(a.data)/f'{kind}.npz'
        if f.exists():
            z=np.load(f);data[kind]={'x':z['input_ids'],'y':z['labels']}
    log({'event':'data','blocks':{k:len(v['x']) for k,v in data.items()},'args':vars(a),'manifest':manifest})
    cfg=AutoConfig.from_pretrained(a.model,local_files_only=True)
    net=AutoModelForImageTextToText.from_pretrained(a.model,config=cfg,dtype=torch.bfloat16,device_map={'':local},low_cpu_mem_usage=True,local_files_only=True,attn_implementation=a.attn)
    net.config.use_cache=False;net.config.text_config.use_cache=False
    targets=[n for n,m in net.named_modules() if isinstance(m,torch.nn.Linear) and not any(x in n.lower() for x in ['visual','vision','lm_head']) and n.rsplit('.',1)[-1] not in ('gate','router','classifier')]
    if a.resume_adapter:net=PeftModel.from_pretrained(net,a.resume_adapter,is_trainable=True,torch_device=f'cuda:{local}')
    else:net=get_peft_model(net,LoraConfig(r=a.rank,lora_alpha=2*a.rank,target_modules=targets,lora_dropout=0.,bias='none',task_type='CAUSAL_LM'))
    if a.train_top_layers or a.train_module_set!='all':
        import re
        cutoff=cfg.text_config.num_hidden_layers-a.train_top_layers if a.train_top_layers else 0
        for name,param in net.named_parameters():
            if not param.requires_grad:continue
            match=re.search(r'\.layers\.(\d+)\.',name)
            allowed=bool(match) and int(match.group(1))>=cutoff
            if a.train_module_set=='attention':allowed=allowed and '.mlp.' not in name
            elif a.train_module_set=='mlp':allowed=allowed and '.mlp.' in name
            if not allowed:param.requires_grad_(False)
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});net.train()
    lossmod=LossModel(net,a.loss_chunk)
    ddp=DDP(lossmod,device_ids=[local],broadcast_buffers=False,find_unused_parameters=True,gradient_as_bucket_view=True)
    params=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=0.,betas=(.9,.95))
    rng=random.Random(a.seed+551);kinds=list(data)
    weights={'knowledge':a.knowledge_weight,'negative':a.negative_weight,'retention':a.retention_weight,'onpolicy':a.onpolicy_weight,'coverage':a.coverage_weight}
    order={};ptr={}
    for k in kinds:
        order[k]=list(range(len(data[k]['x'])));rng.shuffle(order[k]);ptr[k]=0
    def next_ids(kind,count):
        outids=[]
        while len(outids)<count:
            if ptr[kind]==len(order[kind]):rng.shuffle(order[kind]);ptr[kind]=0
            take=min(count-len(outids),len(order[kind])-ptr[kind]);outids+=order[kind][ptr[kind]:ptr[kind]+take];ptr[kind]+=take
        return outids
    schedule=random.Random(a.seed+81).choices(kinds,weights=[weights[k] for k in kinds],k=a.steps)
    log({'event':'init','seconds':time.time()-t,'trainable':sum(p.numel() for p in params),'targets':len(targets),'memory_gb':torch.cuda.max_memory_allocated()/1e9})
    train_start=time.time()
    for step,kind in enumerate(schedule):
        frac=(step-a.warmup)/max(1,a.steps-a.warmup)
        lr=a.lr*((step+1)/max(1,a.warmup) if step<a.warmup else a.min_lr+(1-a.min_lr)*.5*(1+math.cos(math.pi*frac)))
        for g in opt.param_groups:g['lr']=lr
        opt.zero_grad(set_to_none=True);vals=torch.zeros(3,device=local)
        ids=next_ids(kind,world*a.grad_accum)
        ce=0. if kind=='onpolicy' else (a.retention_ce if kind=='retention' else 1.)
        kl=a.onpolicy_kl if kind=='onpolicy' else a.retention_kl if kind=='retention' else a.negative_kl if kind=='negative' else 0.
        for accum in range(a.grad_accum):
            i=ids[accum*world+rank]
            x=torch.tensor(data[kind]['x'][i:i+1],device=local,dtype=torch.long)
            y=torch.tensor(data[kind]['y'][i:i+1],device=local,dtype=torch.long)
            ctx=ddp.no_sync() if accum<a.grad_accum-1 else contextlib.nullcontext()
            with ctx:
                loss,hard,soft=ddp(x,y,ce,kl)
                if not torch.isfinite(loss):raise RuntimeError(f'nonfinite loss at {step}')
                if step==0:log({'event':'first_forward','loss':loss.item(),'ce':hard.item(),'kl':soft.item(),'kind':kind})
                (loss/a.grad_accum).backward()
            vals+=torch.stack([loss.detach(),hard,soft])/a.grad_accum
        bad=[n for n,p in net.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        if bad:
            log({'event':'bad_grads','step':step+1,'names':bad[:40],'total':len(bad)});raise RuntimeError('nonfinite gradients')
        gn=torch.nn.utils.clip_grad_norm_(params,a.max_norm,error_if_nonfinite=True);opt.step()
        if (step+1)%5==0 or step==0:
            dist.all_reduce(vals);vals/=world
            log({'event':'step','step':step+1,'kind':kind,'loss':vals[0].item(),'ce':vals[1].item(),'kl':vals[2].item(),'grad_norm':float(gn),'lr':lr,'seconds':time.time()-train_start,'tokens_per_s':(step+1)*world*a.grad_accum*x.shape[1]/(time.time()-train_start),'memory_gb':torch.cuda.max_memory_allocated()/1e9})
        if (step+1)%a.save_every==0 or step+1==a.steps or step+1==a.stop_after:
            dist.barrier()
            if rank==0:
                target=out/f'adapter_{step+1:05}'
                net.save_pretrained(target,safe_serialization=True)
                (target/'training_step.json').write_text(json.dumps({'step':step+1,'args':vars(a)}))
                log({'event':'save','step':step+1,'path':str(target)})
            dist.barrier()
        if a.stop_after and step+1>=a.stop_after:break
    log({'event':'done','seconds':time.time()-t,'training_seconds':time.time()-train_start})
    dist.barrier();dist.destroy_process_group()
if __name__=='__main__':main()
