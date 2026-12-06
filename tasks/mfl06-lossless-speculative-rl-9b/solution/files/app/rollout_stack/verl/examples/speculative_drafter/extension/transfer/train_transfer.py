"""Learn a sparse correction to the frozen proposal from previous verified rows."""
import argparse,json,random,time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file,save_file
V=16384
def prepare(x):
    # The index of the first occurrence of each candidate ID is sufficient.
    ids=x['h_ids'].int().flatten(1);sort,order=ids.sort(1)
    read=x['top'].int();b,D,R=read.shape;k=sort.shape[1]
    idx=torch.searchsorted(sort,ids).short()
    ind=torch.searchsorted(sort,read.flatten(1)).reshape_as(read).clamp_max(k-1)
    at=sort.gather(1,ind.flatten(1)).view_as(read);ind=(torch.where(at==read,ind,k)).short()
    first=F.pad(sort[:,1:]!=sort[:,:-1],(1,0),value=True)&(sort<V)
    x.update(order=order.short(),key=idx,readkey=ind,unique=first)
    return x
class Transfer(nn.Module):
    def __init__(self):
        super().__init__();self.a=nn.Linear(22,28);self.c=nn.Linear(28,9)
        self.c.weight.data.mul_(.15);self.c.bias.data.zero_()
        with torch.no_grad():self.c.bias[:7].copy_(torch.tensor([-.1,.08,.08,.01,.01,.5,.0]))
    def forward(self,x):
        B,D,K=x['q'].shape;D0=6
        cur=x['c_rep'].contiguous().view(torch.float8_e4m3fn).float()
        old=x['h_rep'].contiguous().view(torch.float8_e4m3fn).float()
        sim=torch.bmm(cur,old.transpose(1,2))*(1./cur.shape[-1])
        h=x['h_ids'].long();live=x['h_good'];H=h.shape[1]
        valid=(h<V)&live[:,:,None]
        oldpos=x['h_pos'].int();cp=x['c_pos'].int()
        diff=oldpos[:,None,:]-cp[:,:,None]
        reals=x['h_comm'][:,None,:].expand_as(sim)
        tok=(x['h_tok'][:,None,:]==x['c_tok'][:,:,None])
        p0,q0=x['h_pq'].float().unbind(-1)
        curq=x['hq'].float()
        eq=x['ctop'][:,:,None]==h[:,None,:,0]
        qi=q0.masked_fill(~valid,-1.).argmax(-1)
        bestq=h.gather(-1,qi[:,:,None]).squeeze(-1)
        eq_q=x['ctop'][:,:,None]==bestq[:,None,:]
        ar=torch.arange(H,device=sim.device)
        depth=(ar%D0)[None,None,:].expand_as(sim)
        age=(ar//D0)[None,None,:].expand_as(sim)
        d=torch.arange(D,device=sim.device)[None,:,None].expand_as(sim)
        vp=valid[:,None];p=p0[:,None];q=q0[:,None]
        agree_q=(torch.minimum(curq,q)*vp).sum(-1)
        agree_p=(torch.minimum(curq,p)*vp).sum(-1)
        hist_ov=(torch.minimum(q0,p0)*valid).sum(-1)[:,None,:].expand_as(sim)
        pp=p0[:,:,0][:,None,:].expand_as(sim)
        mx=x['cmax'][:,:,None].float().expand_as(sim)
        f=torch.stack((sim,sim.square(),tok.float(),eq.float(),eq_q.float(),
          (diff==0).float(),(diff==-1).float(),diff.float().clamp(-24,8)/8,d.float()/5,depth.float()/5,age.float()/2,reals.float(),agree_q,agree_p,hist_ov,
          curq[:,:,:,0],pp,mx,curq.gather(-1,qi[:,None,:,None].expand(-1,D,-1,-1)).squeeze(-1),
          (curq*p*vp).sum(-1),(curq*q*vp).sum(-1),torch.ones_like(sim)),-1)
        a=self.c(torch.tanh(self.a(f)))
        att=a[...,0].masked_fill(~live[:,None,:],-45.)
        mx0=att.amax(-1,keepdim=True).clamp_min(0.)
        att=(att-mx0).exp()*live[:,None,:];wa=att/(att.sum(-1,keepdim=True)+(-mx0).exp())
        # Transfer target-vs-proposal discrepancies only to the sparse set.
        # Agreement between the old and new proposal moderates each correction.
        eps=.00018
        lp=(p+eps).log();lq=(q+eps).log();ln=(curq+eps).log()
        delta=(lp-lq).clamp(-5,5);prior=(lp-ln).clamp(-5,5)
        corr=(a[...,1,None]*delta.relu()+a[...,2,None]*delta.clamp_max(0)
              +a[...,3,None]*prior.relu()+a[...,4,None]*prior.clamp_max(0))
        rel=torch.sigmoid(a[...,5,None]+a[...,6,None]*(lq-ln).abs().clamp_max(5)
                     +a[...,7,None]*(ln+3.).clamp(-5.,3.)+a[...,8,None]*delta.abs())
        corr=wa[:,:,:,None]*rel*vp*corr
        base=x['q'].float()
        shape=corr.flatten(2).shape
        bias=torch.zeros(shape,dtype=corr.dtype,device=corr.device).scatter_add(-1,x['key'][:,None,:].long().expand(-1,D,-1),corr.flatten(2))
        bias=bias.clamp(-3.,3.)
        sorted_mass=curq.flatten(2).gather(-1,x['order'][:,None,:].long().expand(-1,D,-1))
        Z=1.+(sorted_mass*x['unique'][:,None]*bias.expm1()).sum(-1,keepdim=True)
        b_read=F.pad(bias,(0,1)).gather(-1,x['readkey'].long())
        return base*b_read.exp()/Z.clamp_min(1.e-5),wa.amax(-1),Z.squeeze(-1)
def measure(x,out):
    gt=x['p'].float();q0=x['q'].float();y0=q0[:,:,-1].clamp_min(1.e-15)
    py=gt[:,:,-1];qy=out[:,:,-1]
    valid=x['valid'];tail=(x['top'][:,:,:-1]!=x['top'][:,:,-1:]).all(-1)
    p=gt[:,:,:-1];q=out[:,:,:-1]
    ce=-(p*q.clamp_min(1.e-18).log()).sum(-1)-tail*(py/y0).clamp_max(8.)*qy.clamp_min(1.e-18).log()
    ov=torch.minimum(p,q).sum(-1)+tail*torch.minimum(py,qy)/y0
    a=torch.ones_like(py[:,0]);b=a;block=[]
    for j in range(py.shape[1]):
        val=torch.minimum(b[:,None]*p[:,j],a[:,None]*q[:,j]).sum(-1)+tail[:,j]*torch.minimum(b*py[:,j],a*qy[:,j])/y0[:,j]
        block.append(val)
        an=(a*qy[:,j]/y0[:,j]).clamp_max(24.)
        bn=torch.minimum(an,b*py[:,j]/y0[:,j])
        a=an.detach()+.7*(an-an.detach());b=bn.detach()+.7*(bn-bn.detach())
    return ce,ov,torch.stack(block,1)
def main():
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path);p.add_argument('--steps',type=int,default=3200);p.add_argument('--batch',type=int,default=128);p.add_argument('--cap',type=int,default=200000);p.add_argument('--device',default='cuda');a=p.parse_args()
    torch.manual_seed(191);torch.set_float32_matmul_precision('high');dev=a.device
    parts=[];n=0;paths=sorted(a.data.glob('*.safetensors'));random.Random(416).shuffle(paths)
    for f in paths:
        d=load_file(str(f));p0=prepare(d);parts.append(p0);n+=len(d['q'])
        if n>=a.cap:break
    data={k:torch.cat([x[k] for x in parts]).to(dev) for k in parts[0]};del parts
    va=(data['group']%7==0)&data['valid'].all(-1);tr=(data['group']%7!=0)&data['valid'].all(-1)
    fullval=torch.where(va)[0];train=torch.where(tr)[0];print('blocks',len(train),len(fullval),'groups',data['group'].unique().numel(),flush=True)
    ixv=fullval[torch.linspace(0,len(fullval)-1,min(24000,len(fullval)),device=dev).long()]
    m=Transfer().to(dev);opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.004)
    if min(len(train),len(fullval))<256:
        raise ValueError("too few complete feedback paths in the train/selection folds")
    neutral={k:torch.zeros_like(v,device='cpu') for k,v in m.state_dict().items()}
    save_file(neutral,str(a.out))
    best=0.;tic=time.monotonic()
    @torch.no_grad()
    def validate():
        stats=[]
        for ids in ixv.split(a.batch):
            x={k:z[ids] for k,z in data.items()};out,weights,norm=m(x)
            base=measure(x,x['q'].float());test=measure(x,out)
            high=x['c_pos'][:,0]>12000
            arr=[v.mean(-1) for v in base[:2]]+[base[2].sum(-1)]+[v.mean(-1) for v in test[:2]]+[test[2].sum(-1),high.float(),x['group'].float()]
            stats.append(torch.stack(arr,1))
        s=torch.cat(stats);b=s[:,:3];t=s[:,3:6];h=s[:,6].bool();shift=t-b
        groups=s[:,7].unique();gd=torch.stack([shift[s[:,7]==g].mean(0) for g in groups])
        return dict(base=(b.mean(0)).tolist(),test=t.mean(0).tolist(),gain=shift.mean(0).tolist(),
                    late_gain=shift[h].mean(0).tolist() if h.any() else [],group_gain=gd.mean(0).tolist(),group_se=(gd.std(0)/len(gd)**.5).tolist())
    for i in range(1,a.steps+1):
        ix=train[torch.randint(len(train),(a.batch,),device=dev)]
        x={k:z[ix] for k,z in data.items()};q,g,z=m(x);ce,ov,bk=measure(x,q)
        w=1.+.5*(x['c_pos'][:,0]>11000).float()
        loss=((.15*ce-.4*ov-1.3*bk).mean(-1)*w).mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        opt.param_groups[0]['lr']=.002*(.15+.85*(1-i/a.steps))
        if i%250==0 or i==a.steps:
            r=validate();print('VAL',i,round(time.monotonic()-tic,1),json.dumps(r),flush=True)
            score=r['gain'][2]+.5*(r['late_gain'][2] if r['late_gain'] else 0.)
            if score>best:
                best=score;save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out))
if __name__=='__main__':main()
