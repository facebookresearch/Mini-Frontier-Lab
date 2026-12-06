import sys,json,random,argparse,types
from pathlib import Path
import torch
from safetensors.torch import load_file
from safetensors import safe_open
from types import SimpleNamespace
src=Path(__file__).resolve().parent;sys.path.insert(0,str(src));import train as tr
def main():
 p=argparse.ArgumentParser();p.add_argument('work',type=Path);p.add_argument('run');p.add_argument('--steps',type=int,default=1050);p.add_argument('--dataset',type=Path);a=p.parse_args()
 cfg=json.loads((a.work/'runs'/a.run/'arch.json').read_text())['config']
 torch.manual_seed(719);torch.set_float32_matmul_precision('high');dev='cuda'
 net=tr.HistoryDraft(SimpleNamespace(**cfg)).cuda();net.load_state_dict(load_file(str(a.work/'runs'/a.run/'student.safetensors')))
 net.requires_grad_(False)
 with safe_open(a.work/'ckpt/vocab/model.safetensors',framework='pt') as f:head=f.get_tensor('draft_head.weight').cuda()
 t=torch.nn.Parameter(torch.zeros(8,device=dev));bias=torch.nn.Parameter(torch.zeros(8,device=dev))
 orig=net.scores
 def scores(self,state,native,d,*cs):
    logits,g,w=orig(state,native,d,*cs)
    # Odds shift keeps an empty pointer at exactly zero.
    gain=bias[d].clamp(-2.,2.).exp()
    factor=gain/(1.+g*(gain-1.))
    return logits.float()*t[d].clamp(-.5,.5).exp(),g*factor,w*factor[:,None]
 net.scores=types.MethodType(scores,net)
 m=tr.Objective(net,head,8,torch.ones(8,device=dev)/8.,True,True,block_grad=1.)
 allp=sorted(((a.dataset or a.work)/'features').glob('*.safetensors'))
 train=[f for f in allp if int(f.stem)%53 and int(f.stem)%11==0]
 val=[f for f in allp if not int(f.stem)%53];random.Random(701).shuffle(val);random.Random(802).shuffle(train)
 def ds(paths,cap):
    return tr.inputs(paths,cap,True,None,None,True,cfg.get('mtp_policy_memory'),False,cfg.get('mtp_neighbor_span'),cfg.get('mtp_full_taps'),cfg.get('mtp_counterfactual_bank'),cfg.get('mtp_build_native_rank'))
 train=ds(train,460000);val=ds(val,120000)
 ixv=torch.linspace(0,len(val['h'])-1,36000,device=dev).long()
 coeff=torch.tensor([.035,.17,.95,.4],device=dev)
 @torch.no_grad()
 def validate():
    o=[];bs=[]
    for ix in ixv.split(192):
        with torch.autocast('cuda',torch.bfloat16):ce,ov,bk=m(val,ix,coeff,True)
        o.append(ov);bs.append(bk)
    o=torch.cat(o);b=torch.cat(bs);cap=val['cap'][ixv]
    return {'overlap':o.mean(0).tolist(),'block':b.mean(0).tolist(),'block_cap':b[cap].mean(0).tolist()}
 base=validate();print('base',json.dumps(base),flush=True)
 score=lambda v:sum(v['block'][:6])+.8*sum(v['block_cap'][:6])
 best=score(base);found={'scales':[1.]*8,'bias':[0.]*8,'score':best}
 op=torch.optim.Adam((t,bias),lr=.003)
 for step in range(1,a.steps+1):
    ix=torch.randint(len(train['h']),(240,),device=dev)
    with torch.autocast('cuda',torch.bfloat16):loss=m(train,ix,coeff)
    op.zero_grad();loss.backward();op.step()
    if step%150==0:
        valr=validate();sc=score(valr);vals=t.detach().clamp(-.5,.5).exp().tolist();dd=bias.detach().clamp(-2.,2.).tolist()
        print('temp',step,round(sc-score(base),6),[round(x,3) for x in vals],flush=True)
        if sc>best:best=sc;found={'scales':vals,'bias':dd,'score':sc,'base_score':score(base),'val':valr}
 out=a.work/'runs'/a.run/'temperature.json';out.write_text(json.dumps(found,indent=2))
if __name__=='__main__':main()
