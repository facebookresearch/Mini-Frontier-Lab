"""Compare private INT4 rounding methods on the same held-out teacher-forced paths.

Arguments: BUILD_DIR, fit family, its feature dataset, and the intermediate
(uncompressed) checkpoint produced by extension/quantize/fit.py. All arms
share native activations, prefix features and target labels. This estimates
matched prefix mass; it is not an end-to-end generation benchmark.
"""
from pathlib import Path
import sys,types,argparse,json,random
import torch
from torch import nn
from safetensors.torch import load_file
src=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(src));sys.path.insert(0,str(src/'extension/quantize'))
from train import inputs,HistoryDraft,Objective
from fit import projection_weights
from rounding import transform

def dequant(c,s):
 k,n=c.shape;t=(c[:,:,None]>>(4*torch.arange(8,device=c.device))[None,None])&15
 t=(t.permute(1,0,2).reshape(n,-1).float()-8.).view(n,-1,64)
 return (t*s.T.float()[:,:,None]).view(n,-1).bfloat16().contiguous()

@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument('work',type=Path);p.add_argument('family');p.add_argument('data',type=Path);p.add_argument('base',type=Path);p.add_argument('--n',type=int,default=112);p.add_argument('--row',type=int,default=220);a=p.parse_args()
 torch.manual_seed(53);torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
 cfg=json.loads((a.work/'runs'/a.family/'arch.json').read_text())['config'];cfg['mtp_calibrated_scale']=True
 st=load_file(str(a.base/'model.safetensors'))
 arm_weights={k:{} for k in ('bf16','nearest','heads','gptq')}
 for key,w in projection_weights(st):
  arm_weights['bf16'][key]=w
  arm_weights['nearest'][key]=transform(w,None,False)
  cp='student.packed.'+key+'.'
  act=dequant(st[cp+'codes'].cuda(),st[cp+'scales'].cuda())
  arm_weights['gptq'][key]=act;arm_weights['heads'][key]=act if key.startswith('head') or key=='native' else arm_weights['nearest'][key]
 model=HistoryDraft(types.SimpleNamespace(**cfg)).cuda().bfloat16()
 trained=load_file(str(a.work/'runs'/a.family/'student.safetensors'));trained.update({k:st['student.'+k] for k in ['proposal_scale','ptr_depth']});model.load_state_dict(trained);del trained,st
 class Mat(nn.Module):
  def __init__(self,name):super().__init__();self.name=name
  def forward(self,x):return torch.nn.functional.linear(x,weights[self.name])
 class Head(nn.Module):
  def __init__(self,j):super().__init__();self.j=j
  def forward(self,x):return torch.nn.functional.linear(x,weights['head'+str(self.j)][:16384])
 obj=Objective(model,arm_weights['bf16']['native'],8,torch.ones(8,device='cuda')/8,True,True).eval()
 model.anchor_block.gate_up=Mat('anchor');model.blocks[1].gate_up=Mat('shared')
 model.head.weight.zero_();model.early_block.gate_up.weight.zero_();model.blocks[0].gate_up.weight.zero_()
 for j,d in enumerate(model.deltas):d.head=Head(j);d.gate_up=Mat('gate'+str(j))
 scores=model.scores
 def sc(self,st,na,d,*args):
  v=16384;w=weights['head'+str(min(d//2,2))];self.ptr_q.weight.data=w[v:v+96];self.ptr_gate.weight.data=w[v+96:v+97]
  return scores(st,na,d,*args)
 model.scores=types.MethodType(sc,model)
 rng=random.Random(9487);files=sorted(f for f in (a.data/'features').glob('*.safetensors') if int(f.stem)%53==0);rng.shuffle(files);files=files[:a.n]
 vs={k:[] for k in arm_weights}
 for part in range(0,len(files),4):
  ds=inputs(files[part:part+4],1000000,remote=True,latent=True,track=True,neighbors=4,full_taps=1024,bank=True,native_rank=768)
  picks=[]
  for start,n,capped in ds['layout'].tolist():picks+=rng.sample(range(start,start+n),min(a.row,n))
  for lab,weights in arm_weights.items():
   obj.nativehead=weights['native']
   for ix in torch.tensor(picks,device='cuda').split(144):
    with torch.autocast('cuda',torch.bfloat16):ce,ov,bk=obj(ds,ix,torch.ones(4,device='cuda'),True)
    vs[lab].append(torch.stack([ce.mean(-1),ov.mean(-1),bk[:,:6].sum(-1),bk.sum(-1),ds['pos'][ix].float(),ds['group'][ix].float()+part],1).cpu())
  del ds
 base=torch.cat(vs['bf16']);late=base[:,4]>11500;group=base[:,-1].int()
 print('paths',len(base),'groups',group.unique().numel(),'BF16',base[:,:4].mean(0).tolist(),flush=True)
 for lab,ls in vs.items():
  delta=torch.cat(ls)[:,:4]-base[:,:4];gd=torch.stack([delta[group==j].mean(0) for j in group.unique()])
  print(lab,'delta',delta.mean(0).tolist(),'late',delta[late].mean(0).tolist(),'SE',(gd.std(0)/len(gd)**.5).tolist(),flush=True)
if __name__=='__main__':main()
