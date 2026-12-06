"""Fit fixed group-64 INT4 proposal weights to the student activation metric.

The calibration examples are committed training histories. No evaluation
prompt, target parameter or target sampling operation enters this procedure.
"""
import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from rounding import transform

@torch.no_grad()
def full(w, h):
    # H = E[x x^T]. Use a damped upper inverse Cholesky factor. The triangular
    # solves shift each group's rounding residual into later input channels.
    k = w.shape[1]
    diag = h.diag().clamp_min(1.e-8)
    h.diagonal().add_(.07 * diag.mean())
    u = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    n = len(w)
    codes = torch.empty((k // 8, n), dtype=torch.int32, device=w.device)
    scales = torch.empty((k // 64, n), dtype=torch.bfloat16, device=w.device)
    chunks = [a.float().contiguous() for a in w.split(4096)]
    for j in range(0, k, 64):
        sl = slice(j,j+64)
        upper = u[sl,sl]
        inter = None if j+64==k else torch.linalg.solve_triangular(upper,u[sl,j+64:],upper=True).bfloat16().contiguous()
        dl = diag[sl]
        coeff = (upper/upper.diag()[:,None]).triu(1)
        metric = torch.cat((coeff,(dl/dl.mean())[None,:]),0).half().contiguous().unsqueeze(0)
        for t,a in enumerate(chunks):
            b = a[:,sl].bfloat16().contiguous()
            q = torch.empty((8,len(b)),device=w.device,dtype=torch.int32)
            s = torch.empty((1,len(b)),device=w.device,dtype=torch.bfloat16)
            transform(b,metric,q=q,sc=s)
            rows = slice(t*4096,t*4096+len(b))
            codes[j//8:j//8+8,rows]=q
            scales[j//64,rows]=s[0]
            if inter is not None:
                hat = transform(b,metric)
                residual = (a[:,sl]-hat.float()).bfloat16()
                a[:,j+64:]-=(residual@inter).float()
    return codes.cpu(),scales.cpu()

@torch.no_grad()
def calibration(work, family, dataset, trajectories, per_row, gates):
    src = Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(src))
    from train import HistoryDraft,Objective,inputs
    run = work/'runs'/family
    cfg = json.loads((run/'arch.json').read_text())['config']
    m = HistoryDraft(SimpleNamespace(**cfg)).cuda().eval()
    m.load_state_dict(load_file(str(run/'student.safetensors')))
    with safe_open(work/'ckpt/vocab/model.safetensors',framework='pt') as sf:
        head = sf.get_tensor('draft_head.weight').cuda()
    obj = Objective(m,head,8,torch.ones(8,device='cuda')/8,True,True).eval()
    obj.cache_readout = True
    cov = {}
    count = {}
    def accumulate(key,x):
        with torch.autocast('cuda',enabled=False):
            x=x.detach().reshape(-1,x.shape[-1]).float()
            if key not in cov:cov[key]=torch.zeros(x.shape[-1],x.shape[-1],device='cuda')
            cov[key].addmm_(x.T,x)
            count[key]=count.get(key,0)+len(x)
    def prehook(key):
        def hook(module,args):accumulate(key,args[0])
        return hook
    if gates:
        m.anchor_block.gate_up.register_forward_pre_hook(prehook('anchor'))
        m.blocks[1].gate_up.register_forward_pre_hook(prehook('shared'))
        for i,delta in enumerate(m.deltas):
            delta.gate_up.in_proj.register_forward_pre_hook(prehook(f'gate{i}'))
    paths = sorted(p for p in (dataset/'features').glob('*.safetensors') if int(p.stem)%53)
    rng = random.Random(61839);rng.shuffle(paths)
    if not paths:raise ValueError('no calibration training trajectories')
    paths = paths[:trajectories];total=0
    for part in range(0,len(paths),6):
        ds = inputs(paths[part:part+6],1_000_000,remote=True,latent=True,track=True,
                    neighbors=cfg['mtp_neighbor_span'],full_taps=cfg['mtp_full_taps'],
                    bank=True,native_rank=cfg['mtp_build_native_rank'])
        picks = []
        for start,size,_ in ds['layout'].tolist():
            picks.extend(rng.sample(range(start,start+size),min(per_row,size)))
        for ix in torch.as_tensor(picks,device='cuda').long().split(192):
            if not len(ix):continue
            with torch.autocast('cuda',torch.bfloat16):
                z = obj(ds,ix,torch.ones(4,device='cuda'),metrics=True)
            accumulate('native',z['z'])
            for i,sl in enumerate((slice(0,2),slice(2,4),slice(4,8))):
                accumulate(f'head{i}',z['u'][:,sl])
            total+=len(ix)
        del ds
    print('calibration',len(paths),'trajectories',total,'anchors',count,flush=True)
    return {k:h.div_(count[k]) for k,h in cov.items()}

def projection_weights(state):
    def get(k):return state[k].cuda()
    def merge(base,low):
        return (get(base).float()+get(low+'out_proj.weight').float()@get(low+'in_proj.weight').float()).bfloat16()
    for i in range(3):
        key=f'student.deltas.{i}.'
        head=merge('student.head.weight',key+'head.')
        v,k=head.shape;combined=head.new_zeros(v+128,k)
        combined[:v]=head;combined[v:v+96]=get('student.ptr_q.weight')
        combined[v+96:v+97]=get('student.ptr_gate.weight')
        if 'student.calibration.project.weight' in state:
            combined[v+97:v+115]=get('student.calibration.project.weight')
        yield f'head{i}',combined
    yield 'native',get('draft_head.weight')
    yield 'anchor',get('student.anchor_block.gate_up.weight')
    yield 'shared',get('student.blocks.1.gate_up.weight')
    for i,block in enumerate(('early_block','blocks.0','blocks.0')):
        yield f'gate{i}',merge(f'student.{block}.gate_up.weight',f'student.deltas.{i}.gate_up.')

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path);p.add_argument('family')
    p.add_argument('dataset',type=Path);p.add_argument('base',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--trajectories',type=int,default=384);p.add_argument('--per-row',type=int,default=160)
    p.add_argument('--heads-only',action='store_true')
    args=p.parse_args();torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    cov=calibration(args.work,args.family,args.dataset,args.trajectories,args.per_row,not args.heads_only)
    state=load_file(str(args.base/'model.safetensors'))
    for key,w in projection_weights(state):
        if key not in cov:continue
        code,scale=full(w,cov.pop(key))
        prefix='student.packed.'+key+'.'
        state[prefix+'codes']=code;state[prefix+'scales']=scale
        print('packed',key,list(w.shape),flush=True)
    if cov:raise ValueError(list(cov))
    args.out.mkdir(exist_ok=True,parents=True)
    save_file(state,str(args.out/'model.safetensors'),metadata={'format':'pt'})
    cfg=json.loads((args.base/'config.json').read_text());cfg['text_config']['mtp_packed_readout']=True
    if not args.heads_only:cfg['text_config']['mtp_packed_gates']=True
    (args.out/'config.json').write_text(json.dumps(cfg))
if __name__=='__main__':main()
