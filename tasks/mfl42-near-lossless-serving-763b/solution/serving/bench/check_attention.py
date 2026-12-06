"""Compare attention membership to stock on random scores, ties and wide contexts (one GPU)."""
import torch,sys
from pathlib import Path
import sys
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base/'profiles'/'h200'),str(base/'python')]

import hopper_candidates as cand
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import select_candidate_blocks,apply_candidate_mask
from vllm.triton_utils import triton
torch.manual_seed(74)
D='cuda'
for r,w in ((1,16385),(1,262144),(7,17381),(18,32768),(18,262144),(385,23000),(31,1024)):
 for dist in ('random','quant','tie'):
    x=torch.randn(r,w,device=D)
    if dist=='tie':x.zero_()
    elif dist=='quant':x=x.mul(2).round()
    if r>1:x[1,:18]=-torch.inf
    c1=torch.empty((r,2048),device=D,dtype=torch.int32); c2=torch.empty_like(c1)
    row_ke=torch.randint(max(1,w//3),w+1,(r,),dtype=torch.int32,device=D)
    row_ke[-1]=w
    select_candidate_blocks(x,None,row_ke,2048,8,c1)
    cand.select(x,None,row_ke,2048,8,c2)
    y1=torch.ones_like(x);y2=torch.ones_like(x)
    apply_candidate_mask(y1,None,row_ke,c1,8);cand.apply_mask(y2,None,row_ke,c2,8)
    valid=torch.arange(w,device=D)[None,:]<row_ke[:,None]
    diff=((y1!=y2)&valid).sum(1)
    print(r,w,dist,int(diff.count_nonzero()),int(diff.max()),flush=True)
    assert diff.max().item()==0,(r,w,dist,int(diff.max()))

"""Check the packed-word representation against stock up to the original window."""
import sys,torch

import hopper_candidates as c
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import select_candidate_blocks,apply_candidate_mask
for width in (262145,524285,1048576,1200057):
    r=8;dev='cuda'
    g=torch.Generator(device=dev).manual_seed(913+width)
    starts=torch.tensor([0,3,131071,max(0,width-257),1,31,min(width//2,510011),0],device=dev,dtype=torch.int32)
    ends=torch.minimum(starts+torch.tensor([width,39001,60239,230,3,70316,32084,41991],device=dev,dtype=torch.int32),torch.full_like(starts,width))
    ends[0]=min(width,1048576)
    x=torch.randn((r,width),device=dev,generator=g)
    x[1]=x[1].mul(2).round();x[2].zero_();x[3,:]=-torch.inf
    b1=torch.empty((r,2048),device=dev,dtype=torch.int32);b2=torch.empty((r,4097),device=dev,dtype=torch.int32)
    select_candidate_blocks(x,starts,ends,2048,8,b1)
    c.select(x,starts,ends,2048,8,b2)
    x0=torch.zeros_like(x);x1=torch.zeros_like(x)
    apply_candidate_mask(x0,starts,ends,b1,8);c.apply_mask(x1,starts,ends,b2,8)
    dom=torch.arange(width,device=dev)[None,:];valid=(dom>=starts[:,None])&(dom<ends[:,None])
    assert torch.equal(x0[valid],x1[valid]),width
    print('PASS valid columns incl exact ties and packed offsets',width,flush=True)
