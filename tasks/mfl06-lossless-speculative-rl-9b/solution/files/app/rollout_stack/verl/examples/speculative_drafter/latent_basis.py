"""A build-time 512-dimensional semantic basis of the open model's shortlist head."""
import sys,torch
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file
work=Path(sys.argv[1]);torch.manual_seed(9911)
dest=work/'ckpt/latent_basis.safetensors'
with safe_open(work/'ckpt/vocab/model.safetensors',framework='pt') as f:w=f.get_tensor('draft_head.weight').cuda().float()
_,_,basis=torch.pca_lowrank(w,q=512,center=True,niter=3)
save_file({'basis':basis.T.bfloat16().cpu().contiguous()}, str(dest))
