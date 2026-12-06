"""A fixed subspace of the native MTP down projection for offline adaptation.
The learned update is merged into the proposal layer before shipping."""
import sys,torch
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file
w=Path(sys.argv[1]);rank=int(sys.argv[2]);torch.manual_seed(8734)
dest=w/'ckpt/native_basis.safetensors'
if dest.exists():
    with safe_open(dest,framework='pt') as f:assert f.get_slice('basis').get_shape()==[rank,12288]
    sys.exit(0)
with safe_open(w/'ckpt/vocab/model.safetensors',framework='pt') as f:
    old=f.get_tensor('mtp.layers.0.mlp.down_proj.weight').cuda().float()
_,_,v=torch.pca_lowrank(old,q=rank,center=False,niter=2)
tmp=dest.with_suffix('.tmp');save_file({'basis':v.T.bfloat16().cpu().contiguous()},str(tmp));tmp.replace(dest)
