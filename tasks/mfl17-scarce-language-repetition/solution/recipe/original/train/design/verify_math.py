import sys
sys.path.insert(0,'/app/runs/main/code')
import torch
from train_xent import mean_ce
from flash_attention import _fa3,packed_attention
torch.manual_seed(813)
x=torch.randn((2,8,65536),device='cuda',dtype=torch.bfloat16,requires_grad=True)
y=torch.randint(65535,(2,8),device='cuda')
y[0,2]=65535
ce=mean_ce(x,y,15.0)
grad,=torch.autograd.grad(ce,x)
a=x.detach().clone().requires_grad_()
base=torch.nn.functional.cross_entropy((15*(a.float()/15).tanh()).view(-1,65536),y.flatten(),ignore_index=65535,reduction='sum')/y.numel()
ref,=torch.autograd.grad(base,a)
print('fused CE loss / reference',float(ce.detach()),float(base.detach()),'max abs grad difference',float((grad-ref).abs().max()),flush=True)
assert torch.allclose(ce,base,atol=2e-5) and torch.allclose(grad,ref,atol=2e-7,rtol=.009)
q,k,v=[torch.randn(2,192,h,128,dtype=torch.bfloat16,device='cuda',requires_grad=True) for h in [12,6,6]]
cuts=[0,77,192,200,298,384]
bounds=torch.tensor(cuts+[384]*24,device='cuda',dtype=torch.int32)
out=packed_attention(q,k,v,bounds,192,(128,0))
flat=[z.flatten(0,1) for z in (q,k,v)]
ctrl=torch.cat([_fa3.flash_attn_func(*(z[l:r][None] for z in flat),causal=True,window_size=(128,0)).squeeze(0) for l,r in zip(cuts,cuts[1:])]).view_as(out)
diff=(out.float()-ctrl.float()).abs()
scale=torch.randn_like(out)
g=torch.autograd.grad(out,(q,k,v),grad_outputs=scale)
gg=torch.autograd.grad(ctrl,(q,k,v),grad_outputs=scale)
print('varlen attention max/mean discrepancy',diff.max().item(),diff.mean().item(),'gradient mean discrepancies',[(a-b).float().abs().mean().item() for a,b in zip(g,gg)],flush=True)
assert diff.mean()<.0005 and max((a-b).float().abs().mean().item() for a,b in zip(g,gg))<.003
