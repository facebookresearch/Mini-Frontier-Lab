"""Fused BF16 soft-capped cross entropy, used only for training.

The reduction is per input token. Ignore synthetic boundary targets (BOS).
Each Triton program reduces a single vocabulary row in FP32.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

@triton.jit
def _fwd(x, y, loss, zbuf, N:tl.constexpr, CAP:tl.constexpr, BLOCK:tl.constexpr):
    row=tl.program_id(0).to(tl.int64)
    j=tl.arange(0, BLOCK)
    s=tl.load(x+row*N+j,mask=j<N,other=-float('inf')).to(tl.float32)
    s=CAP*libdevice.tanh(s/CAP)
    s=tl.where(j<N,s,-float('inf'))
    top=tl.max(s,axis=0)
    z=tl.log(tl.sum(tl.exp(s-top),axis=0))+top
    target=tl.load(y+row)
    correct=tl.load(x+row*N+tl.maximum(target,0)).to(tl.float32)
    correct=CAP*libdevice.tanh(correct/CAP)
    tl.store(loss+row,tl.where((target>=0)&(target!=65535),z-correct,0.))
    tl.store(zbuf+row,z)

@triton.jit
def _bwd(x, y, zbuf, out, dloss, N:tl.constexpr, CAP:tl.constexpr, BLOCK:tl.constexpr):
    row=tl.program_id(0).to(tl.int64)
    j=tl.arange(0,BLOCK)
    s=tl.load(x+row*N+j,mask=j<N,other=0.).to(tl.float32)
    h=libdevice.tanh(s/CAP)
    z=tl.load(zbuf+row)
    target=tl.load(y+row)
    scale=tl.load(dloss)
    p=tl.exp(CAP*h-z)
    grad=(p-(j==target).to(tl.float32))*(1.-h*h)*scale
    tl.store(out+row*N+j,tl.where((target>=0)&(target!=65535),grad,0.),mask=j<N)

class _MeanCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,y,cap):
        m,n=x.numel()//x.shape[-1],x.shape[-1]
        loss=torch.empty((m,),device=x.device,dtype=torch.float32)
        z=torch.empty_like(loss)
        _fwd[(m,)](x,y,loss,z,n,cap,triton.next_power_of_2(n),num_warps=32)
        ctx.save_for_backward(x,y,z)
        ctx.cap=cap
        return loss.mean()
    @staticmethod
    def backward(ctx,d):
        x,y,z=ctx.saved_tensors
        m,n=z.numel(),x.shape[-1]
        dx=torch.empty_like(x)
        _bwd[(m,)](x,y,z,dx,d/m,n,ctx.cap,triton.next_power_of_2(n),num_warps=32)
        return dx,None,None

mean_ce=_MeanCE.apply
