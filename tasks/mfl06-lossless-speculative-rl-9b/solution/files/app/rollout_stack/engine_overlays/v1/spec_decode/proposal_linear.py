# SPDX-License-Identifier: Apache-2.0
"""Group quantization for frozen *proposal* projections. The BF16 policy
never calls this module. Returned logits still go through the usual integer
proposal CDF, so the verifier always sees the actual proposal distribution."""
import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    marlin_make_workspace_new, marlin_permute_scales,
)
from vllm.scalar_type import scalar_types
from vllm.triton_utils import tl,triton

@triton.jit
def _quant(W,Q,Scale,N:tl.constexpr,K:tl.constexpr,G:tl.constexpr,NB:tl.constexpr,B:tl.constexpr):
    # One program owns output channels n and one contiguous group of input
    # channels. Pack along k into the layout consumed by the GPTQ repacker.
    g=tl.program_id(0);n=tl.program_id(1)*B+tl.arange(0,B);i=tl.arange(0,G)
    x=tl.load(W+n[:,None]*K+g*G+i[None,:],n[:,None]<N,other=0.).to(tl.float32)
    hi:tl.constexpr=2**(NB-1)-1
    lo:tl.constexpr=-2**(NB-1)
    scale=tl.maximum(tl.maximum(tl.max(x,1)/hi,tl.min(x,1)/lo),1.e-16)
    scale=scale.to(tl.bfloat16).to(tl.float32)
    q=tl.minimum(hi,tl.maximum(lo,tl.extra.cuda.libdevice.rint(x/scale[:,None]))).to(tl.int32)-lo
    pf:tl.constexpr=32//NB
    p=tl.sum(tl.reshape(q<<(NB*(i[None,:]%pf)),(B,G//pf,pf)),2)
    tl.store(Q+(g*(G//pf)+tl.arange(0,G//pf)[None,:])*N+n[:,None],p,n[:,None]<N)
    tl.store(Scale+g*N+n,scale,n<N)

class GroupLinear:
    def __init__(self,w,bits=8,group=64):
        assert w.ndim==2 and w.is_contiguous() and w.dtype==torch.bfloat16
        n,k=w.shape
        assert n%64==0 and k%group==0 and bits in (4,8)
        q=torch.empty((k//(32//bits),n),device=w.device,dtype=torch.int32)
        s=w.new_empty((k//group,n))
        _quant[(k//group,triton.cdiv(n,16))](w,q,s,n,k,group,bits,16)
        self._repack(q, s, n, k, bits, group)

    @classmethod
    def from_checkpoint(cls, projection):
        result = cls.__new__(cls)
        q, s = projection.codes, projection.scales
        if (q.dtype != torch.int32 or s.dtype != torch.bfloat16 or q.shape[0] != 8 * s.shape[0]
                or q.shape[1] != s.shape[1] or not q.is_contiguous() or not s.is_contiguous()):
            raise ValueError("invalid private group-64 INT4 matrix")
        result._repack(q, s, q.shape[1], q.shape[0] * 8, 4, 64)
        return result

    def _repack(self, q, s, n, k, bits, group):
        self.n=n;self.k=k
        empty=q.new_empty(0)
        self.packed=ops.gptq_marlin_repack(q,empty,k,n,bits)
        self.scales=marlin_permute_scales(s,k,n,group)
        self.workspace=marlin_make_workspace_new(q.device)
        self.typ=scalar_types.uint8b128 if bits==8 else scalar_types.uint4b8

    def __call__(self,x):
        return ops.marlin_gemm(x,None,self.packed,None,self.scales,None,None,None,None,None,
                               self.workspace,self.typ,x.shape[0],self.n,self.k,use_fp32_reduce=True)
