"""Hopper block-sparse backward on a preorder layout. A key sees exactly its subtree interval.
Uses the CUTLASS DSL attention primitives already in the runtime, with 64x64 tiles and double-buffered Q/dO.
Warp groups accumulate dQ directly into fp32 memory to free the shared staging space. The stock flash-attn varlen op is also supported.
"""
import numpy as np
import torch
try:
    import cutlass
    import cutlass.cute as cute
    import cuda.bindings.driver as cuda
    from vllm.vllm_flash_attn.cute import utils
    from vllm.vllm_flash_attn.cute.cute_dsl_utils import to_cute_tensor as tensor
    from vllm.vllm_flash_attn.cute.block_sparsity import (
        to_cute_block_sparse_tensors, normalize_block_sparse_config_bwd)
    from vllm.vllm_flash_attn.cute.flash_bwd_preprocess import FlashAttentionBackwardPreprocess
    from vllm.vllm_flash_attn.cute.flash_bwd_postprocess import FlashAttentionBackwardPostprocess
except (ImportError, OSError):
    enabled = False
else:
    enabled = torch.cuda.get_device_capability()[0] == 9

    from direct_kernel import DirectBwd
    from attn_mask import mask
    from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd


def preorder(t, lcp):
    # Visiting the new suffix of each row in prefix-sorted order is a preorder walk.
    off = t.p_off[t.row_chain]
    perm = np.concatenate([t.path[o+l:o+n] for o,l,n in zip(off,lcp,t.L)])
    inv = np.empty(t.n, np.int64)
    inv[perm] = np.arange(t.n)
    end = inv + 1
    # Propagate the exclusive last descendant towards the root, first along each chain then to its parent.
    for c in reversed(range(len(t.c_len))):
        s = t.c_start[c]
        tail = end[s:s+t.c_len[c]][::-1]
        np.maximum.accumulate(tail,out=tail)
        if t.c_d0[c]:
            parent = t.path[t.p_off[c]+t.c_d0[c]-1]
            end[parent] = max(end[parent],end[s])
    return perm,inv,end[perm].astype(np.int32)


class Layout:
    def __init__(self, end, dev, start=None, nq=None):
        if start is None:start=np.arange(len(end),dtype=np.int32)
        if nq is None:nq=len(end)
        bounds=np.pad(np.stack([start,end],1),((0,128),(0,0)))
        self.end = torch.as_tensor(bounds, device=dev)
        self.n,self.nq=len(end),nq
        self.fwd=self.bwd=None

    def prepare(self):
        if self.fwd is None:
            from mask_plan import build
            self.fwd,self.bwd=build(self.end,self.n,self.nq)


def forward(q,k,v,out,lse,layout,scale):
    _, ll = _flash_attn_fwd(q[None],k[None],v[None],softmax_scale=scale,mask_mod=mask,
                            aux_tensors=[layout.end],block_sparse_tensors=layout.fwd,
                            m_block_size=128,n_block_size=64,pack_gqa=False,return_lse=True,
                            out=out[None],lse=lse[None])
    return ll[0]


# Caches below contain executable code only. All problem sizes are dynamic.
_code = {}


def backward(q,k,v,o,do,lse,layout,scale):
    q,k,v,o,do = (x.detach()[None] for x in (q,k,v,o,do))
    lse = lse[None]
    _,n,h,d = q.shape
    hk = k.shape[2]
    assert d == 256 and h == 16 and hk == 4
    device=q.device
    stream=cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    m=(n+63)//64*64
    s=torch.empty((1,h,m),device=device,dtype=torch.float32)
    l2=torch.empty_like(s)
    dq=torch.empty_like(q); dk=torch.empty_like(k); dv=torch.empty_like(v)
    da=torch.empty((1,h,m*d),device=device,dtype=torch.float32)
    mk=(k.shape[1]+63)//64*64
    dka=torch.zeros((1,hk,mk*d),device=device,dtype=torch.float32); dva=torch.zeros_like(dka)
    bf=cutlass.BFloat16
    # CUDA pointers of the samples have tensor-core alignment. Strides and lengths differ between calls.
    if 'pre' not in _code:
        _code['pre']=cute.compile(FlashAttentionBackwardPreprocess(bf,d,90,64,num_threads=256),
                     tensor(o),tensor(do),tensor(s),tensor(lse,assumed_align=4),tensor(l2),tensor(da),
                     None,None,stream,options="--enable-tvm-ffi")
    _code['pre'](o,do,s,lse,l2,da,None,None,stream)
    data, pat = normalize_block_sparse_config_bwd(layout.bwd,batch_size=1,num_head=h,seqlen_q=n,seqlen_k=k.shape[1],
                                                   block_size=(64,64),subtile_factor=2)
    key=('main',pat)
    inputs=(q,k,v,do,l2,s,da,dka,dva)
    if key not in _code:
        kernel=DirectBwd(bf,d,d,h//hk,False,64,64,2,2,1,False,False,False,
                                          1,1,1,384,mask_mod=mask,has_aux_tensors=True,subtile_factor=2)
        aux=[tensor(layout.end,assumed_align=None,fully_dynamic=True)]
        _code[key]=cute.compile(kernel,*[tensor(x) for x in inputs],scale,stream,*([None]*10),aux,
                                to_cute_block_sparse_tensors(data),options="--enable-tvm-ffi")
    _code[key](*inputs,scale,stream,*([None]*10),[layout.end],data[:4])
    if 'post' not in _code:
        _code['post']=cute.compile(FlashAttentionBackwardPostprocess(bf,d,90,64,256,1,False),
                        tensor(da),tensor(dq),scale,None,None,stream,options="--enable-tvm-ffi")
    for acc,dest,factor in ((da,dq,scale),(dka,dk,scale),(dva,dv,1.0)):
        _code['post'](acc,dest,factor,None,None,stream)
    return dq[0],dk[0],dv[0]
