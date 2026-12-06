"""Precompute the full/partial attention tiles in either traversal order.
The flash kernels read each sorted list only up to its stored count.
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['n'])
def _extents(Bounds,Ext,n,BK:tl.constexpr):
    b=tl.program_id(0);k=b*BK+tl.arange(0,BK)
    s=tl.load(Bounds+2*k,k<n,0);e=tl.load(Bounds+2*k+1,k<n,0)
    tl.store(Ext+b*4,tl.min(tl.where(k<n,s,2147483647),0))
    tl.store(Ext+b*4+1,tl.max(s,0))
    tl.store(Ext+b*4+2,tl.min(tl.where(k<n,e,2147483647),0))
    tl.store(Ext+b*4+3,tl.max(e,0))


@triton.jit(do_not_specialize=['nq','ncols'])
def _lists(E,Part,Pi,Full,Fi,nq,ncols,BQ:tl.constexpr,B:tl.constexpr,TRANS:tl.constexpr):
    i=tl.program_id(0);j=tl.arange(0,B)
    if TRANS:
        k=i;q=j*BQ
        s0=tl.load(E+4*k);s1=tl.load(E+4*k+1);e0=tl.load(E+4*k+2);e1=tl.load(E+4*k+3)
    else:
        k=j;q=i*BQ
        s0=tl.load(E+4*k,k<ncols,0);s1=tl.load(E+4*k+1,k<ncols,0)
        e0=tl.load(E+4*k+2,k<ncols,0);e1=tl.load(E+4*k+3,k<ncols,0)
    live=(s0<q+BQ)&(e1>q)&(j<ncols)
    f=(s1<=q)&(e0>=tl.minimum(q+BQ,nq))&(j<ncols)
    p=live & ~f
    npart=tl.cumsum(p.to(tl.int32));nfull=tl.cumsum(f.to(tl.int32))
    tl.store(Pi+i*ncols+npart-1,j,p)
    tl.store(Fi+i*ncols+nfull-1,j,f)
    tl.store(Part+i,tl.sum(p.to(tl.int32),0));tl.store(Full+i,tl.sum(f.to(tl.int32),0))


def build(bounds,n,nq,bq=128,bk=64):
    from vllm.vllm_flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
    q,k=triton.cdiv(nq,bq),triton.cdiv(n,bk);dev=bounds.device
    ext=torch.empty((k,4),device=dev,dtype=torch.int32)
    _extents[(k,)](bounds,ext,n,BK=bk,num_warps=2)
    def make(rows,cols,trans):
        c=torch.empty((2,rows),device=dev,dtype=torch.int32)
        ind=torch.empty((2,rows,cols),device=dev,dtype=torch.int32)
        _lists[(rows,)](ext,c[0],ind[0],c[1],ind[1],nq,cols,BQ=bq,B=max(256,triton.next_power_of_2(cols)),TRANS=trans,num_warps=4)
        return BlockSparseTensorsTorch(c[:1,None],ind[:1,None],c[1:,None],ind[1:,None],block_size=(bq,bk))
    return make(q,k,False),make(k,q,True)
