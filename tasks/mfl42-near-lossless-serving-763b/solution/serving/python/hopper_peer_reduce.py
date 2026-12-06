"""Return each token partition's routed expert sum across eight Hopper GPUs.

A single symmetric BF16 tile holds each rank's output from the ordinary
indexed expert kernel. The router identifies which ranks can contribute to
each token. Read only those partial sums over NVLink, in fixed rank order.
The fabric makes no assumption about which expert will be selected.
"""
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as sym
from vllm.triton_utils import triton,tl
from vllm.logger import init_logger
logger=init_logger(__name__)

@triton.jit
def _bor(a,b):
    return a|b

@triton.jit
def _sum(peers,ids,shared,out,rank:tl.constexpr,h:tl.constexpr,
         k:tl.constexpr,step:tl.constexpr,istr:tl.constexpr,B:tl.constexpr,J:tl.constexpr):
    i=tl.program_id(0);row=rank*tl.num_programs(0)+i
    d=tl.program_id(1)*B+tl.arange(0,B)
    j=tl.arange(0,J)
    route=tl.load(ids+row*istr+j,j<k,-1)
    owners=tl.where((j<k)&(route>=0),1<<(route//step),0)
    bits=tl.reduce(owners,0,_bor)
    total=tl.full((B,),0,tl.float32)
    for r in tl.static_range(8):
        if (bits & (1<<r)) != 0:
            p=tl.load(peers+r).to(tl.pointer_type(tl.bfloat16))
            total+=tl.load(p+row.to(tl.int64)*h+d,d<h,0).to(tl.float32)
    add=tl.load(shared+i.to(tl.int64)*h+d,d<h,0)
    tl.store(out+i.to(tl.int64)*h+d,total.to(tl.bfloat16).to(tl.float32)+add,d<h)

def _unanimous(tp,ok):
    flag=torch.tensor([int(ok)],dtype=torch.int32,device='cpu')
    dist.all_reduce(flag,op=dist.ReduceOp.MIN,group=tp.cpu_group)
    return bool(flag[0].item())

class PeerReduce:
    def __init__(self,tp,rank,buf,layerrows,hidden):
        self.rank=rank;self.stage=buf
        self.packet_offset=layerrows*hidden*2
        self.buf=buf[:self.packet_offset].view(torch.bfloat16).view(layerrows,hidden)
        self.handle=sym.rendezvous(self.stage,tp.device_group)
        assert self.handle is not None and self.handle.world_size==8
        self.peers=[self.handle.get_buffer(i,self.stage.shape,self.stage.dtype) for i in range(8)]
        self.ptr=torch.tensor([v.data_ptr() for v in self.peers],device=buf.device,dtype=torch.int64)

    def execute(self,y,ids,shared):
        n,h=y.shape;m=n//8
        assert y.is_contiguous() and ids.stride(1)==1 and shared.is_contiguous()
        if y.data_ptr()!=self.buf.data_ptr():
            self.buf[:n].copy_(y)
        self.handle.barrier(channel=0)
        out=torch.empty_like(shared)
        b=256 if n>=1024 else 512
        _sum[(m,triton.cdiv(h,b))](self.ptr,ids,shared,out,self.rank,h,ids.shape[1],48,
                                   ids.stride(0),b,triton.next_power_of_2(ids.shape[1]),num_warps=4)
        self.handle.barrier(channel=1)
        return out

_pool=None
_disabled=False
def for_layer(layer,x,n):
    global _pool,_disabled
    if _disabled or n<512:return None
    f=layer.ffn.experts
    r=f.routed_experts
    if (r.global_num_experts!=384 or r.w13_weight.shape[0]!=48 or r.expert_map is None
            or r.expert_placement_strategy!='linear' or f.routed_scaling_factor!=1.0):
        return None
    if _pool is None:
        if torch.cuda.is_current_stream_capturing():return None
        from vllm.distributed import get_tp_group,get_ep_group
        tp=get_tp_group();ep=get_ep_group()
        if not _unanimous(tp,tp.world_size==8 and ep.world_size==8 and tp.rank_in_group==ep.rank_in_group):
            _disabled=True;return None
        buf=None
        try:
            buf=sym.empty(layer._peer_tile_rows*(3*x.shape[-1]+4*(x.shape[-1]//128)+48),device=x.device,dtype=torch.uint8)
        except (RuntimeError,NotImplementedError,OSError) as exc:
            logger.warning_once('Cannot allocate expert exchange scratch: %s',exc)
        if not _unanimous(tp,buf is not None):
            _disabled=True;return None
        try:
            _pool=PeerReduce(tp,tp.rank_in_group,buf,layer._peer_tile_rows,x.shape[-1])
        except (RuntimeError,NotImplementedError,OSError) as exc:
            logger.warning_once('Cannot map peer expert scratch: %s',exc)
        if not _unanimous(tp,_pool is not None):
            _pool=None;_disabled=True;return None
        logger.info_once('Using direct peer reduction for routed expert rows')
    return _pool if n<=_pool.buf.shape[0] else None
