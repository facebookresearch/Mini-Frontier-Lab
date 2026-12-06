"""Collect an original checkpoint field to rank zero. The decoder is sharded
in flat physical order; for interleaved matrix rows, count and pack just the
requested elements of each shard. All ordered rank fragments concatenate to
the original field, including rows that straddle shard boundaries."""
import math
import torch
import torch.distributed as dist
import triton
import triton.language as tl

@triton.jit(do_not_specialize=['n','start','base'])
def _rows(X,Y,n,start,base,STRIDE:tl.constexpr,STEP:tl.constexpr,B:tl.constexpr):
    j=tl.program_id(0)*B+tl.arange(0,B)
    pos=(start+j).to(tl.int64)
    physical=base+(pos//STRIDE)*STEP*STRIDE+pos%STRIDE
    tl.store(Y+j,tl.load(X+physical,j<n,0.),j<n)

@torch.no_grad()
def get(p,field,kind,rank,world):
    t=p.grad if kind=="grad" else p.detach()
    if field is None:
        shape=tuple(p.shape);size=shape[0]
        # Embedding, vocabulary projection and the final norm have a first-axis shard.
        rowlen=math.prod(shape[1:]);per=(size+world-1)//world
        ends=[min(size,i*per)*rowlen for i in range(world+1)]
        local=t._local_tensor.reshape(-1) if t is not None else None
    else:
        shape=field.shape;rowlen=math.prod(shape[1:])
        a,b,step=(field.rows if field.rows is not None else slice(None)).indices(shape[0])
        nrow=len(range(a,b,step));shape=(nrow,*shape[1:])
        first=field.begin+a*rowlen
        def count(edge):
            pos=max(0,edge-first);whole,tail=divmod(pos,step*rowlen)
            return min(nrow*rowlen,whole*rowlen+min(tail,rowlen))
        width=(p.numel()+world-1)//world
        ends=[count(min(p.numel(),i*width)) for i in range(world+1)]
        n=ends[rank+1]-ends[rank];origin=rank*width
        local=None
        if t is not None:
            shard=t._local_tensor
            if not n:local=shard[:0]
            elif step==1:local=shard.narrow(0,first+ends[rank]-origin,n)
            else:
                local=shard.new_empty(n)
                _rows[(triton.cdiv(n,512),)](shard,local,n,ends[rank],first-origin,
                                            STRIDE=rowlen,STEP=step,B=512,num_warps=4)
    if t is None:return torch.zeros(shape,dtype=torch.float32) if rank==0 else None
    sizes=[b-a for a,b in zip(ends,ends[1:])]
    assert local.numel()==sizes[rank]
    output=local.new_empty(ends[-1] if rank==0 else 0)
    dist.all_to_all_single(output,local,sizes if rank==0 else [0]*world,[sizes[rank]]+[0]*(world-1))
    return output.reshape(shape).float().cpu() if rank==0 else None
