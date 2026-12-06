"""Use the flat bank's FSDP unshard buffer as its all-gather destination.
Only applies to the marked decoder banks. FSDP still schedules gathers,
reshards, the reduction, and accumulation on sharded master parameters."""
import torch
import torch.distributed as dist
from torch.distributed.fsdp._fully_shard import _fsdp_param_group as pg
from torch.distributed.fsdp._fully_shard import _fsdp_collectives as co

def install(layers,rs):
    from types import SimpleNamespace
    # FSDP's implicit prefetch is at most one layer ahead. Keep two read-only
    # compute buffers; a slot is reused only after the last kernel on its consumer stream.
    slots=[]
    for parity in (0,1):
        size=max(l.bank.numel() for l in layers[parity::2])
        buf=torch.empty(size,device=layers[0].bank.device,dtype=torch.bfloat16)
        slots.append(SimpleNamespace(buf=buf,ready=torch.cuda.Event(),busy=False))
        slots[-1].ready.record()
    for i,layer in enumerate(layers):
        fp,=layer._get_fsdp_state()._fsdp_param_group.fsdp_params
        fp._decoder_bank=True;layer._bank_fp=fp
        layer._bank_rs=rs
        pool=slots[i%2]
        fp._slot=pool
        fp.all_gather_outputs=[pool.buf[:layer.bank.numel()]]
        def reshard(pool=pool):
            pool.ready.record();pool.busy=False
        fp.free_unsharded_param=reshard
    if getattr(pg,'_uses_bank_gathers',False):return
    pg._uses_bank_gathers=True
    gather=pg.foreach_all_gather
    unpack=pg.foreach_all_gather_copy_out
    pack=co.foreach_reduce_scatter_copy_in
    @torch.no_grad()
    def ag(fsdp_params,group,async_op,all_gather_copy_in_stream,all_gather_stream,device,all_gather_comm):
        if len(fsdp_params)!=1 or not getattr(fsdp_params[0],'_decoder_bank',False):
            return gather(fsdp_params,group,async_op,all_gather_copy_in_stream,all_gather_stream,device,all_gather_comm)
        p=fsdp_params[0];local=p._sharded_local_tensor.view(-1);n=local.numel();w=group.size()
        # Decoder banks are evenly sharded over the complete 1-d FSDP mesh.
        assert n*w==p._orig_size.numel()
        with torch.cuda.stream(all_gather_copy_in_stream):
            assert not p._slot.busy
            p._slot.busy=True
            all_gather_copy_in_stream.wait_event(p._slot.ready)
            out,=p.all_gather_outputs
            shard=out.narrow(0,group.rank()*n,n)
            shard.copy_(local)
        all_gather_stream.wait_stream(all_gather_copy_in_stream)
        with torch.cuda.stream(all_gather_stream):
            work=dist.all_gather_into_tensor(out,shard,group=group,async_op=async_op)
            ev=all_gather_stream.record_event()
        return co.AllGatherResult(out,ev,work,[[p.param_dtype]],[[n]],[n])
    def copyout(all_gather_result,fsdp_params,group):
        if len(fsdp_params)!=1 or not getattr(fsdp_params[0],'_decoder_bank',False):
            return unpack(all_gather_result,fsdp_params,group)
        out,event,work,*_=all_gather_result
        st=torch.cuda.current_stream(out.device)
        if event is not None:st.wait_event(event)
        if work is not None:work.wait()
        assert out.data_ptr()==fsdp_params[0].all_gather_outputs[0].data_ptr()
        # No unpack/copy: this is the unsharded parameter's persistent slot.
        # reshard() records its last use before a later gather may write it.
    def copyin(grads,out,world):
        if (len(grads)==1 and grads[0].is_contiguous() and grads[0].numel()==out.numel()
                and grads[0].dtype==out.dtype and grads[0].data_ptr()==out.data_ptr()):return
        return pack(grads,out,world)
    pg.foreach_all_gather=ag;pg.foreach_all_gather_copy_out=copyout;co.foreach_reduce_scatter_copy_in=copyin
