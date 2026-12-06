"""Use complete query heads for a shard of the token rows at high occupancy.

FP8/BF16 parameters are copied from the very same checkpoint tensors as the
TP projections, using the linear layers' unsharded loaders and packing. KV and
index state remain replicated. Only the final hidden activations cross NVLink.
"""
import os
import torch
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.models.deepseek_v4.nvidia.ops.o_proj import deep_gemm_fp8_o_proj
from vllm.v1.attention.ops.flashmla import flash_mla_with_kvcache, get_mla_metadata
import hopper_shared

THRESHOLD = 128

def make(layer, config, quant_config, prefix, backbone):
    # Support just the topology and SM90 cache layout the row kernel handles.
    tp = get_tp_group()
    layer.row_threshold = 1 << 50
    if (not backbone or layer.__class__.__name__ != 'DeepseekV4FlashMLAAttention'
            or tp.world_size != 8 or layer.n_local_heads != 8 or THRESHOLD <= 0):
        return
    layer.row_threshold=THRESHOLD
    layer.row_rank = tp.rank_in_group
    kwargs=dict(bias=False, quant_config=quant_config,return_bias=False,disable_tp=True)
    layer.row_wq_b = ColumnParallelLinear(layer.q_lora_rank, layer.n_heads*layer.head_dim,
                                         prefix=f"{prefix}.wq_b", **kwargs)
    layer.row_wo_a = ColumnParallelLinear(layer.n_heads*layer.head_dim//layer.n_groups,
                                         layer.n_groups*layer.o_lora_rank,
                                         prefix=f"{prefix}.wo_a", **kwargs)
    layer.row_wo_a.is_bmm=True
    layer.row_wo_a.bmm_batch_size=layer.n_groups
    layer.row_wo_b = RowParallelLinear(layer.n_groups*layer.o_lora_rank, layer.hidden_size,
                                      prefix=f"{prefix}.wo_b",reduce_results=False,**kwargs)
    layer.row_sink=torch.nn.Parameter(torch.empty(layer.n_heads,dtype=torch.float32),requires_grad=False)

def live(layer,n):
    return n>=getattr(layer,'row_threshold',1<<50) and n%8==0

def project(layer,qr,kv,positions,meta):
    n=positions.shape[0]; m=n//8; a=layer.row_rank*m
    q=layer.row_wq_b(qr if qr.shape[0]==m else qr[a:a+m]).view(m,64,512)
    if not isinstance(meta,dict):return q
    swa=meta[layer.swa_cache_layer.prefix]
    cache=layer.swa_cache_layer.kv_cache
    assert cache.dtype == torch.uint8 and not layer.use_pcp
    # Preserve every SWA cache write, including replay truncation and padding.
    torch.ops._C.fused_deepseek_v4_kv_rope_insert(kv,cache,swa.slot_mapping,positions,
                  layer.rotary_emb.cos_sin_cache,layer.swa_cache_layer.block_size,None,layer.kv_mxfp8)
    # With an empty slot mapping only the query rotation runs.
    return torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
        q,kv[a:a+m],cache.view(cache.shape[0],-1),swa.slot_mapping[:0],positions[a:a+m],
        layer.rotary_emb.cos_sin_cache,64,layer.eps,swa.block_size,False,layer.kv_mxfp8,True,False)

def output(layer, attn_out, positions, keep_local=False):
    n=positions.shape[0];m=n//8;a=m*layer.row_rank
    z=deep_gemm_fp8_o_proj(attn_out, positions[a:a+m], layer.rotary_emb.cos_sin_cache,
                          layer.row_wo_a,layer.row_wo_b,n_groups=layer.n_groups,
                          heads_per_group=layer.n_heads//layer.n_groups,
                          nope_dim=layer.nope_head_dim,rope_dim=layer.rope_head_dim,
                          o_lora_rank=layer.o_lora_rank,einsum_recipe=layer._einsum_recipe,
                          tma_aligned_scales=layer._tma_aligned_scales)
    return z if keep_local else get_tp_group().all_gather(z,dim=0)

def attention(layer,q,positions,out,swa,meta,kv,sw):
    ctx=get_forward_context()
    m=q.shape[0];start=layer.row_rank*m;end=start+m
    nd=swa.num_decode_tokens
    req=swa.num_decodes
    real=nd+swa.num_prefill_tokens
    if end>real:
        out[max(0,real-start):].zero_()
    dp=max(0,min(nd,end)-start)
    if dp:
        gr=None;ln=None
        if layer.compress_ratio:
            gr,ln=hopper_shared.decode_indices(layer,meta,swa,req,nd,meta.block_size//layer.compress_ratio)
            gr=gr[start:start+dp].view(dp,1,-1);ln=ln[start:start+dp]
        # Tile scheduler metadata depends on local row count and layer type.
        planners=ctx.__dict__.setdefault('_row_planners',{})
        key=(id(swa),layer.compress_ratio,start,dp)
        planner=planners.get(key)
        if planner is None:
            planner=get_mla_metadata()[0];planners[key]=planner
        flash_mla_with_kvcache(q=q[:dp,None],k_cache=sw.unsqueeze(-2),block_table=None,
                cache_seqlens=None,head_dim_v=512,tile_scheduler_metadata=planner,is_fp8_kvcache=True,
                indices=swa.decode_swa_indices[start:start+dp],topk_length=swa.decode_swa_lens[start:start+dp],
                softmax_scale=layer.scale,attn_sink=layer.row_sink,
                extra_k_cache=kv.unsqueeze(-2) if kv is not None else None,
                extra_indices_in_kvcache=gr,extra_topk_length=ln,out=out[:dp,None])
    lo=max(start,nd);hi=min(end,real)
    if hi>lo:
        import hopper_paged
        if hopper_paged.tail(layer,q[lo-start:hi-start],out[lo-start:hi-start],swa,meta,kv,sw,lo,hi):return
        layer._forward_prefill(q=q[lo-start:hi-start],positions=positions[lo:hi],
            compressed_k_cache=kv,swa_k_cache=sw,output=out[lo-start:hi-start],
            attn_metadata=meta,swa_metadata=swa,row_span=(lo-nd,hi-nd))


def inputs(layer, local):
    from vllm.models.common.ops.sequence_parallel import sp_all_gather
    qr_kv,_=layer.fused_wqa_wkv(local)
    if layer.indexer is None and layer.compressor is None:
        # The other ranks need only the normalized 512-element window KV.
        # Keep this rank's normalized query latent with its 64-head GEMM.
        from vllm.models.deepseek_v41.attention import fused_q_kv_rmsnorm
        qr,kv=qr_kv.split((layer.q_lora_rank,layer.head_dim),dim=-1)
        qr,kv=fused_q_kv_rmsnorm(qr,kv,layer.q_norm.weight.data,layer.kv_norm.weight.data,layer.eps)
        return qr,None,sp_all_gather(kv),None,None
    pieces=[qr_kv]
    iw=ks=None
    if layer.indexer is not None:
        iw,_=layer.indexer.weights_proj(local)
        pieces.append(iw.view(qr_kv.dtype))
    if layer.compressor is not None:
        ks=torch.mm(local,layer.compressor.fused_wkv_wgate.weight.T,out_dtype=torch.float32)
        pieces.append(ks.view(qr_kv.dtype))
    widths=[x.shape[1] for x in pieces]
    all_parts=sp_all_gather(torch.cat(pieces,dim=1)).split(widths,dim=1)
    iw_full=all_parts[1].contiguous().view(iw.dtype) if iw is not None else None
    ks_full=all_parts[-1].contiguous().view(torch.float32) if ks is not None else None
    qr,qs,kv=layer._split_qkv_and_norm(all_parts[0].contiguous())
    return qr,qs,kv,ks_full,iw_full
