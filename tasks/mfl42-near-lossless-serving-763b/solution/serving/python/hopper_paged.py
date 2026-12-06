"""SM90 paged prefill for short tails and long cached histories.

The compressed coordinates and sliding-window indices come from the same page
tables and metadata as the model's paged backend. A short row partition need
not materialize a dense history just to read its selected 512+128 rows.
"""
import torch
import numpy as np
from vllm.forward_context import get_forward_context
from vllm.v1.attention.ops.flashmla import flash_mla_with_kvcache,get_mla_metadata
from vllm.models.deepseek_v41.common.ops import compute_global_topk_indices_and_lens
from hopper_shared import KV_ROWS

def tail(layer,q,out,swa,meta,kv,sw,lo,hi):
    n=hi-lo;ratio=layer.compress_ratio
    if (not ratio or n>1024 or kv is None or layer.kv_mxfp8
            or swa.prefill_swa_indices is None or swa.prefill_swa_lens is None
            or q.shape[1]!=64 or swa.prefill_swa_indices.shape[-1]!=128):
        return False
    ctx=get_forward_context()
    key=(id(swa),ratio,lo,hi)
    ap=ctx.__dict__.setdefault('_dsv_paged_choice',{})
    support=ap.get(key)
    if support is None:
        if n<=24:support=True
        else:
            nd=swa.num_decodes
            starts=swa.query_start_loc_cpu.numpy()[nd:nd+swa.num_prefills+1]
            a=max(0,int(np.searchsorted(starts,lo,side='right'))-1)
            b=int(np.searchsorted(starts,hi,side='left'))
            usage=int((swa.prefill_seq_lens_cpu.numpy()[a:b]//ratio).sum())
            amortized=max(0,usage-KV_ROWS)+min(usage,KV_ROWS)//(6 if ratio==2 else 20)
            support=amortized>=16384+512*n
        ap[key]=support
    if not support:return False
    first=lo-swa.num_decode_tokens;last=hi-swa.num_decode_tokens
    ckey=(layer.index_source_layer_id,id(meta),id(swa),lo,hi,ratio)
    pair=getattr(ctx,'_dsv_paged_slots',None)
    if layer.is_index_source or pair is None or pair[0]!=ckey:
        gr,ln=compute_global_topk_indices_and_lens(layer.topk_indices_buffer[lo:hi],
                swa.token_to_req_indices[lo:hi],meta.block_table,meta.block_size//ratio,
                swa.is_valid_token[lo:hi])
        gr=gr.view(n,1,-1)
        ctx._dsv_paged_slots=(ckey,gr,ln)
    else:_,gr,ln=pair
    planners=ctx.__dict__.setdefault('_dsv_paged_plans',{})
    plan=planners.get(key)
    if plan is None:
        plan=get_mla_metadata()[0];planners[key]=plan
    flash_mla_with_kvcache(q=q[:,None],k_cache=sw.unsqueeze(-2),block_table=None,
            cache_seqlens=None,head_dim_v=512,tile_scheduler_metadata=plan,is_fp8_kvcache=True,
            indices=swa.prefill_swa_indices[first:last],topk_length=swa.prefill_swa_lens[first:last],
            softmax_scale=layer.scale,attn_sink=layer.row_sink,extra_k_cache=kv.unsqueeze(-2),
            extra_indices_in_kvcache=gr,extra_topk_length=ln,out=out[:,None])
    return True
