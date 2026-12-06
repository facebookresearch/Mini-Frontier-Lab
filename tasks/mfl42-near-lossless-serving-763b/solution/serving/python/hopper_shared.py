"""Private per-forward scratch for V4.1's shared compression/index layers.

Metadata identity, source layer and the chunk layout are part of each key.
The first call by every index source (and by every compression source) fills
the corresponding buffer. Relative indices and window KV are not shareable
across arbitrary layers: window KV always refreshes, and index mapping is
recomputed when the SWA metadata changes (e.g. first bounded-replay layer).
"""
import torch
from vllm.forward_context import get_forward_context
from vllm.v1.worker.workspace import current_workspace_manager

# Bounded fixed storage reserved during engine memory profiling. Fall back to
# original scratch when the full single-chunk batch does not fit.
KV_ROWS = 286720    # 280 MiB per GPU with BF16, head dimension 512
KV_KEY = "dsv41/prefill-kv"
IDS_KEY = "dsv41/prefill-ids"
LENS_KEY = "dsv41/prefill-lens"


def reserve(layer):
    ws = current_workspace_manager()
    ws.get_persistent(KV_KEY, (KV_ROWS, layer.head_dim), torch.bfloat16)
    ws.get_persistent(IDS_KEY, (layer.max_num_batched_tokens, 640), torch.int32)
    ws.get_persistent(LENS_KEY, (layer.max_num_batched_tokens,), torch.int32)


def decode_indices(layer, meta, swa, nd, nr, block_size):
    from vllm.models.deepseek_v41.common.ops import compute_global_topk_indices_and_lens
    ctx = get_forward_context()
    key = (layer.index_source_layer_id, id(meta), id(swa), nd, nr, block_size)
    last = getattr(ctx, "_dsv41_indices", None)
    if layer.is_index_source or last is None or last[0] != key:
        pair = compute_global_topk_indices_and_lens(
            layer.topk_indices_buffer[:nr], swa.token_to_req_indices,
            meta.block_table[:nd], block_size, swa.is_valid_token[:nr])
        ctx._dsv41_indices = (key, pair)
        return pair
    return last[1]




def rank_plan(swa, plan, row_span, ratio):
    """Keep just the requests with a query on this rank.

    The bounds and the padded stride match the stock planner evaluated on
    the narrower set. A split request keeps every key it would have seen.
    """
    import numpy as np
    ctx=get_forward_context()
    plans=ctx.__dict__.setdefault('_dsv41_rank_plans', {})
    key=(id(swa),ratio,row_span)
    if key in plans:return plans[key]
    nd=swa.num_decodes
    starts=swa.query_start_loc_cpu.numpy()[nd:nd+swa.num_prefills+1]
    a=int(np.searchsorted(starts, starts[0]+row_span[0],side='right'))-1
    b=int(np.searchsorted(starts, starts[0]+row_span[1],side='left'))
    sl=swa.prefill_seq_lens_cpu.numpy()
    ql=swa.prefill_query_lens_cpu.numpy()
    run=[]
    for i,j,n,m in plan:
        lo,hi=max(a,i),min(b,j)
        if lo>=hi:continue
        if lo!=i or hi!=j:
            s=sl[lo:hi];q=ql[lo:hi]
            n=int(s.max())//ratio if ratio else 0
            m=n+int((q+np.clip(s-q,0,swa.prefill_window_size-1)).max())
        run.append((lo,hi,n,m))
    assert run
    plans[key]=run
    return run

def prefill_kv(layer, kv, meta, swa, plan, chunk, indices_width):
    """Separate persistent slices for as many complete chunks as fit.

    A changed plan, window metadata, or compressed-KV source starts a new
    set of fills. Transient fallback chunks never alias the persistent pool.
    """
    if layer.compress_ratio==0 or indices_width!=640:return kv,True,None
    ctx=get_forward_context()
    key=(layer.kv_source_layer_id,id(meta),id(swa),tuple(plan))
    group=getattr(ctx,'_dsv41_chunk_set',None)
    if group is None or group[0]!=key:
        area=0;parts={}
        for c in plan:
            a,b,n,m=c
            need=(b-a)*m
            if area+need<=KV_ROWS:
                # Nonoverlapping subranges in the fixed combined-index buffer.
                offset=int(swa.query_start_loc_cpu[swa.num_decodes+a]-swa.query_start_loc_cpu[swa.num_decodes])
                parts[c]=(area,need,offset)
                area+=need
        group=ctx._dsv41_chunk_set=(key,parts,set(),{})
    info=group[1].get(chunk)
    if info is None:return kv,True,None
    start,area,rows=info
    ws=current_workspace_manager()
    buf=ws.get_persistent(KV_KEY,(KV_ROWS,layer.head_dim),torch.bfloat16)[start:start+area].view_as(kv)
    fill=layer.is_kv_source or chunk not in group[2]
    group[2].add(chunk)
    return buf,fill,(group[3],chunk,rows)

def prefill_ids(layer,state,count):
    if state is None:return None,True
    filled,chunk,offset=state
    key=(layer.index_source_layer_id,count)
    fill=layer.is_index_source or filled.get(chunk)!=key
    filled[chunk]=key
    assert offset+count<=layer.max_num_batched_tokens
    ws=current_workspace_manager()
    ids=ws.get_persistent(IDS_KEY,(layer.max_num_batched_tokens,640),torch.int32)
    lens=ws.get_persistent(LENS_KEY,(layer.max_num_batched_tokens,),torch.int32)
    return (ids[offset:offset+count],lens[offset:offset+count]),fill
