"""Retain local residual streams between sublayers using the row layout."""
import torch
from vllm.models.common.ops.sequence_parallel import sp_all_gather, sp_reduce_scatter
from vllm.models.deepseek_v41.nvidia.ops.mhc import mhc_shifted_post_pre
import hopper_row

def _get(t,n,rank):
    if t is None or t.shape[0] != n:return t
    m=n//8;return t[rank*m:(rank+1)*m]

def expand(x,residual,post,res,pre,n):
    if x is None or residual is None or x.shape[0]==n:
        return x,residual,post,res,pre
    assert x.shape[0]*8==n and residual.shape[0]==x.shape[0]
    vals=(post,res,pre)
    f=torch.cat([i.reshape(x.shape[0],-1) for i in vals],dim=1)
    packed=sp_all_gather(f);shapes=[i[0].numel() for i in vals]
    p,r,s=[part.reshape(n,*i.shape[1:]).contiguous()
           for part,i in zip(packed.split(shapes,dim=1),vals)]
    return sp_all_gather(x),sp_all_gather(residual),p,r,s

def step(layer,x,positions,input_ids,pre,post,res,residual,hashes,mask,*,capture_previous_aux,mega_gate_metadata):
    n=positions.shape[0]
    if not hopper_row.live(layer.attn,n) or (residual is None and x.ndim!=2):
        x,residual,post,res,pre=expand(x,residual,post,res,pre,n)
        return layer(x,positions,input_ids,pre,post,res,residual,hashes,mask,
                     capture_previous_aux=capture_previous_aux,mega_gate_metadata=mega_gate_metadata)
    # An independent stream can finish the next mHC coefficients while the
    # projections consume the normalized input. Both consumers join before
    # accessing coefficients, including the return through the routed path.
    from vllm.forward_context import in_piecewise_cudagraph
    overlap=layer.mhc_stream
    if (overlap is not None and (n//8>128 or not torch.cuda.is_current_stream_capturing()
                                 or in_piecewise_cudagraph())):
        overlap=None
    rank=layer.attn.row_rank
    x,residual,post,res,pre=(_get(t,n,rank) for t in (x,residual,post,res,pre))
    prev=None
    inline_attn_mix = residual is None or (layer.engram is not None and hashes is not None)
    if inline_attn_mix:
        from vllm.models.deepseek_v41.nvidia.model import mhc_pre_delayed_tilelang, mhc_post_tilelang
        if residual is None:
            residual=x.unsqueeze(1).expand(-1,layer.hc_mult,-1).contiguous()
            fn=layer.hc_attn_fn_broadcast
            kwargs=dict(x=x)
        else:
            residual=mhc_post_tilelang(x,residual,post,res)
            if capture_previous_aux:
                prev=sp_all_gather(residual.mean(dim=1))
            start=rank*(n//8)
            residual=layer.engram(residual,hashes[:,layer.engram.layer_hash_index],mask,
                                  row_slice=(start,start+n//8))
            fn=layer.hc_attn_fn
            kwargs=dict(pre_mix=pre)
        post,res,inp,attn_pre=mhc_pre_delayed_tilelang(
            residual,fn,layer.hc_attn_scale,layer.hc_attn_base,
            layer.rms_norm_eps,layer.hc_eps,layer.hc_eps,layer.hc_post_alpha,layer.hc_sinkhorn_iters,
            norm_weight=layer.attn_norm.weight,norm_eps=layer.attn_norm.variance_epsilon,**kwargs)
    else:
        residual,post,res,inp,attn_pre,aux=mhc_shifted_post_pre(
            x,residual,post,res,layer.hc_attn_fn,layer.hc_attn_scale,layer.hc_attn_base,
            layer.rms_norm_eps,layer.hc_eps,layer.hc_eps,layer.hc_post_alpha,layer.hc_sinkhorn_iters,
            pre_mix=pre,norm_weight=layer.attn_norm.weight,norm_eps=layer.attn_norm.variance_epsilon,
            capture_aux=capture_previous_aux,stream=overlap,reduce_results=False)
        prev=sp_all_gather(aux) if capture_previous_aux else None
    x=layer.attn(positions,inp,None,row_local=True)
    # Broadcast and Engram paths computed their first coefficients on the
    # caller stream. Only a real side-stream launch may add a capture join.
    if overlap is not None and not inline_attn_mix:
        torch.cuda.current_stream().wait_stream(overlap)
    residual,post,res,x,pre,_=mhc_shifted_post_pre(
        x,residual,post,res,layer.hc_ffn_fn,layer.hc_ffn_scale,layer.hc_ffn_base,
        layer.rms_norm_eps,layer.hc_eps,layer.hc_eps,layer.hc_post_alpha,layer.hc_sinkhorn_iters,
        pre_mix=attn_pre,norm_weight=layer.ffn_norm.weight,norm_eps=layer.ffn_norm.variance_epsilon,
        stream=overlap,reduce_results=False)
    import hopper_flow
    routed=hopper_flow.run(layer,x,input_ids,rank)
    if routed is not None:
        if overlap is not None:torch.cuda.current_stream().wait_stream(overlap)
        return routed,residual,post,res,pre,prev
    x=layer.ffn(sp_all_gather(x),input_ids,mega_gate_metadata)
    x=sp_reduce_scatter(x) if layer._row_needs_reduce else _get(x,n,rank)
    if overlap is not None:torch.cuda.current_stream().wait_stream(overlap)
    return x,residual,post,res,pre,prev
