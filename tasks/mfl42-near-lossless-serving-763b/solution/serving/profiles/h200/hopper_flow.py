"""Route local rows then exchange the original group-FP8 inputs and routing decisions.

Only the specific Humming topology with redundant input and no DP dispatch is
eligible. The normal prepare kernel computes the same scales (float32). The
normal indexed expert implementation still consumes the original MXFP4 and
per-32 scales, and still performs its own gated activation and weighted sum.
"""
import torch
from vllm.forward_context import get_forward_context
from vllm.models.common.ops.sequence_parallel import sp_all_gather,sp_reduce_scatter

_SHARED_STREAM=None

def initialize(layer,cfg,prefix):
    from vllm.models.deepseek_v4.nvidia.model import DeepseekV4MLP
    conf=cfg.model_config.hf_config
    layer._peer_tile_rows=cfg.scheduler_config.max_num_batched_tokens
    if (not hasattr(layer.attn,'row_wq_b') or not layer._row_needs_reduce
            or not conf.n_shared_experts or layer.ffn.use_native_mega_moe):
        return
    global _SHARED_STREAM
    if _SHARED_STREAM is None:_SHARED_STREAM=torch.cuda.Stream()
    layer._row_shared_stream=_SHARED_STREAM
    layer.row_shared=DeepseekV4MLP(hidden_size=conf.hidden_size,
       intermediate_size=conf.moe_intermediate_size*conf.n_shared_experts,
       hidden_act=conf.hidden_act,swiglu_limit=conf.swiglu_limit,
       quant_config=cfg.quant_config,reduce_results=False,is_sequence_parallel=True,
       prefix=f"{prefix}.ffn.shared_experts")

def weight(params,done,name,src):
    parent,leaf=name.split('.ffn.shared_experts.',1)
    fields=leaf.split('.')
    if fields[0] in ('w1','w3'):
        target='.'.join([parent,'row_shared','gate_up_proj']+fields[1:])
        args=(0 if fields[0]=='w1' else 1,)
    elif fields[0] in ('w2','down_proj'):
        target='.'.join([parent,'row_shared','down_proj']+fields[1:])
        args=()
    else:return
    if target not in params:return
    param=params[target]
    param.weight_loader(param,src,*args)
    done.add(target)

def run(layer,local,ids,rank):
    from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import _quantize_input
    if not hasattr(layer,'row_shared') or local.shape[0]<64:return None
    runner=layer.ffn.experts
    routed=runner.routed_experts
    kernel=routed.quant_method.moe_kernel
    if (kernel is None or type(kernel.fused_experts).__name__!='HummingIndexedExperts'
            or type(kernel.prepare_finalize).__name__!='MoEPrepareAndFinalizeNoDPEPModular'
            or kernel.fused_experts.expects_unquantized_inputs
            or runner.router.capture_fn is not None or runner.router._routing_replay_out is not None
            or runner.router.eplb_state is not None or routed.apply_router_weight_on_input
            or runner._fse_fuse_gate):
        return None
    m,h=local.shape
    start=m*rank
    hidden=local.contiguous()
    shared,main,aux=start_shared(layer,hidden)
    ctx=get_forward_context()
    mask=ctx.is_padding
    if mask is not None:
        ctx.is_padding=mask[start:start+m]
    try:
        logits,_=layer.ffn.gate(hidden)
        weights, index=runner.router.select_experts(hidden,logits,
            topk_indices_dtype=routed.quant_method.topk_indices_dtype,
            input_ids=None if ids is None else ids[start:start+m])
    finally:
        ctx.is_padding=mask
    assert index.dtype==torch.int32 and weights.dtype==torch.float32
    k=index.shape[-1]
    x,scale=_quantize_input(hidden,kernel.fused_experts.quant_config)
    assert x.dtype==torch.float8_e4m3fn and scale.shape==(m,h//128) and scale.dtype==torch.float32
    # Move raw bytes of every operand in one TP collective. Slices get their
    # native dtype/contiguity back before being passed to the existing kernel.
    import hopper_peer_reduce
    pool=hopper_peer_reduce.for_layer(layer,local,m*8)
    import hopper_exchange
    if pool is not None and m*8>=512:
        xx,ss,ww,ii=hopper_exchange.push(pool,x,scale,weights,index,128,True)
    else:
        packet=torch.cat([x.view(torch.uint8),scale.contiguous().view(torch.uint8),
                          weights.view(torch.uint8),index.view(torch.uint8)],dim=-1)
        gathered=sp_all_gather(packet)
        xx,ss,ww,ii=gathered.split((h,h//128*4,k*4,k*4),dim=-1)
        xx=xx.contiguous().view(x.dtype)
        ss=ss.contiguous().view(scale.dtype)
        ww=ww.contiguous().view(weights.dtype)
        ii=ii.contiguous().view(index.dtype)
    y=kernel.impl._fused_experts(in_dtype=hidden.dtype,
        a1q=xx,a1q_scale=ss,
        w1=routed.w13_weight,w2=routed.w2_weight,topk_weights=ww,
        topk_ids=ii,activation=routed.activation,
        global_num_experts=routed.global_num_experts,local_num_experts=routed.w13_weight.shape[0],
        expert_map=routed.expert_map,apply_router_weight_on_input=False,expert_tokens_meta=None,
        output_alias=pool.buf[:m*8] if pool is not None else None)
    if runner.routed_scaling_factor!=1.0:
        y=y*runner.routed_scaling_factor
    if pool is not None:return pool.execute(y,ii,end_shared(shared,main,aux))
    y=sp_reduce_scatter(y)
    return y+end_shared(shared,main,aux)

def start_shared(layer,hidden):
    current=torch.cuda.current_stream(hidden.device)
    aux=layer._row_shared_stream
    aux.wait_stream(current)
    with torch.cuda.stream(aux):
        shared=layer.row_shared(hidden)
    return shared,current,aux

def end_shared(shared,current,aux):
    current.wait_stream(aux)
    shared.record_stream(current)
    return shared
