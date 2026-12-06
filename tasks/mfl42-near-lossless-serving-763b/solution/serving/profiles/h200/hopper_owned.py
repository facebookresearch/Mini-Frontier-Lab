"""Distribute full-vocabulary DSpark heads over the same request-state slots
that vLLM's batch-sharded target sampler owns. Positions and RNG keys come
from the native input builder. Targets always see the complete cached q for
their slot. Only draft IDs and confidences are sent back to the other ranks.
"""
import os
import numpy as np
import torch
from vllm.distributed import get_tp_group
from vllm.triton_utils import tl, triton

MIN_ROWS = 40
SPARE = 2
HEAD = None


def init(spec, model, target):
    global HEAD
    spec._owner_need = 0
    spec._owner_active = False
    tp = get_tp_group()
    cfg = spec.vllm_config.parallel_config
    if (not cfg.enable_batch_sharded_sampling or cfg.data_parallel_size != 1
            or tp.world_size != 8 or not hasattr(target, 'compute_logits_local')
            or not spec.use_confidence_head or spec.draft_logits is None
            or spec.draft_watermarker is not None or spec._d2t_scatter_index is not None
            or spec._draft_topk is not None or not MIN_ROWS):
        return
    head, proc = model.lm_head, model.logits_processor
    assert proc.scale == 1.0 and proc.soft_cap is None and proc.head_dtype in (None,torch.bfloat16)
    assert head.weight.dtype == torch.bfloat16 and head.shard_indices.num_org_vocab_padding == 0
    assert head.shard_indices.org_vocab_start_index == tp.rank_in_group * head.weight.shape[0]
    HEAD = tp.all_gather(head.weight.detach().contiguous(),dim=0)
    assert HEAD.shape[0] == spec.vocab_size
    spec._owner_active = True


def plan(spec, batch, n, dummy):
    """A captured stage has fixed row capacity; account for real slot imbalance
    on CPU, without a device synchronization. Eager uses _owner_need directly."""
    if not getattr(spec, '_owner_active', False):
        return n
    if dummy:
        spec._owner_need = 0
        return n
    # Live state slots are unique. Slot recycling never changes the verifier's
    # owner function, including when requests enter and leave a running batch.
    needed = int(np.bincount(batch.idx_mapping_np[:n] % 8, minlength=8).max())
    spec._owner_need = needed
    return min(spec.max_num_reqs,max(n,8*(needed-SPARE)))


@triton.jit
def _owners(smap, src, RANK: tl.constexpr, S: tl.constexpr, N: tl.constexpr,
            CAP: tl.constexpr, B: tl.constexpr):
    row = tl.arange(0,B)
    slot = tl.load(smap + row*S, row < N, -1)
    mine = (slot >= 0) & ((slot % 8) == RANK)
    order = tl.cumsum(mine.to(tl.int32),0)-1
    tl.store(src+order,row,mine & (order < CAP))


@triton.jit
def _publish(pack, tokens, conf, S: tl.constexpr, B: tl.constexpr,
             TK: tl.constexpr, CF: tl.constexpr):
    row = tl.program_id(0)
    loc = tl.load(pack + row * (1 + 2*S))
    d = tl.arange(0,B)
    if loc >= 0:
        t = tl.load(pack + row * (1+2*S)+1+d,d<S,0)
        p = tl.load(pack + row * (1+2*S)+1+S+d,d<S,0).to(tl.float32,bitcast=True)
        tl.store(tokens+loc*TK+d,t,d<S)
        tl.store(conf+loc*CF+d,p,d<S)


def sample(spec,n,head_hidden):
    if not getattr(spec, '_owner_active',False) or n < MIN_ROWS:
        return False
    tp=get_tp_group()
    steps=spec.num_speculative_steps
    cap=min((spec.max_num_reqs+7)//8, (n+7)//8+SPARE)
    if not torch.cuda.is_current_stream_capturing():
        cap=max(cap,spec._owner_need)
    src=torch.full((cap,),-1,dtype=torch.int32,device=head_hidden.device)
    _owners[(1,)](spec.sample_idx_mapping,src,tp.rank_in_group,steps,n,cap,triton.next_power_of_2(n))
    idx=src.clamp_min(0).long()
    flat=spec.sample_indices.view(-1,steps)[idx].reshape(-1)
    hidden=head_hidden[flat]
    model=spec.model
    base=torch.nn.functional.linear(model.model.norm(hidden),HEAD).view(cap,steps,-1)
    im=spec.sample_idx_mapping.view(-1,steps)[idx].masked_fill(src[:,None]<0,-1)
    pos=spec.sample_pos.view(-1,steps)[idx]
    prev=spec.input_buffers.input_ids[spec._anchor_idx[idx]]
    parts=[];ids=[]
    for step in range(steps):
        emb=model.markov_embed(prev)
        parts.append(emb)
        logits=base[:,step]+model.markov_bias(emb)
        prev=spec._sample_logits(logits,im[:,step],pos[:,step],step)
        ids.append(prev)
    confidence=model.compute_confidence(hidden,torch.stack(parts,dim=1).flatten(0,1))
    packed=torch.cat((src[:,None],torch.stack(ids,dim=1).int(),confidence.view(cap,steps).float().view(torch.int32)),dim=1)
    received=tp.all_gather(packed,dim=0)
    _publish[(cap*8,)](received,spec.draft_tokens,spec.draft_token_confidence_probs,
                       steps,triton.next_power_of_2(steps),spec.draft_tokens.stride(0),
                       spec.draft_token_confidence_probs.stride(0))
    return True
