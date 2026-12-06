# SPDX-License-Identifier: Apache-2.0
"""Small summaries of the unused policy forwards on the last draft suffix.

All inputs, including the losing tokens, predate the next proposal draw. They
are context for the drafter only. The target never uses this cache.
"""
import torch
from torch.nn import functional as F

def summarize(engine,token_ids,last,hidden,meta,depth,top=16,taps=None,raw=None):
    student=engine.model.student
    # last is the last accepted target input (one BEFORE the new sampled
    # correction / bonus). Future rows in this same request were discarded.
    after=last[:,None]+torch.arange(1,depth+1,device=last.device)
    good=after<meta.query_start_loc[1:,None]
    at=after.clamp(0,token_ids.shape[0]-1)
    tok=token_ids[at].long()
    inverse=engine.compact_proposals.inverse_vocab
    val=inverse[tok.clamp(0,inverse.numel()-1)]
    val=torch.where((tok>=0)&(tok<inverse.numel())&(val>=0),val,student.vocab)
    wt=torch.where(good,val,-1)
    if raw is not None:
        latent=raw[at]
    else:
        assert taps is not None
        sem=F.rms_norm(F.linear(hidden[at],student.memory_basis).float(),(512,),eps=1.e-6)
        early=taps[:,:3072].reshape(-1,3,1024)[:,:,:128].reshape(-1,384)
        latent=torch.cat((early[at],sem.to(torch.bfloat16)),dim=-1)
    # Quantizing the side information matches its offline representation.
    latent=latent.clamp(-448.,448.).to(torch.float8_e4m3fn).view(torch.uint8)
    earlier=getattr(engine,'_prior_target_rows',None)
    if earlier is not None:
        from .branch_top import top_after
        ids,weights=top_after(earlier[0],engine.compact_proposals,after,good,
                              meta.query_start_loc,earlier[1],top)
    else:
        logits=F.linear(hidden[at],engine.model.draft_head.weight)
        values,indices=logits.topk(top,-1)
        ids,weights=indices.short(),values.float().softmax(-1).half()
    return wt.short(),latent,ids,weights
