"""Allocate verification slots using the already available previous-step confidence.

Only the number of proposals presented to the verifier changes. Every scheduled
non-draft row survives, and emitted tokens still pass the normal target sampler.
Both query and logit offsets derive from the very same admitted prefix lengths.
"""
import numpy as np
from vllm.utils.torch_utils import async_tensor_h2d

class ReadyCounts:
    def __init__(self,counts):
        self.counts=counts
    def wait(self):
        return self.counts

def assign(cap,p,budget):
    if budget==0:return np.zeros_like(cap)
    if budget==int(cap.sum()):return cap
    step=np.arange(p.shape[1])
    flat=np.flatnonzero((step[None,:]<cap[:,None]).ravel())
    survival=np.cumprod(np.nan_to_num(p,nan=0.).clip(0.,1.),axis=1,dtype=np.float64)
    # Stable order gives a prefix even if several positions have the same
    # confidence. The actual draft tokens and current-step draws are not read.
    best=flat[np.argsort(-survival.ravel()[flat],kind='stable')[:budget]]
    return np.bincount(best//len(step),minlength=len(cap)).astype(np.int32)

def allocate(m,req_ids,idx_mapping):
    (draft,base,budget),m._batch_budget=m._batch_budget,None
    n=len(req_ids)
    ds=np.fromiter(map(draft.__getitem__,req_ids),np.int32,count=n)
    base=np.fromiter(map(base.__getitem__,req_ids),np.int32,count=n)
    total=int(ds.sum())
    if 0<budget<total:
        slots=np.fromiter(map(m.req_states.req_id_to_index.__getitem__,req_ids),np.int32,count=n)
        cap=assign(ds,m._stale_confidences[m._stale_idx].np[slots],budget)
        admit=ReadyCounts(cap) if m._copy_admitted_drafts_to_host else None
    else:
        cap=ds if budget else np.zeros_like(ds);admit=None
    cu=np.empty(n+1,dtype=np.int32);cu[0]=0
    np.cumsum(cap+m.num_bonus_tokens,out=cu[1:])
    loc=np.empty(m.query_start_loc.shape[0],dtype=np.int32);loc[0]=0
    np.cumsum(base+cap,out=loc[1:n+1]);loc[n+1:]=loc[n]
    async_tensor_h2d(cu,out=m._cu_num_logits[:n+1])
    async_tensor_h2d(loc,out=m.query_start_loc)
    return m._cu_num_logits[:n+1],m.query_start_loc,budget,admit
