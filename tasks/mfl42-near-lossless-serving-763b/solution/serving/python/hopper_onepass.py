"""One host ranking produces the batch budget and all per-request offsets."""
import numpy as np
from hopper_budget import ReadyCounts
from vllm.utils.torch_utils import async_tensor_h2d

def budget(m,scheduled,drafts):
    ids=list(scheduled);n=len(ids)
    ds=np.fromiter((len(drafts.get(r,())) for r in ids),np.int32,count=n)
    base=np.fromiter(scheduled.values(),np.int32,count=n)-ds
    total=int(base.sum());capacity=int(ds.sum())
    kmax=min(capacity,max(0,m._max_total_logits-n*m.num_bonus_tokens))
    slots=np.fromiter(map(m.req_states.req_id_to_index.__getitem__,ids),np.int32,count=n)
    p=m._stale_confidences[m._stale_idx].np[slots].astype(np.float64)
    score=np.cumprod(np.nan_to_num(p,nan=0.).clip(0.,1.),axis=1)
    valid=np.flatnonzero((np.arange(m.num_speculative_steps)[None,:]<ds[:,None]).ravel())
    vals=score.ravel()[valid]
    order=np.argsort(-vals,kind='stable')[:kmax]
    ndraw=int(np.count_nonzero(m.req_states.num_computed_tokens_np[slots]+base>=m.req_states.prefill_len.np[slots]))
    gains=np.empty(kmax+1,dtype=np.float64);gains[0]=0.;np.cumsum(vals[order],out=gains[1:])
    d,v=m.cost_tables
    nb=int(np.argmax((ndraw+gains)/(d[n]+v[total:total+kmax+1])))
    cap=ds if nb==capacity else np.bincount(valid[order[:nb]]//m.num_speculative_steps,minlength=n).astype(np.int32)
    # Slots are unique and may enter, finish or be recycled between steps.
    # A new set of entries is published for every call, including zero drafts.
    if not hasattr(m,'_dsv_current'):
        m._dsv_current=np.empty(m.req_states.max_num_reqs,dtype=np.int32)
        m._dsv_base=np.empty_like(m._dsv_current)
    m._dsv_current[slots]=cap;m._dsv_base[slots]=base
    m._batch_budget=(None,capacity,nb)
    return total+nb

def allocate(m,req_ids,mapping):
    (_,capacity,nb),m._batch_budget=m._batch_budget,None
    n=len(req_ids)
    slots=np.fromiter(map(m.req_states.req_id_to_index.__getitem__,req_ids),np.int32,count=n)
    cap=m._dsv_current[slots]
    base=m._dsv_base[slots]
    cu=np.empty(n+1,dtype=np.int32);cu[0]=0
    np.cumsum(cap+m.num_bonus_tokens,out=cu[1:])
    loc=np.empty(m.query_start_loc.shape[0],dtype=np.int32);loc[0]=0
    np.cumsum(base+cap,out=loc[1:n+1]);loc[n+1:]=loc[n]
    async_tensor_h2d(cu,out=m._cu_num_logits[:n+1])
    async_tensor_h2d(loc,out=m.query_start_loc)
    admit=ReadyCounts(cap) if m._copy_admitted_drafts_to_host and 0<nb<capacity else None
    return m._cu_num_logits[:n+1],m.query_start_loc,nb,admit
