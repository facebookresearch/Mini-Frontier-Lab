"""Full-vocabulary extremes: impossible proposals, certain matches, arbitrary
shortlists and a mixture of prefill/verification rows with permuted ownership."""
from types import SimpleNamespace
import torch
from vllm.v1.spec_decode.compact_mtp import verify_drafts
@torch.inference_mode()
def test(dtype):
    torch.manual_seed(9311)
    b,d,v,s=19,6,248320,16384
    dev='cuda';raw_ids=torch.randperm(v,device=dev);ids=raw_ids[:s];outside=raw_ids[s:]
    sorted_ids,order=ids.sort();inverse=ids.new_full((v,),-1)
    inverse[ids]=torch.arange(s,device=dev)
    q=torch.zeros(d,b,s,device=dev)
    local=torch.randint(s,(d,b),device=dev)
    q.scatter_(2,local[:,:,None],1.)
    source=torch.randperm(b,device=dev,dtype=torch.int32)
    lengths=[(7*r+3)%(d+1) if r%3 else r%(d+1) for r in range(b)]
    lengths[-1]=d;lens=torch.tensor(lengths,device=dev,dtype=torch.int32)
    prop=ids[local[:,source.long()]].T.contiguous()
    path=torch.cat([row[:n] for row,n in zip(prop,lengths)]).int()
    meta=SimpleNamespace(num_draft_tokens=lengths,max_spec_len=d,draft_token_ids=path,
            cu_num_draft_tokens=lens.cumsum(0,dtype=torch.int32))
    # No proposal law is needed for rows having only a prompt root.
    source[lens==0]=-1
    index=(sorted_ids,order,torch.searchsorted(sorted_ids,torch.arange(0,(v+2047)//2048+1,device=dev)*2048).int(),inverse>=0)
    logits=torch.full((sum(lengths)+b,v),-1000.,device=dev,dtype=dtype)
    chosen=[];take=[];offset=0
    for r,n in enumerate(lengths):
        k=r%(n+1);take.append(k);rr=[]
        for j in range(n+1):
            # A single finite policy outcome, with the first mismatch at k.
            tok=prop[r,j] if j<k else outside[r*(d+1)+j]
            logits[offset+j,tok]=0
            if j<=k:rr.append(int(tok))
        chosen.append(rr);offset+=n+1
    for i in range(4):
        stop=[];o=verify_drafts(logits,meta,q,inverse,source,True,lambda st:stop.append(st.clone()),index)
        assert stop[0].tolist()==take
        for r,rr in enumerate(chosen):
            row=o.sampled_token_ids[r]
            assert row[row>=0].tolist()==rr
            lp=o.logprobs_tensors.logprobs.reshape(b,d+1)[r,:len(rr)]
            ranks=o.logprobs_tensors.selected_token_ranks.reshape(b,d+1)[r,:len(rr)]
            assert (lp==0).all() and (ranks==1).all()
    print('full-policy support at boundary/inside/outside shortlist',dtype,'rows',b,'stops',sorted(set(take)),flush=True)
if __name__=='__main__':
    for dtype in (torch.bfloat16,torch.float32):test(dtype)
