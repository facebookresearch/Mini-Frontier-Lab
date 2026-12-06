import importlib.util
import sys
from itertools import chain
from pathlib import Path
import torch
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

path = Path(__file__).resolve().parents[3] / "engine_overlays/v1/spec_decode/compact_mtp.py"
spec = importlib.util.spec_from_file_location("compact_mtp", path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
device = sys.argv[1]
large = "large" in sys.argv
torch.manual_seed(819)
def check(lengths, vocab, short, fixed=False, dtype=torch.float32, storage=None):
    B, depth = len(lengths), max(lengths)
    ids = torch.randperm(vocab, device=device)[:short]
    # In async verification the last draw can have more slots and a greater
    # physical depth than the requests that survived into this schedule.
    stored_depth,capacity = storage or (depth,B)
    assert stored_depth>=depth and capacity>=B
    q = torch.rand((stored_depth,capacity,short), device=device)
    q /= q.sum(-1,keepdim=True)
    source = torch.randperm(capacity, device=device)[:B].int()
    for row,n in enumerate(lengths):
        if storage and not n:source[row]=-1  # admitted since the previous draw
    if fixed:
        q.fill_(1 / short)
    ds = ids[(q / torch.empty_like(q).exponential_()).argmax(-1)][:,source.long()].T.tolist()
    ds = [row[:n] for n,row in zip(lengths,ds)]
    lens = torch.tensor(lengths, dtype=torch.int32, device=device)
    empty = lens.new_empty(0)
    m = SpecDecodeMetadata(
        torch.tensor(list(chain.from_iterable(ds)), dtype=torch.int32, device=device),
        lengths, lens.cumsum(0, dtype=torch.int32), (lens+1).cumsum(0,dtype=torch.int32),
        empty, empty, empty,
    )
    inv = ids.new_full((vocab,),-1)
    inv[ids] = torch.arange(short, device=device)
    logits = torch.randn(sum(lengths)+B,vocab, device=device, dtype=dtype)
    if fixed:
        logits[:] = torch.linspace(-1,1,vocab,device=device)
    if vocab==248320:
        # High-overlap, nonidentical full-vocabulary distributions exercise
        # accepted, corrected and bonus tokens on the large-vocabulary path.
        offset=0
        for i,n in enumerate(lengths):
            for d in range(n):
                logits[offset+d,ids]=(q[d,source[i].long()].log()+14.4).to(dtype)
            offset+=n+1
    index,order=ids.sort()
    limits=torch.searchsorted(index,torch.arange(0,(vocab+2047)//2048+1,device=device)*2048).int()
    index=(index,order,limits,inv>=0)
    rng=torch.cuda.get_rng_state()
    dense=module.verify_drafts(logits,m,q,inv,source,True)
    torch.cuda.set_rng_state(rng)
    o = module.verify_drafts(logits,m,q,inv,source,True,shortlist_index=index)
    assert torch.equal(dense.sampled_token_ids,o.sampled_token_ids)
    x = o.sampled_token_ids
    lp = o.logprobs_tensors.logprobs.reshape_as(x)
    ranks = o.logprobs_tensors.selected_token_ranks.reshape_as(x)
    logp = logits.log_softmax(-1, dtype=torch.float32)
    pos = torch.arange(x.shape[1], device=device)
    init = m.cu_num_sampled_tokens - torch.tensor(lengths, device=device) - 1
    line = (init[:,None] + pos[None,:])[x>=0].long()
    token = x[x>=0].long()
    expected = logp[line,token]
    assert torch.equal(expected,lp[x>=0])
    assert torch.equal((logp[line] >= expected[:,None]).sum(-1),ranks[x>=0])
    assert (x[:,0] >= 0).all() and ((x>=0).int().diff(dim=-1)<=0).all()
    for i, row in enumerate(x.tolist()):
        accepted = [v for v in row if v>=0][:-1]
        assert accepted == ds[i][:len(accepted)]
    if fixed:
        freq = torch.bincount(x[:,0].long(),minlength=vocab)/B
        p = logp[0].exp()
        z = (freq-p).abs() / (p*(1-p)/B).sqrt()
        print("requests",B,"max z",float(z.max()),"first-token TV",float((freq-p).abs().sum()/2))
        assert z.max()<5.5
    print("checked output/log-prob/rank alignment",len(token),vocab,short, flush=True)
check([3,1,0,2,3,3,1], 2599,17)
check([1,0,1],19,3)
if large:
    for dtype in (torch.bfloat16, torch.float32):
        check([5,0,2,3,1,5,5],248320,16384,dtype=dtype)
        check([8,2,0,7,3,1],248320,16384,dtype=dtype,storage=(10,12))
        check([6,6,6,6],248320,16384,dtype=dtype,storage=(8,17))
        check([10,8,6,0,1],248320,16384,dtype=dtype,storage=(10,9))
    check([2,0,3,1]*25000,16,9,True)

def check_joint_distribution():
    v, s, b = 7, 4, 120000
    ids = torch.tensor([1,3,4,6],device=device)
    inv = ids.new_full((v,),-1)
    inv[ids] = torch.arange(s,device=device)
    p0 = torch.tensor([.04,.16,.08,.08,.24,.1,.30],device=device)
    p1 = torch.empty((v,v),device=device).uniform_(.01,1).pow_(2)
    p1 /= p1.sum(-1,keepdim=True)
    q0 = torch.tensor([.29,.11,.49,.11],device=device)
    q1 = torch.empty((v,s),device=device).uniform_(.01,1)
    q1 /= q1.sum(-1,keepdim=True)
    source = torch.arange(b,dtype=torch.int32,device=device)
    q = torch.empty((2,b,s),device=device)
    q[0] = q0
    draft0 = ids[(q[0] / torch.empty_like(q[0]).exponential_()).argmax(-1)]
    q[1] = q1[draft0]
    draft1 = ids[(q[1] / torch.empty_like(q[1]).exponential_()).argmax(-1)]
    drafts = torch.stack((draft0,draft1),dim=1).flatten().int()
    empty=source.new_empty(0)
    spec=SpecDecodeMetadata(drafts,[2]*b,2*(source+1),3*(source+1),empty,empty,empty)
    logits=torch.stack((p0.log().expand(b,v),p1[draft0].log(),p1[draft1].log()),dim=1).reshape(-1,v)
    x=module.verify_drafts(logits,spec,q,inv,source,False).sampled_token_ids
    first,second=x[:,0].long(),x[:,1].long()
    # A rejection at the first position emitted only one token. Start the
    # next step with a direct target draw at its resulting true prefix.
    mask = second<0
    missing=p1[first[mask]]
    second[mask]=(missing/torch.empty_like(missing).exponential_()).argmax(-1)
    freq=torch.bincount(first*v+second,minlength=v*v).float().reshape(v,v)/b
    p=p0[:,None]*p1
    z=(freq-p).abs()/(p*(1-p)/b).sqrt()
    print("two-token joint",b,"max z",z.max().item(),"TV",((freq-p).abs().sum()/2).item(),flush=True)
    assert z.max()<5.5
if large:
    check_joint_distribution()

def check_integer_proposal():
    path=Path(__file__).resolve().parents[3]/'engine_overlays/v1/spec_decode/history_mtp.py'
    sp=importlib.util.spec_from_file_location('hm_check',path)
    hm=importlib.util.module_from_spec(sp);sys.modules[sp.name]=hm;sp.loader.exec_module(hm)
    for v,b in [(5,373),(16384,47),(15999,1)]:
        w=torch.randn((b,v),device=device).mul_(3.).softmax(-1)
        c=w.double().cumsum(1);c=(c/c[:,-1:]*2**24+.5).floor().int()
        u=torch.randint(1<<24,(b,),device=device,dtype=torch.int32)
        # Include the first/last representable draw; the last column may have zero mass.
        u[0]=2**24-1
        if b>1:u[1]=0
        q=torch.empty_like(w);out=torch.empty(b,device=device,dtype=torch.long)
        tok=torch.empty((b,2),device=device,dtype=torch.long)
        vid=torch.randperm(v,device=device)
        hm._integer_draw[(b,)](w,u,q,out,tok,vid,1,v,2,1<<(v-1).bit_length(),num_warps=16)
        ref=torch.diff(c,dim=1,prepend=torch.zeros_like(c[:,:1]))
        assert torch.equal(ref,q.mul(2**24).int()) and torch.equal(q.sum(1),torch.ones_like(q[:,0]))
        assert torch.equal(out,(c<=u[:,None]).long().sum(1)) and torch.equal(tok[:,1],vid[out])
        assert (q[torch.arange(b,device=device),out]>0).all()
        print('integer proposal exact masses, CDF draws',b,v,flush=True)
check_integer_proposal()
