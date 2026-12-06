# SPDX-License-Identifier: Apache-2.0
"""Two short CUDA graphs for the lossless verifier. Keep the original logits
in place, and publish accepted lengths between prefix selection and drawing
the correction. All arithmetic is shared with the eager verifier."""
from types import SimpleNamespace
import torch
from vllm.triton_utils import triton,tl
from vllm.v1.outputs import LogprobsTensors,SamplerOutput

@triton.jit
def _bind(X,Address,Rows,Src,Tokens,Ids,Prefix,Cu,N:tl.constexpr,D:tl.constexpr,BL:tl.constexpr):
    p=tl.program_id(0);i=p*BL+tl.arange(0,BL)
    if p==0:tl.store(Address,X.to(tl.int64))
    tl.store(Src+i,tl.load(Rows+i,i<N,other=0),i<N)
    tl.store(Cu+i,tl.load(Prefix+i,i<N,other=0),i<N)
    tl.store(Ids+i,tl.load(Tokens+i,i<N*D,other=0),i<N*D)

class VerifyGraphs:
    def __init__(self,proposal):
        self.proposal=proposal
        depth,n,_=proposal.probs.shape;dev=proposal.probs.device
        self.addr=torch.empty(1,device=dev,dtype=torch.int64)
        self.src=torch.empty(n,device=dev,dtype=torch.int32)
        self.cu=torch.empty_like(self.src)
        self.ids=self.src.new_empty(n*depth)
        self.seen={};self.records={};self.pool=None

    def run(self,x,spec,source,scores,publish,shortlist):
        b=len(spec.num_draft_tokens);d=spec.max_spec_len
        key=(b,d,x.dtype,scores)
        record=self.records.get(key)
        if record is None:
            seen=self.seen.get(key,0)+1;self.seen[key]=seen
            # One-off ragged sizes use eager verification.
            if seen<6 or len(self.records)>=100:return None
        addr=self.addr if x.dtype==torch.bfloat16 else self.addr.view(torch.uint64)
        _bind[(triton.cdiv(b*d,128),)](x,addr,source,self.src,spec.draft_token_ids,self.ids,
                                       spec.cu_num_draft_tokens,self.cu,b,d,128)
        if record is None:
            from .compact_mtp import verify_phases
            buffered=SimpleNamespace(num_draft_tokens=[d]*b,max_spec_len=d,
                        draft_token_ids=self.ids[:b*d],cu_num_draft_tokens=self.cu[:b])
            def steps():
                return verify_phases(addr,buffered,self.proposal.probs,self.proposal.inverse_vocab,
                                      self.src,scores,shortlist,tuple(x.shape))
            # Warm up the indirect specialization before capturing it. The
            # result is discarded; future draws have independent fresh randomness.
            warm=steps();next(warm);next(warm);warm.close()
            first=torch.cuda.CUDAGraph();last=torch.cuda.CUDAGraph();phases=steps()
            with torch.cuda.graph(first,pool=self.pool):
                stops=next(phases)
            with torch.cuda.graph(last,pool=first.pool()):
                output=next(phases)
            phases.close()
            self.pool=first.pool()
            record=first,last,stops,output;self.records[key]=record
        first,last,stops,output=record
        first.replay();publish(stops);last.replay()
        # Async output bookkeeping may outlive the next graph replay.
        tokens=output.sampled_token_ids.clone()
        lp=output.logprobs_tensors
        if lp is not None:
            lp=LogprobsTensors(tokens.view(-1,1),lp.logprobs.clone(),lp.selected_token_ranks.clone())
        return SamplerOutput(tokens,lp)
