"""Check every target probability and log-probability, not just emitted IDs."""
import torch
from vllm.triton_utils import triton, tl
from vllm.v1.spec_decode.compact_mtp import _p, _lp
from vllm.v1.spec_decode.stock_norm import norm

@triton.jit
def _read(X, M, Z, P, LP, V: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    tl.store(P + r * V + i, _p(X, M, Z, r, i, i < V, V, True), i < V)
    tl.store(LP + r * V + i, _lp(X, M, Z, r, i, i < V, V, True), i < V)

@torch.inference_mode()
def main():
    v = 248320
    torch.manual_seed(23892)
    device = 'cuda'
    region = torch.randperm(v, device=device)[:16384]
    mask = torch.zeros(v, device=device, dtype=torch.bool)
    mask[region] = True
    tested = 0
    for dt in (torch.float32, torch.bfloat16):
        for scale in (.25, 3., 15., 48.):
            x = (torch.randn((14,v), device=device, dtype=dt)*scale).contiguous()
            # Flat, almost deterministic, restricted support, cutoff ties,
            # and mixtures with appreciable weight far outside the shortlist.
            x[0].zero_()
            x[1].fill_(-100.).index_fill_(0,region[:1],0.)
            x[2,::2] = -float('inf')
            x[3].fill_(-float('inf')); x[3,region[::5]] = 0.
            x[4,:8192] = x[4].max()
            x[5].fill_(-float('inf')); x[5,::12000] = -1.
            m,z,_,_,_,outside = norm(x,mask)
            p = torch.empty(x.shape,device=device,dtype=torch.float64)
            lp = torch.empty_like(x,dtype=torch.float32)
            _read[(len(x),triton.cdiv(v,512))](x,m,z,p,lp,v,512)
            raw = torch.softmax(x,dim=-1,dtype=torch.float32)
            ref = raw.double()/raw.double().sum(-1,keepdim=True)
            assert torch.equal((p*z[:,2:3]).float(),raw)
            assert torch.equal(lp,torch.log_softmax(x,dim=-1,dtype=torch.float32))
            torch.testing.assert_close(p,ref,rtol=3.e-15,atol=1.e-315)
            torch.testing.assert_close(outside,ref[:,~mask].sum(-1),rtol=3.e-15,atol=1.e-315)
            tested += x.numel()
    print('every FP32 target weight and recorded log-prob exactly matched;',
          tested,'entries, FP64 normalized policy and outside mass checked',flush=True)

if __name__=='__main__':main()
