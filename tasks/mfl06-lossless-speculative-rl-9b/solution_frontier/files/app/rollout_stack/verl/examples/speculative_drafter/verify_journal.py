"""Compare speculative rollback to stock vLLM's full-state buffer.

Run on CUDA with the candidate overlays installed. Token blocks are ragged;
physical sequence slots are reordered, temporarily removed, padded and reused.
A slot that is reset starts at its externally supplied committed state.
"""
import torch
from vllm.model_executor.layers.fla.ops.fused_recurrent import fused_recurrent_gated_delta_rule_fwd
from vllm.model_executor.layers.fla.ops.spec_gdn import recurrent_verify,journal_shape

@torch.inference_mode()
def check(b,d,steps):
    torch.manual_seed(12193+b*19+d)
    device='cuda';hv=32;h=16;k=v=128
    initial=torch.randn((b,hv,v,k),device=device)*.1
    compressed=initial.clone()
    dense=initial[:,None].repeat(1,d+1,1,1,1).reshape(-1,hv,v,k)
    journal=torch.zeros((b,*journal_shape((hv,v,k),d)),device=device)
    history=torch.ones(b,dtype=torch.int32)
    for step in range(steps):
        order=torch.randperm(b)[:max(1,b-step%min(8,b))]
        cnt=torch.randint(1,d+2,(len(order),),dtype=torch.int32)
        if step%5==0:cnt[-1]=0
        accept=torch.minimum(history[order],torch.randint(1,d+2,(len(cnt),),dtype=torch.int32))
        if step%6==0:accept=history[order].clone()
        if step%8==2:
            # vLLM's prefill may assign a physical slot to a different request.
            slot=int(order[0]);compressed[slot].copy_(initial[slot]);dense[slot*(d+1)].copy_(initial[slot])
            accept[0]=1
        if step%9==1:order[-1]=-1
        starts=torch.cat((torch.zeros(1,dtype=torch.int32),cnt.cumsum(0,dtype=torch.int32))).cuda()
        nt=int(cnt.sum())
        if not nt:continue
        x=torch.randn((1,nt,(2*h+hv)*k),dtype=torch.bfloat16,device=device)
        q,key,val=[u.reshape(1,nt,-1,k) for u in x.split((h*k,h*k,hv*k),-1)]
        g=-torch.rand((1,nt,hv),device=device)*2
        beta=torch.rand_like(g).bfloat16()
        slots=order.int().cuda()
        valid=(order>=0)&(cnt>0)
        tokenmask=(order>=0).repeat_interleave(cnt.long()).cuda()
        table=slots[:,None]*(d+1)+torch.arange(d+1,device=device,dtype=torch.int32)[None,:]
        table.masked_fill_(slots[:,None]<0,-1)
        gold,_=fused_recurrent_gated_delta_rule_fwd(q.contiguous(),key.contiguous(),val.contiguous(),
                    g,beta,k**-.5,dense,True,starts,table,accept.cuda(),True)
        approx=recurrent_verify(q,key,val,g,beta,compressed,journal,starts,slots[:,None],accept.cuda())
        a,b0=gold[0,tokenmask],approx[0,tokenmask]
        assert torch.equal(a,b0),('output',b,d,step,(a!=b0).sum().item(),(a.float()-b0.float()).abs().max().item())
        ix=order[valid].long().cuda()
        if len(ix):
            a,b0=dense[ix*(d+1)],compressed[ix]
            assert torch.equal(a,b0),('committed state',b,d,step,(a!=b0).sum().item(),(a-b0).abs().max().item())
        history[order[valid]]=cnt[valid]
    print(f'Stock full-state vs journal: B={b}, K={d}, {steps} steps, bit-identical.',flush=True)

if __name__=='__main__':
    for b in (3,17):
        for d in (3,6,8):check(b,d,45)
