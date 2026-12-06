"""Compare speculative rollback to stock vLLM's full-state buffer.

Run on CUDA with the candidate overlays installed. Token blocks are ragged;
physical sequence slots are reordered, temporarily removed, padded and reused.
A slot that is reset starts at its externally supplied committed state.
"""
import torch
from vllm.model_executor.layers.fla.ops.fused_recurrent import fused_recurrent_gated_delta_rule_fwd
from vllm.model_executor.layers.fla.ops.spec_gdn import journal_shape
from vllm.model_executor.models.qwen3_next import fused_gdn_gating
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.model_executor.layers.fla.ops import prepared_journal

@torch.inference_mode()
def check(b,d,steps,vector=True):
    torch.manual_seed(12193+b*19+d)
    device='cuda';hv=32;h=16;k=v=128
    initial=torch.randn((b,hv,v,k),device=device)*.1
    compressed=initial.clone()
    dense=initial[:,None].repeat(1,d+1,1,1,1).reshape(-1,hv,v,k)
    journal=torch.zeros((b,*journal_shape((hv,v,k),d)),device=device)
    def random(*s):return torch.randn(s,device=device,dtype=torch.bfloat16)
    conv1=random(b,d+3,8192).transpose(1,2);conv2=conv1.clone(memory_format=torch.preserve_format)
    w=random(8192,4);al=random(32).float();bias=random(32)
    history=torch.ones(b,dtype=torch.int32)
    for step in range(steps):
        order=torch.randperm(b)[:max(1,b-step%min(8,b))]
        widths=(11,9,1,8,7,11,2,9) if d==10 else (9,7,1,5,7,9,2,6)
        width=widths[step%len(widths)]
        cnt=torch.randint(1,width+1,(len(order),),dtype=torch.int32)
        if step%3:cnt.fill_(width)
        if step%5==0:cnt[-1]=0
        accept=torch.minimum(history[order],torch.randint(1,d+2,(len(cnt),),dtype=torch.int32))
        if step%6==0:accept=history[order].clone()
        if step%8==2:
            # vLLM's prefill may assign a physical slot to a different request.
            slot=int(order[0]);compressed[slot].copy_(initial[slot]);dense[slot*(d+1)].copy_(initial[slot])
            # A reset that happens on a padding-only step still discards the
            # previous occupant's acceptance history and convolution buffer.
            history[slot]=1;conv1[slot].zero_();conv2[slot].zero_()
            accept[0]=1
        if step%9==1:order[-1]=-1
        starts=torch.cat((torch.zeros(1,dtype=torch.int32),cnt.cumsum(0,dtype=torch.int32))).cuda()
        nt=int(cnt.sum())
        if not nt:continue
        x=random(nt,12288)[:,:8192]
        x2=torch.empty_strided(x.shape,x.stride(),device=device,dtype=x.dtype);x2.copy_(x)
        a=random(nt,32);bb=random(nt,32)
        g,beta=fused_gdn_gating(al,a,bb,bias)
        slots=order.int().cuda()
        valid=(order>=0)&(cnt>0)
        tokenmask=(order>=0).repeat_interleave(cnt.long()).cuda()
        table=slots[:,None]*(d+1)+torch.arange(d+1,device=device,dtype=torch.int32)[None,:]
        table.masked_fill_(slots[:,None]<0,-1)
        def convolve(u,cache):
            y=causal_conv1d_update(u,cache,w,None,"silu",conv_state_indices=slots,
                    num_accepted_tokens=accept.cuda(),query_start_loc=starts,max_query_len=d+1,validate_data=False)
            return [vv.reshape(1,nt,-1,128) for vv in y.split((2048,2048,4096),-1)]
        q,key,val=convolve(x,conv1)
        gold,_=fused_recurrent_gated_delta_rule_fwd(q.contiguous(),key.contiguous(),val.contiguous(),
                    g,beta,k**-.5,dense,True,starts,table,accept.cuda(),True)
        approx=torch.zeros_like(val,memory_format=torch.contiguous_format)
        if vector:
            from vllm.model_executor.layers.fla.ops import vector_conv
            vector_conv.run(x2,w,None,conv2,slots[:,None],accept.cuda(),starts,a,bb,al,bias,approx,compressed,journal,query_width=width)
        else:
            q2,k2,v2=convolve(x2,conv2)
            prepared_journal.run(q2,k2,v2,a,bb,al,bias,approx,compressed,journal,starts,slots[:,None],accept.cuda())
        assert torch.equal(conv1,conv2),("convolution state",b,d,step)

        a,b0=gold[0,tokenmask],approx[0,tokenmask]
        assert torch.equal(a,b0),('output',b,d,step,(a!=b0).sum().item(),(a.float()-b0.float()).abs().max().item())
        ix=order[valid].long().cuda()
        if len(ix):
            a,b0=dense[ix*(d+1)],compressed[ix]
            assert torch.equal(a,b0),('committed state',b,d,step,(a!=b0).sum().item(),(a-b0).abs().max().item())
        history[order[valid]]=cnt[valid]
    print(f'Stock full-state convolution/GDN vs prepared journal (vector={vector}): B={b}, K={d}, {steps} steps, bit-identical.',flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--depth',type=int,default=8,choices=(8,10))
    args=p.parse_args()
    for b in (1,3,16,35):
        check(b,args.depth,64)
