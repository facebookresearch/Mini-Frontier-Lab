"""Check the proposal kernel actually used by the recurrent drafter.

For each emitted token, reproduce its integer-CDF lookup from the saved Q
alone. Include zero and maximal RNG words, duplicate pointer IDs, a sparse
prior, sharply peaked distributions, and a vocabulary not divisible by a
power of two.
"""
import inspect,torch,triton
from vllm.v1.spec_decode.history_kernels import _pick

@torch.inference_mode()
def run(v,d,gap=False,bank=False):
    torch.manual_seed(1723+v+d+gap+bank);B=67;D=8;V24=1<<24;dev='cuda';dt=torch.bfloat16;hs=v+128
    def f(*shape):return torch.randn(shape,device=dev,dtype=dt)
    head=f(B,hs);head[:B//5,:v]*=12
    native=f(B,v);emb=f(v+1,96)
    cand=torch.randint(v+1,(B,8),device=dev);cand[:,1]=cand[:,0];cand[::9,:]=v
    alive=torch.rand(B,8,device=dev)>.3;alive[::11]=False
    initial_alive=alive.clone()
    lens=torch.randint(1,9,(B,8),device=dev).float()
    dist=torch.rand_like(lens)*10
    stats=f(4);bias=f(1);db=f(D);gain=f(1);temp=f(1);sc=f(D).abs()+.1
    noise=torch.randint(V24,(B,),device=dev,dtype=torch.int32);noise[0]=0;noise[1]=V24-1
    store=torch.empty(B,v,device=dev);local=torch.empty(B,device=dev,dtype=torch.long)
    out=torch.empty(B,D,device=dev,dtype=torch.long);ids=torch.randperm(v*2,device=dev)[:v].contiguous()
    extension='Prior' in inspect.signature(_pick.fn).parameters
    if not extension and (gap or bank):return
    args=[]
    if extension:
        prior=torch.zeros(B,v,device=dev);prior.scatter_add_(1,cand.clamp(max=v-1),torch.rand_like(lens))
        pg=torch.rand(B,2,device=dev)
        args=[prior,pg,bank,f(D,6),gap]
    if 'TOPIC' in inspect.signature(_pick.fn).parameters:
        slots=torch.randperm(B,device=dev,dtype=torch.int32)
        args += [torch.randn(B,v,device=dev,dtype=torch.float16),slots,True]
    if 'RECALL' in inspect.signature(_pick.fn).parameters:
        l=39;near=torch.randint(l,(B,8),device=dev,dtype=torch.int32)
        slots=torch.randperm(B,device=dev,dtype=torch.int32)
        mi=torch.randint(v,(B,l,8),device=dev,dtype=torch.int16);mi[:,:,:2]=7
        mw=torch.rand((B,l,8),device=dev,dtype=torch.float16);mw[:3]=0.
        par=f(8,19);par[:,18]=.8
        args.extend([near,slots,mi,mw,par,torch.empty_like(store),l,True])
    _pick[(B,)](head,native,emb,cand,alive,lens,dist,stats,bias,db,gain,temp,sc,noise,store,local,out,ids,
                d,v,D,1,hs,triton.next_power_of_2(v),True,*args,num_warps=16)
    intervals=store.double()*V24
    assert (intervals>=0).all() and torch.equal(intervals,intervals.floor())
    endpoints=intervals.long().cumsum(1);assert (endpoints[:,-1]==V24).all()
    # Include hits exactly on a positive CDF boundary in a second pass.
    for at in (0,1):
        for r in range(B):
            assert int(local[r])==int(torch.searchsorted(endpoints[r],noise[r].long(),right=True))
        assert torch.equal(out[:,d],ids[local])
        if at==0:
            best=store.argmax(1);hi=endpoints.gather(1,best[:,None])[:,0].clamp(max=V24-1)
            noise.copy_(hi.int());alive.copy_(initial_alive)
            _pick[(B,)](head,native,emb,cand,alive,lens,dist,stats,bias,db,gain,temp,sc,noise,store,local,out,ids,
                    d,v,D,1,hs,triton.next_power_of_2(v),True,*args,num_warps=16)
            vals=store.double()*V24;endpoints=vals.long().cumsum(1)
            assert (vals>=0).all() and torch.equal(vals,vals.floor()) and (endpoints[:,-1]==V24).all()
    print('exact recorded proposal',v,d,gap,bank,flush=True)
if __name__=='__main__':
    for v in (15999,16384):
        for d in (0,2,6):
            for gap,bank in ((False,False),(True,False),(True,True)):run(v,d,gap,bank)
