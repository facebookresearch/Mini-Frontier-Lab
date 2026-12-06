# SPDX-License-Identifier: Apache-2.0
"""Request-local feedback for a speculative *proposal*.

The verifier labels imagined prefixes as well as accepted ones. For recent
blocks retain a sparse sketch of how its policy differed from the uncorrected
drafter, keyed by the proposal state that made the prediction. Every draw is
still verified with the probabilities of the corrected, integer-CDF sampler.
"""
import torch
from torch.nn import functional as F
from vllm.triton_utils import triton,tl
from .bank_fast import _seg

@triton.jit
def _wordkey(x,local):
    w=x.to(tl.bfloat16).to(tl.uint16,bitcast=True).to(tl.uint32)
    h=w^tl.where((w&32768)!=0,65535,32768).to(tl.uint32)
    return (h<<16)|(65535-local.to(tl.uint32))

@triton.jit
def _scan(X,Sorted,Order,Q0,Cu,Source,PT,QT,MS,V:tl.constexpr,S:tl.constexpr,
          D:tl.constexpr,C:tl.constexpr,T:tl.constexpr,K:tl.constexpr,BL:tl.constexpr):
    node=tl.program_id(0);r=node//D;d=node%D;t=tl.program_id(1)
    hi=tl.load(Cu+r);lo=0 if r==0 else tl.load(Cu+r-1)
    src=tl.load(Source+r);j=t*BL+tl.arange(0,BL);jj=tl.arange(0,K)
    zp=tl.full((K,),0,tl.uint32);zq=zp;m=-1.e8;sm=0.
    if d<hi-lo-1 and src>=0 and src<C:
        local=tl.load(Order+j,j<S,other=0);ids=tl.load(Sorted+j,j<S,other=0)
        x=tl.load(X+(lo+d).to(tl.int64)*V+ids,j<S,other=-1.e8).to(tl.float32)
        q=tl.load(Q0+(d*C+src)*S+local,j<S,other=0.).to(tl.float32)
        m=tl.max(x,0);sm=tl.sum(tl.exp(x-m),0)
        zp=tl.topk(tl.where(j<S,_wordkey(x,local),0),K)
        # q0 is FP16. Key order must retain its small probability differences.
        kq=(q.to(tl.float16).to(tl.uint16,bitcast=True).to(tl.uint32)<<16)|(65535-local.to(tl.uint32))
        zq=tl.topk(tl.where(j<S,kq,0),K)
    dest=(node*T+t)*K+jj
    tl.store(PT+dest,zp);tl.store(QT+dest,zq)
    tl.store(MS+(node*T+t)*2,m);tl.store(MS+(node*T+t)*2+1,sm)

@triton.jit
def _join(X,Vids,Inv,Q0,OldRep,Cu,Starts,Source,Tokens,Pos,Take,Slots,PT,QT,MS,
          HID,PQ,Rep,Tok,P0,Good,Comm,Cursor,epoch,
          V:tl.constexpr,S:tl.constexpr,D:tl.constexpr,C:tl.constexpr,H:tl.constexpr,T:tl.constexpr,
          K:tl.constexpr,BS:tl.constexpr,BT:tl.constexpr):
    node=tl.program_id(0);r=node//D;d=node%D;slot=tl.load(Slots+r)
    hi=tl.load(Cu+r);lo=0 if r==0 else tl.load(Cu+r-1)
    src=tl.load(Source+r);at=tl.load(Starts+r+1)-(hi-lo)+d
    ok=(d<hi-lo-1)&(src>=0)&(src<C)&(at>=tl.load(Starts+r))&(at<tl.load(Starts+r+1));target=(slot*H+epoch)*D+d
    tl.store(Good+target,ok)
    if d==0:tl.store(Cursor+slot,epoch)
    if ok:
        j=tl.arange(0,BS);i=tl.arange(0,K);pkey=tl.topk(tl.load(PT+node*T*K+j,j<T*K,0).to(tl.uint32),K)
        qkey=tl.topk(tl.load(QT+node*T*K+j,j<T*K,0).to(tl.uint32),K)
        pi=(65535-(pkey&65535)).to(tl.int32);qi=(65535-(qkey&65535)).to(tl.int32)
        loc=tl.arange(0,2*K);local=tl.where(loc<K,tl.gather(pi,loc%K,0),tl.gather(qi,loc%K,0))
        dup=tl.sum((qi[:,None]==pi[None,:]).to(tl.int32),1)>0
        full=tl.load(Vids+local)
        t=tl.arange(0,BT)
        m=tl.load(MS+(node*T+t)*2,t<T,other=-1.e30)
        sm=tl.load(MS+(node*T+t)*2+1,t<T,other=0.)
        mm=tl.max(m,0);norm=tl.sum(sm*tl.exp(m-mm),0)
        x=tl.load(X+(lo+d).to(tl.int64)*V+full).to(tl.float32)
        p=tl.exp(x-mm)/norm
        q=tl.load(Q0+(d*C+src)*S+local)
        tl.store(HID+target*(2*K)+loc,tl.where((loc>=K)&tl.gather(dup,loc%K,0),S,local))
        tl.store(PQ+(target*(2*K)+loc)*2,p);tl.store(PQ+(target*(2*K)+loc)*2+1,q)
        word=tl.load(Tokens+at)
        localtok=tl.load(Inv+word,(word>=0)&(word<V),-1)
        tl.store(Tok+target,localtok);tl.store(P0+target,tl.load(Pos+at));tl.store(Comm+target,at<=tl.load(Take+r))
        j0=tl.arange(0,64);tl.store(Rep+target*64+j0,tl.load(OldRep+(d*C+src)*64+j0))

@triton.jit
def _features(State,Rep,OldRep,Tok,Pos,Valid,Comm,Ids,PQ,Base,Best,Cur,Anchor,Out,WA,BA,WC,BC,W:tl.constexpr,
              S:tl.constexpr,M:tl.constexpr,D:tl.constexpr,STEP:tl.constexpr,K:tl.constexpr):
    r=tl.program_id(0);h=tl.program_id(1);i=tl.arange(0,K);j=tl.arange(0,64)
    alive=tl.load(Valid+r*M+h)!=0
    ids=tl.load(Ids+(r*M+h)*K+i).to(tl.int32)
    vp=(ids>=0)&(ids<S)&alive
    p=tl.load(PQ+((r*M+h)*K+i)*2).to(tl.float32);q=tl.load(PQ+((r*M+h)*K+i)*2+1).to(tl.float32)
    qn=tl.load(Base+r*S+ids,vp,0.).to(tl.float32)
    masked=tl.where(vp,q,-1.)
    at=tl.argmax(masked,0);bestq=tl.sum(tl.where(i==at,ids,0),0);ptop=tl.load(Ids+(r*M+h)*K).to(tl.int32)
    bq=tl.sum(tl.where(i==at,qn,0.),0);pq=tl.sum(tl.where(i==0,qn,0.),0);pp=tl.sum(tl.where(i==0,p,0.),0)
    best=tl.load(Best+r).to(tl.int32);mx=tl.load(Base+r*S+best).to(tl.float32)
    cur=tl.load(Cur+r).to(tl.int32);cur=tl.where(cur<S,cur,-1)
    tok=tl.load(Tok+r*M+h).to(tl.int32)==cur
    diff=tl.load(Pos+r*M+h).to(tl.int32)-(tl.load(Anchor+r)+STEP+1)
    key=tl.load(State+r*W+j*(W//64)).to(tl.float32);key*=tl.rsqrt(tl.sum(key*key,0)/64.+1.e-6)
    key=key.to(Rep.dtype.element_ty)
    if h==0:tl.store(Rep+r*64+j,key)
    sim=tl.sum(key.to(tl.float32)*tl.load(OldRep+(r*M+h)*64+j).to(tl.float32),0)/64.
    aq=tl.sum(tl.where(vp,tl.minimum(qn,q),0.),0);ap=tl.sum(tl.where(vp,tl.minimum(qn,p),0.),0)
    ov=tl.sum(tl.where(vp,tl.minimum(p,q),0.),0)
    v0=tl.sum(tl.where(vp,qn*p,0.),0);v1=tl.sum(tl.where(vp,qn*q,0.),0)
    f=tl.arange(0,32);x=tl.full((32,),0.,tl.float32)
    x+=tl.where(f==0,sim,0.);x+=tl.where(f==1,sim*sim,0.);x+=tl.where(f==2,tok.to(tl.float32),0.)
    x+=tl.where(f==3,(best==ptop).to(tl.float32),0.);x+=tl.where(f==4,(best==bestq).to(tl.float32),0.)
    x+=tl.where(f==5,(diff==0).to(tl.float32),0.);x+=tl.where(f==6,(diff==-1).to(tl.float32),0.)
    x+=tl.where(f==7,tl.minimum(8,tl.maximum(-24,diff)).to(tl.float32)/8.,0.)
    x+=tl.where(f==8,STEP/5.,0.);x+=tl.where(f==9,(h%D)/5.,0.);x+=tl.where(f==10,(h//D)/2.,0.)
    x+=tl.where(f==11,tl.load(Comm+r*M+h).to(tl.float32),0.);x+=tl.where(f==12,aq,0.);x+=tl.where(f==13,ap,0.)
    x+=tl.where(f==14,ov,0.);x+=tl.where(f==15,pq,0.);x+=tl.where(f==16,pp,0.);x+=tl.where(f==17,mx,0.)
    x+=tl.where(f==18,bq,0.);x+=tl.where(f==19,v0,0.);x+=tl.where(f==20,v1,0.);x+=tl.where(f==21,1.,0.)
    jh=tl.arange(0,32);jo=tl.arange(0,16)
    a=tl.sum(tl.load(WA+jh[:,None]*32+f[None,:]).to(tl.float32)*x[None,:],1)+tl.load(BA+jh).to(tl.float32)
    a=2.*tl.sigmoid(2.*a)-1.
    g=tl.sum(tl.load(WC+jo[:,None]*32+jh[None,:]).to(tl.float32)*a[None,:],1)+tl.load(BC+jo).to(tl.float32)
    tl.store(Out+(r*M+h)*9+jo,g,jo<9)

@triton.jit
def _adjust(Code,PQ,Alive,Coef,Q,Bias,S:tl.constexpr,M:tl.constexpr,K:tl.constexpr,
            N:tl.constexpr,BM:tl.constexpr,BL:tl.constexpr):
    r=tl.program_id(0);h=tl.arange(0,BM)
    valid=tl.load(Alive+r*M+h,h<M,0).to(tl.int1);A=Coef+(r*M+h)*9
    a=tl.load(A,h<M,0.).to(tl.float32);a=tl.where(valid,a,-45.);mx=tl.maximum(0.,tl.max(a,0))
    w=tl.exp(a-mx)*valid;w=w/(tl.sum(w,0)+tl.exp(-mx))
    j=tl.arange(0,BL);code=tl.load(Code+r*N+j,j<N,other=0);ids=code>>11;idx=code&2047;node=idx//K
    use=(j<N)&(ids>=0)&(ids<S)&tl.gather(valid,node,0)
    p=tl.load(PQ+(r*N+idx)*2).to(tl.float32);q=tl.load(PQ+(r*N+idx)*2+1).to(tl.float32)
    cur=tl.load(Q+r*S+ids,use,other=0.).to(tl.float32)
    lp=tl.log(p+.00018);lq=tl.log(q+.00018);lc=tl.log(cur+.00018)
    delta=tl.minimum(5.,tl.maximum(-5.,lp-lq));prior=tl.minimum(5.,tl.maximum(-5.,lp-lc))
    ap=Coef+(r*M+node)*9
    corr=(tl.load(ap+1).to(tl.float32)*tl.maximum(0.,delta)+tl.load(ap+2).to(tl.float32)*tl.minimum(delta,0.)
          +tl.load(ap+3).to(tl.float32)*tl.maximum(0.,prior)+tl.load(ap+4).to(tl.float32)*tl.minimum(prior,0.))
    rel=tl.sigmoid(tl.load(ap+5).to(tl.float32)+tl.load(ap+6).to(tl.float32)*tl.minimum(5.,tl.abs(lq-lc))
                  +tl.load(ap+7).to(tl.float32)*tl.maximum(-5.,tl.minimum(3.,lc+3.))+tl.load(ap+8).to(tl.float32)*tl.abs(delta))
    term=tl.where(use,tl.gather(w,node,0)*rel*corr,0.)
    lo=tl.gather(ids,tl.maximum(0,j-1),0);hi=tl.gather(ids,tl.minimum(j+1,BL-1),0)
    tot,_=tl.associative_scan((term,(j==0)|(ids!=lo)),0,_seg)
    tl.store(Bias+r*S+ids,tl.minimum(3.,tl.maximum(-3.,tot)),(j<N)&(ids>=0)&(ids<S)&((j==N-1)|(hi!=ids)))

@triton.jit
def _unpack(Slots,Cursor,SrcId,SrcPQ,SrcKey,SrcTok,SrcPos,SrcLive,SrcComm,
            Id,PQ,Key,Tok,Pos,Live,Comm,D:tl.constexpr,H:tl.constexpr,K:tl.constexpr):
    r=tl.program_id(0);h=tl.program_id(1);slot=tl.load(Slots+r).to(tl.int32)
    t=tl.load(Cursor+slot).to(tl.int32);source=(slot*H+(t+H-h//D)%H)*D+h%D
    dst=r*H*D+h;j=tl.arange(0,K);k=tl.arange(0,64);s=tl.arange(0,2*K)
    tl.store(Id+dst*K+j,tl.load(SrcId+source*K+j));tl.store(PQ+dst*2*K+s,tl.load(SrcPQ+source*2*K+s))
    tl.store(Key+dst*64+k,tl.load(SrcKey+source*64+k));tl.store(Tok+dst,tl.load(SrcTok+source))
    tl.store(Pos+dst,tl.load(SrcPos+source));tl.store(Live+dst,tl.load(SrcLive+source));tl.store(Comm+dst,tl.load(SrcComm+source))
@triton.jit
def _order_echo(Id,Code,N:tl.constexpr,BL:tl.constexpr):
    r=tl.program_id(0);i=tl.arange(0,BL);k=tl.load(Id+r*N+i,i<N,0).to(tl.int32)
    out=tl.sort(tl.where(i<N,k*2048+i,2147483647),descending=False)
    tl.store(Code+r*N+i,out,i<N)

class EchoMemory:
    def __init__(self,s):
        self.s=s;D,C,S=s.proposals.probs.shape;D=min(6,D);self.d=D;self.c=C;self.v=S;self.h=3;self.k=16;self.epoch=-1
        dev=s.proposals.probs.device
        make=lambda shape,t:torch.zeros(shape,device=dev,dtype=t)
        self.base=make((D,C,S),torch.float16);self.last=make((D,C,64),torch.float8_e4m3fn)
        self.best=make((D,C),torch.int32);self.cursor=make((C,),torch.int32)
        shape=(C,self.h*D)
        self.ids=make((*shape,self.k*2),torch.int16);self.pq=make((*shape,self.k*2,2),torch.float16)
        self.rep=make((*shape,64),torch.float8_e4m3fn);self.pos=make(shape,torch.int32);self.tok=make(shape,torch.int16)
        self.valid=make(shape,torch.uint8);self.comm=make(shape,torch.uint8)
    def reset(self,slots):
        self.valid.index_fill_(0,slots,0)
    def observe(self,engine,slots,tokens,pos,ix,meta):
        s=self.s;prior=getattr(engine,'_prior_target_rows',None);source=getattr(s.proposals,'echo_source',None)
        if prior is None or source is None:return
        logits,cu=prior
        if source.numel()<len(slots) or cu.numel()!=len(slots):return
        self.epoch=(self.epoch+1)%self.h
        B=len(slots);N=B*self.d;T=triton.cdiv(self.v,256);K=self.k;S=self.v;v=s.proposals.inverse_vocab.numel()
        pt=torch.empty((N,T,K),device=slots.device,dtype=torch.int32);qt=torch.empty_like(pt)
        ms=torch.empty((N,T,2),device=slots.device,dtype=torch.float32)
        _scan[(N,T)](logits,s.proposals.vocab_ids,s.proposals.short_order,self.base,cu,source,pt,qt,ms,
                    v,S,self.d,self.c,T,K,256)
        _join[(N,)](logits,s.model.draft_vocab_ids,s.proposals.inverse_vocab,self.base,self.last,cu,meta.query_start_loc,source,tokens,pos,ix,slots,pt,qt,ms,
                    self.ids,self.pq,self.rep,self.tok,self.pos,self.valid,self.comm,self.cursor,self.epoch,
                    v,S,self.d,self.c,self.h,T,K,triton.next_power_of_2(T*K),triton.next_power_of_2(T),num_warps=4)
    def prepare(self,slots):
        d=self.d;M=self.h*d;N=M*self.k*2
        b=len(slots);K=self.k*2
        ids=self.ids.new_empty((b,M,K));pq=self.pq.new_empty((b,M,K,2));rep=self.rep.new_empty((b,M,64))
        tok=self.tok.new_empty((b,M));pos=self.pos.new_empty((b,M));v=self.valid.new_empty((b,M));cf=self.comm.new_empty((b,M))
        _unpack[(b,M)](slots,self.cursor,self.ids,self.pq,self.rep,self.tok,self.pos,self.valid,self.comm,
                       ids,pq,rep,tok,pos,v,cf,d,self.h,K)
        code=self.pos.new_empty((b,N))
        _order_echo[(b,)](ids,code,N,triton.next_power_of_2(N),num_warps=4)
        bias=torch.zeros((len(slots),self.v),device=slots.device,dtype=torch.float16)
        return ids,pq,rep,tok,pos,v,cf,code,bias
    def calibrate(self,mem,state,cur,anchor,j,noise,local,out):
        s=self.s;m=s.student.echo;B=len(state);M=self.d*self.h;K=self.k*2
        ids,pq,old,tok,pos,valid,comm,code,bias=mem
        key=self.last[j,:B];base=self.base[j,:B]
        if not hasattr(self,'_network'):
            wa=m.a.weight.new_zeros((32,32));wa[:28,:22].copy_(m.a.weight)
            wc=m.c.weight.new_zeros((16,32));wc[:9,:28].copy_(m.c.weight)
            ba=m.a.bias.new_zeros(32);ba[:28].copy_(m.a.bias)
            bc=m.c.bias.new_zeros(16);bc[:9].copy_(m.c.bias)
            self._network=wa,ba,wc,bc
        coef=state.new_empty((B,M,9))
        _features[(B,M)](state,key,old,tok,pos,valid,comm,ids,pq,base,self.best[j],cur,anchor,coef,
                         *self._network,state.shape[-1],self.v,M,self.d,j,K,num_warps=4)
        _adjust[(B,)](code,pq,valid,coef,base,bias,self.v,M,K,M*K,triton.next_power_of_2(M),triton.next_power_of_2(M*K),num_warps=8)
        from .tile_proposal import echo_draw
        echo_draw(base,bias,s.proposals.probs[j],noise,local,out,s.model.draft_vocab_ids,out.stride(0),j)
