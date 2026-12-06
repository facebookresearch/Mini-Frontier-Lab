# SPDX-License-Identifier: Apache-2.0
"""Parallel sampling for the private proposal. Each tile receives an integer
budget. Within a tile, consecutive CDF differences partition that budget.
The law presented to the verifier is exactly the law of the single 24-bit draw."""
import torch
from vllm.triton_utils import tl,triton
@triton.jit
def _score(Head,Native,Gain,Temp,Scales,r,i,V:tl.constexpr,S:tl.constexpr,d:tl.constexpr,CAL:tl.constexpr):
 x=tl.load(Head+r*S+i).to(tl.float32)
 if d==0:x=x*tl.load(Gain).to(tl.float32)+tl.load(Native+r*V+i).to(tl.float32)*tl.load(Temp).to(tl.float32)
 if CAL:x*=tl.load(Scales+d).to(tl.float32)
 return x
@triton.jit
def _summ(Head,Native,Gain,Temp,Scales,Prior,Bg,Part,V:tl.constexpr,S:tl.constexpr,d:tl.constexpr,BANK:tl.constexpr,CAL:tl.constexpr,BL:tl.constexpr):
 r=tl.program_id(0);tile=tl.program_id(1);i=tile*BL+tl.arange(0,BL)
 x=_score(Head,Native,Gain,Temp,Scales,r,i,V,S,d,CAL)
 mx=tl.max(x,0);sm=tl.sum(tl.exp(x-mx),0)
 at=(r*(V//BL)+tile)*4
 tl.store(Part+at,mx);tl.store(Part+at+1,sm)
 if BANK:
  po=tl.load(Bg+2*r+1);pz=tl.sum(tl.load(Prior+r*V+i).to(tl.float32)*tl.exp(po*(x-mx)),0);tl.store(Part+at+2,pz)
@triton.jit
def _combine(Head,Emb,Cand,Alive,Lens,Dist,Stats,Gbias,Dbias,Part,Bg,Row,Pi,Bin,
             V:tl.constexpr,S:tl.constexpr,d:tl.constexpr,BANK:tl.constexpr,BL:tl.constexpr):
 r=tl.program_id(0);y=tl.arange(0,8);k=tl.arange(0,128);tok=tl.load(Cand+r*8+y)
 live=tl.load(Alive+r*8+y);valid=live&(tok<V)
 q=tl.load(Head+r*S+V+k,k<96,0.).to(tl.float32);q*=tl.rsqrt(tl.sum(q*q,0)/96.+1.e-6)
 e=tl.load(Emb+tok[:,None]*96+k[None,:],k[None,:]<96,0.).to(tl.float32)
 ln=tl.load(Lens+r*8+y)+d;ld=tl.load(Dist+r*8+y)
 a=tl.sum(e*q[None,:],1)*(96**-.5)+ln*tl.load(Stats).to(tl.float32)+ld*tl.load(Stats+1).to(tl.float32)
 a=tl.where(valid,a,-1.e6);v=tl.where(valid,tl.exp(a-tl.max(a,0)),0.)
 gt=tl.load(Head+r*S+V+96).to(tl.float32)+tl.load(Gbias).to(tl.float32)+tl.load(Dbias+d).to(tl.float32)
 g=tl.where(tl.sum(valid.to(tl.int32),0)>0,tl.sigmoid(gt+tl.max(tl.where(valid,ln,0.),0)*tl.load(Stats+2)+tl.min(tl.where(valid,ld,16.),0)*tl.load(Stats+3)),0.)
 ptr=v*(g/tl.maximum(tl.sum(v,0),1.e-20))
 t=tl.arange(0,V//BL);at=(r*(V//BL)+t)*4;x=tl.load(Part+at);mm=tl.max(x,0)
 norm=tl.load(Part+at+1)*tl.exp(x-mm);s0=(1.-g)/tl.sum(norm,0)
 add=tl.sum(tl.where((tok[:,None]//BL==t[None,:])&valid[:,None],ptr[:,None],0.),0)
 mass=norm*s0+add
 fac=1.;s1=0.;po=0.
 if BANK:
  rho=tl.load(Bg+2*r);po=tl.load(Bg+2*r+1);fac=1.-rho
  side=tl.load(Part+at+2)*tl.exp(po*(x-mm));sz=tl.sum(side,0)
  rho=tl.where(sz>0.,rho,0.);fac=1.-rho;s1=rho/tl.maximum(sz,1.e-30);mass=fac*mass+s1*side
 mass=tl.where((mass>=0.)&(mass<3.4e38),mass,0.)
 pfx=tl.cumsum(mass.to(tl.float64),0);z=tl.max(pfx,0)
 end=tl.minimum(16777216.,tl.floor(pfx*(16777216./tl.maximum(z,1.e-300))+.5)).to(tl.int32)
 end=tl.where(z>0.,end,16777216)
 end=tl.where(t==V//BL-1,16777216,end);tl.store(Bin+r*(V//BL)+t,end)
 tl.store(Pi+r*8+y,ptr*fac);tl.store(Row+r*4,mm);tl.store(Row+r*4+1,s0*fac);tl.store(Row+r*4+2,s1);tl.store(Row+r*4+3,po)
@triton.jit
def _round(weights,lo,hi,i,BL:tl.constexpr):
 weights=tl.where((weights>=0.)&(weights<3.4e38),weights,0.)
 pfx=tl.cumsum(weights.to(tl.float64),0);s=tl.max(pfx,0);n=hi-lo
 high=tl.minimum(n.to(tl.float64),tl.floor(pfx*(n.to(tl.float64)/tl.maximum(1.e-300,s))+.5)).to(tl.int32)
 high=tl.where(i%BL==BL-1,n,high)
 low=tl.where(i%BL>0,tl.gather(high,tl.maximum(i%BL-1,0),0),0)
 return high,low
@triton.jit
def _drawtiles(Head,Native,Gain,Temp,Scales,Prior,Row,Pi,Cand,Bin,Q,Noise,Local,Out,Ids,Base,Top,
 V:tl.constexpr,S:tl.constexpr,d:tl.constexpr,D:tl.constexpr,BANK:tl.constexpr,CAL:tl.constexpr,ECHO:tl.constexpr,BL:tl.constexpr):
 r=tl.program_id(0);t=tl.program_id(1);i=t*BL+tl.arange(0,BL)
 x=_score(Head,Native,Gain,Temp,Scales,r,i,V,S,d,CAL)-tl.load(Row+r*4)
 p=tl.exp(x)*tl.load(Row+r*4+1)
 for k in tl.static_range(8):
  c=tl.load(Cand+r*8+k);p+=tl.where(i==c,tl.load(Pi+r*8+k),0.)
 if BANK:p+=tl.load(Row+r*4+2)*tl.load(Prior+r*V+i).to(tl.float32)*tl.exp(x*tl.load(Row+r*4+3))
 if ECHO:
  p=tl.where((p>=0.)&(p<3.4e38),tl.minimum(p,1.),0.)
  tl.store(Base+r*V+i,p)
  # FP16 is also the format of the uncorrected echo memory.
  pw=p.to(tl.float16).to(tl.uint16,bitcast=True).to(tl.uint32)
  tl.store(Top+r*(V//BL)+t,tl.max((pw<<16)|(65535-i.to(tl.uint32)),0))
 else:
  hol=tl.load(Bin+r*(V//BL)+t-1,t>0,0);hi=tl.load(Bin+r*(V//BL)+t)
  a,b=_round(p,hol,hi,i,BL);tl.store(Q+r*V+i,(a-b).to(tl.float32)*(1./16777216.))
  u=tl.load(Noise+r)-hol
  if (u>=0)&(u<hi-hol):
   local=t*BL+tl.sum((a<=u).to(tl.int32),0)
   tl.store(Local+r,local);tl.store(Out+r*D+d,tl.load(Ids+local))
@triton.jit
def _best(Top,Best,T:tl.constexpr):
 r=tl.program_id(0);t=tl.arange(0,T);k=tl.max(tl.load(Top+r*T+t).to(tl.uint32),0);tl.store(Best+r,65535-(k&65535))
def pick(head,native,m,emd,can,alive,lens,dist,noise,Q,local,out,ids,d,D,prior,bg,echo=None):
 B=head.shape[0];V=Q.shape[1];BL=256;assert V==16384
 T=V//BL;tmp=head.new_empty((B,T,4),dtype=torch.float32);pi=tmp.new_empty((B,8));row=tmp.new_empty((B,4));bins=tmp.new_empty((B,T),dtype=torch.int32)
 bank=m.bank is not None;cal=m.proposal_scale is not None;sc=m.proposal_scale if cal else m.first_gain
 _summ[(B,T)](head,native,m.first_gain,m.first_temp,sc,prior,bg,tmp,V,head.stride(0),d,bank,cal,BL,num_warps=4)
 _combine[(B,)](head,emd,can,alive,lens,dist,m.ptr_stats,m.ptr_gate.bias,m.ptr_depth,tmp,bg,row,pi,bins,V,head.stride(0),d,bank,BL,num_warps=4)
 top=bins if echo is not None else None
 _drawtiles[(B,T)](head,native,m.first_gain,m.first_temp,sc,prior,row,pi,can,bins,Q,noise,local,out,ids,
                   echo.base[d] if echo is not None else None,top,V,head.stride(0),d,D,bank,cal,echo is not None,BL,num_warps=4)
 if echo is not None:_best[(B,)](top,echo.best[d],T)
@triton.jit
def _delta_tile(Base,Bias,Pos,Mass,V:tl.constexpr,BL:tl.constexpr):
 r=tl.program_id(0);t=tl.program_id(1);i=t*BL+tl.arange(0,BL);idx=r*V+i
 w=tl.load(Base+idx).to(tl.float32)*tl.exp(tl.load(Bias+idx).to(tl.float32))
 # Store a local FP64 prefix: exactly the law used by the later quantizer.
 w=tl.where((w>=0.)&(w<3.4e38),w,0.)
 p=tl.cumsum(w.to(tl.float64),0);tl.store(Pos+idx,p)
 tl.store(Mass+r*(V//BL)+t,tl.max(p,0))
@triton.jit
def _delta_bin(Mass,Bin,T:tl.constexpr):
 r=tl.program_id(0);i=tl.arange(0,T);p=tl.cumsum(tl.load(Mass+r*T+i).to(tl.float64),0)
 z=tl.max(p,0)
 h=tl.minimum(16777216.,tl.floor(p*(16777216./tl.maximum(z,1.e-300))+.5)).to(tl.int32)
 h=tl.where(z>0.,h,16777216)
 tl.store(Bin+r*T+i,tl.where(i==T-1,16777216,h))
@triton.jit
def _delta_draw(Pos,Bin,Q,U,Local,Out,Ids,V:tl.constexpr,D:tl.constexpr,d:tl.constexpr,BL:tl.constexpr):
 r=tl.program_id(0);t=tl.program_id(1);i=tl.arange(0,BL);pre=tl.load(Pos+(r*(V//BL)+t)*BL+i)
 left=tl.load(Bin+r*(V//BL)+t-1,t>0,0);right=tl.load(Bin+r*(V//BL)+t);n=right-left
 e=tl.minimum(n.to(tl.float64),tl.floor(pre*(n.to(tl.float64)/tl.maximum(tl.max(pre,0),1.e-300))+.5)).to(tl.int32)
 e=tl.where(i==BL-1,n,e);b=tl.where(i>0,tl.gather(e,tl.maximum(i-1,0),0),0)
 tl.store(Q+(r*(V//BL)+t)*BL+i,(e-b).to(tl.float32)*(1./16777216.))
 u=tl.load(U+r)-left
 if (u>=0)&(u<n):
  word=t*BL+tl.sum((e<=u).to(tl.int32),0);tl.store(Local+r,word);tl.store(Out+r*D+d,tl.load(Ids+word))
def echo_draw(base,bias,Q,u,local,out,ids,D,d):
 B,V=base.shape;BL=256;T=V//BL;pos=base.new_empty((B,V),dtype=torch.float64);mass=pos.new_empty((B,T));bins=mass.new_empty((B,T),dtype=torch.int32)
 _delta_tile[(B,T)](base,bias,pos,mass,V,BL)
 _delta_bin[(B,)](mass,bins,T)
 _delta_draw[(B,T)](pos,bins,Q,u,local,out,ids,V,D,d,BL)
