"""Assign repeated prefix nodes to one of their consumers within a round.
A rank's local DeltaNet chains still follow complete root paths; the heavy projections and the MLP
run on owned nodes. Only activations needed by peers and their adjoints cross NVLink.
"""
import numpy as np
import torch
import torch.distributed as dist
from trie import sub_lcp


def _indices(bins,length,lcp):
    full=np.sort(np.concatenate(bins))
    nc=len(full)
    rowrank=np.empty(len(lcp),np.int32)
    substart=np.empty(len(lcp),np.int32)
    for r,b in enumerate(bins):
        rowrank[b]=r
        substart[b]=sub_lcp(lcp,b)
    same=sub_lcp(lcp,full)
    pieces=[[] for _ in bins];stack=[];base=0
    depth=[]
    for idx,low in zip(full,same):
        hi=length[idx]
        while stack and stack[-1][0]>=low:stack.pop()
        if stack and stack[-1][1]>low:
            l,_,s=stack[-1];stack[-1]=(l,low,s)
        if hi>low:
            stack.append((low,hi,base))
            depth.append(np.arange(low,hi,dtype=np.int32));base+=hi-low
        left=substart[idx]
        take=[]
        for l,h,s in reversed(stack):
            if h<=left:break
            a=max(l,left)
            take.append(np.arange(s+a-l,s+h-l,dtype=np.int32))
            if l<=left:break
        pieces[rowrank[idx]].extend(reversed(take))
    return [np.concatenate(p) for p in pieces],np.concatenate(depth)


def plan(bins,length,lcp,world,rank,dummy_n):
    if not bins or world<=1:return None
    nodes,d=_indices(bins,length,lcp)
    ng=len(d)
    for r in range(len(nodes),world):
        nodes.append(np.arange(ng,ng+dummy_n,dtype=np.int32));ng+=dummy_n
    if ng>len(d):d=np.r_[d,np.zeros(ng-len(d),np.int32)]
    mask=np.zeros(ng,np.int32)
    for r,ids in enumerate(nodes):mask[ids]|=1<<r
    shared=(mask&(mask-1)!=0)&(d>0)
    if not np.any(shared):return None
    cost=1.+1.5e-5*d
    # Leave the very first node on every consumer: even identical single-token contexts have a local state.
    owner=np.full(ng,-1,np.int16)
    load=np.array([cost[ids[~shared[ids]]].sum()+.15*len(ids) for ids in nodes])
    cuts=np.r_[0,np.flatnonzero(mask[1:]!=mask[:-1])+1,ng]
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        m=mask[lo]
        if m&(m-1)==0:continue
        choices=[r for r in range(world) if (1<<r)&m]
        for s in range(lo,hi,256):
            e=min(s+256,hi);z=shared[s:e]
            r=choices[np.argmin(load[choices])]
            owner[s:e][z]=r
            load[r]+=cost[s:e][z].sum()
    keep=[(owner[g]<0)|(owner[g]==r) for r,g in enumerate(nodes)]
    ids=nodes[rank]
    ownpos=np.flatnonzero(keep[rank])
    lookup=np.empty(ng,np.int32)
    lookup[ids[ownpos]]=np.arange(len(ownpos),dtype=np.int32)
    send=[lookup[g[(owner[g]==rank)&~kk]] for g,kk in zip(nodes,keep)]
    recv=[np.flatnonzero((owner[ids]==r)&~keep[rank]) for r in range(world)]
    return ownpos,send,recv


class Halo:
    """Owned rows are the beginning of the dense buffer. Receive directly into the tail."""
    def __init__(self,info,n,dev):
        own,send,recv=info
        self.local=n;self.n=len(own)
        self.send=torch.as_tensor(np.concatenate(send),device=dev,dtype=torch.long)
        self.sc=list(map(len,send));self.rc=list(map(len,recv))
    def fetch(self,own,tail):
        buf=own.index_select(0,self.send)
        return dist.all_to_all_single(tail,buf,self.rc,self.sc,async_op=True)
    def start_reduce(self,g):
        incoming=g.new_empty(len(self.send),g.shape[1])
        job=dist.all_to_all_single(incoming,g[self.n:],self.sc,self.rc,async_op=True)
        return job,incoming

    def finish_reduce(self,g,pair):
        job,incoming=pair;job.wait()
        return g[:self.n].index_add_(0,self.send,incoming)

    def reduce(self,g):
        return self.finish_reduce(g,self.start_reduce(g))


class Expand(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,halo):
        ctx.halo=halo
        y=x.new_empty(halo.local,x.shape[1])
        w=halo.fetch(x,y[halo.n:])
        y[:halo.n].copy_(x)
        w.wait()
        return y
    @staticmethod
    def backward(ctx,g):
        return ctx.halo.reduce(g.contiguous()),None
