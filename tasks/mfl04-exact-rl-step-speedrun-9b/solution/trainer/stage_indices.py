"""Construct the next round's trie on CPU while the GPU works. Transfer its
small index tensors together, on the stream that will consume the plan."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

def host_plan(plan):
    seen={};ts=[];at=0
    def walk(o,write):
        nonlocal at
        k=id(o)
        if isinstance(o,torch.Tensor):
            if not write and k not in seen:
                at=(at+15)//16*16
                seen[k]=(at,o.numel()*o.element_size());ts.append(o);at+=seen[k][1]
            return mapped[k] if write else None
        if isinstance(o,(list,tuple)):
            vals=[walk(t,write) for t in o]
            if not write:return
            if hasattr(o,'_fields'):return type(o)(*vals)
            return type(o)(vals)
        if isinstance(o,dict):
            if write:return {i:walk(t,True) for i,t in o.items()}
            for t in o.values():walk(t,False)
        elif hasattr(o,'__dict__'):
            if write and k in objects:return o
            if write:objects.add(k)
            for key,v in vars(o).items():
                v=walk(v,write)
                if write:setattr(o,key,v)
            return o
        return o
    walk(plan,False)
    host=torch.empty(at,dtype=torch.uint8,pin_memory=True)
    buf=host.numpy()
    for t in ts:
        off,size=seen[id(t)]
        if size:buf[off:off+size]=t.contiguous().numpy().reshape(-1).view(np.uint8)
    def move(dev):
        nonlocal mapped,objects
        gpu=host.to(dev,non_blocking=True)
        mapped={};objects=set()
        for t in ts:
            off,size=seen[id(t)];mapped[id(t)]=gpu[off:off+size].view(t.dtype).view(t.shape)
        result=walk(plan,True)
        # The recursive visitor can outlive this call until cyclic garbage
        # collection. Only the returned plan should own the device storage.
        mapped.clear();objects.clear();ts.clear()
        return result
    mapped=None;objects=None
    return move

def device_plan(packed,dev):
    return packed(dev)

def prepare(pool,builder,rounds,tokens):
    device=torch.cuda.current_device()
    def work(r):
        torch.cuda.set_device(device)
        rows,idx,lcp,counts,info=r
        import ownership
        owners=ownership.plan(*info) if info is not None else None
        return host_plan(builder(rows,lcp,tokens,'cpu',dummy=not idx,info=owners))
    return [pool.submit(work,r) for r in rounds]
