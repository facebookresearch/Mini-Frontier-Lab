"""A decoder layer's checkpoint parameters in one flat FSDP parameter.

The optimizer is elementwise; the views keep the checkpoint shapes, including
the interleaved gate/up rows. On the backward pass each view has its own
non-overlapping destination in the flat gradient.
"""
import torch
from torch import nn
from dataclasses import dataclass

@dataclass(frozen=True)
class Field:
    begin:int
    end:int
    shape:tuple
    rows:object
    def get(self,flat):
        a=flat[self.begin:self.end].view(self.shape)
        return a if self.rows is None else a[self.rows]

def pack(layers,joined):
    views={}
    for i,layer in enumerate(layers):
        prefix=f'model.language_model.layers.{i}.'
        key=prefix+'bank'
        aliases={}
        for nm,(target,rows) in joined.items():
            if target.startswith(prefix):aliases.setdefault(target[len(prefix):],[]).append((nm,rows))
        specs=[];parts=[];base=0
        # Keep the dense matrix views aligned. The other fields live at the end.
        for nm,p in sorted(list(layer.named_parameters()),key=lambda t:(-t[1].numel(),t[0])):
            par,_,attr=nm.rpartition('.');mod=layer.get_submodule(par)
            shape=tuple(p.shape);end=base+p.numel();parts.append(p.detach().reshape(-1))
            specs.append((mod,attr,base,end,shape))
            for name,rows in aliases.get(nm,[(prefix+nm,None)]):
                views[name]=(key,Field(base,end,shape,rows))
            base=end;delattr(mod,attr)
        layer.bank=nn.Parameter(torch.cat(parts))
        layer._bank_fields=specs
    return views

def bind(layer,grad):
    p=layer.bank
    wg=torch.empty_like(p,dtype=torch.float32) if grad else None
    if grad:
        layer._bank_fp.unsharded_accumulated_grad=wg
        layer._bank_rs.pending=wg
    for mod,attr,s,e,shape in layer._bank_fields:
        # There is no independent autograd leaf for a view. The decoder has its
        # own backward and writes each complete derivative exactly once.
        value=p.detach()[s:e].view(shape)
        if grad:value._dest=wg[s:e].view(shape)
        setattr(mod,attr,value)
def release(layer):
    for mod,attr,*_ in layer._bank_fields:delattr(mod,attr)

def add(p,g):
    if p._dest.data_ptr()!=g.data_ptr():p._dest.copy_(g)
def matgrad(p,a,b):
    torch.mm(a,b,out=p._dest,out_dtype=torch.float32)
def target(p):
    return p._dest
