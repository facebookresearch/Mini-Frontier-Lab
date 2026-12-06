"""Assemble pre-scaled residual offsets without importing any data-generation or training controller."""
def assemble(c,name,terms,path,read_spec,write_spec,gains=None,renorm=None):
    import torch
    vv=[];means=None
    for spec,w in terms:
        s=read_spec(c,spec);d=torch.load(s['file'],weights_only=False)
        vv.append(({l:v*s['scale'] for l,v in d['vecs'].items()},w))
        if means is None:means=d['mean_norm']
    vs={l:sum(w*v[l] for v,w in vv) for l in [8,16,24]}
    if renorm:
        ref=read_spec(c,renorm);u=torch.load(ref['file'],weights_only=False)['vecs']
        for l in vs:vs[l]=vs[l]*((u[l].norm()*ref['scale'])/vs[l].norm().clamp_min(1e-9))
    if gains:
        for l,g in zip([8,16,24],gains):vs[l]=vs[l]*g
    torch.save(dict(vecs=vs,mean_norm=means,args=dict(terms=terms,gains=gains,renorm=renorm)),path)
    write_spec(c,name,path)
