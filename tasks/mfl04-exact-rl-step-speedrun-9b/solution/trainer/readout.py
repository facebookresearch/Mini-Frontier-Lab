"""The last attention layer only needs queries, output projections and MLPs for prediction sources.
All prefix keys and values still participate in attention and in its gradient.
"""
import torch
import flat_bank
import normcp
import points


def forward(c, mod, x, pe, sb, attention, replay):
    m=mod.self_attn; idx=sb.readout if mod.final else sb.owned
    d=m.head_dim; h=m.o_proj.in_features//d; hk=h//m.num_key_value_groups
    qw,kw=m.qgkv.weight.split((2*h*d,2*hk*d))
    qx=x.index_select(0,idx) if mod.final else x[:len(idx)]
    pq=torch.mm(qx,qw.T,out_dtype=torch.float32)
    normcp.finish(c.halo)
    pk=torch.mm(x,kw.T,out_dtype=torch.float32)
    c.qsc=c.sc.index_select(0,idx) if mod.final else c.sc[:len(idx)]
    qp=tuple(z.index_select(0,idx) if mod.final else z[:len(idx)] for z in pe)
    q=points.rope(pq,m.q_norm.weight,qp,h,0,2*d,m.q_norm.eps,c.qsc)
    k=points.rope(pk,m.k_norm.weight,pe,hk,0,d,m.k_norm.eps,c.sc)
    v=points.value(pk[:,hk*d:],c.sc).view(-1,hk,d)
    from branch import Tape
    ac=Tape()
    o=attention.forward(ac,q,k,v,sb.last_attn if mod.final else sb.owned_attn,m.scaling,('attn',mod.layer_idx))
    if replay:
        c.p,c.o,c.att=pq,o,ac
        c.last=(idx,d,h,hk,pq,pk,qp,pe,qx,mod.final)
        return c
    return torch.mm(points.gated(pq,o,c.qsc)[0],m.o_proj.weight.T,out_dtype=torch.float32)


def backward(m,c,g,attention,add):
    idx,d,h,hk,pq,pk,qp,pe,qx,final=c.last
    gy=g.to(torch.bfloat16)
    dpq=pq.new_empty(pq.shape,dtype=gy.dtype)
    dpk=pk.new_empty(pk.shape,dtype=gy.dtype)
    gp=torch.mm(gy,m.o_proj.weight,out_dtype=torch.float32)
    post,do=points.gated(pq,c.o,c.qsc,gp,dpq)
    flat_bank.matgrad(m.o_proj.weight,gy.T,post)
    dq,dk,dv,*_=attention.backward(c.att,do)
    add(m.q_norm.weight,points.rope(pq,m.q_norm.weight,qp,h,0,2*d,m.q_norm.eps,c.qsc,(dq,dpq)))
    add(m.k_norm.weight,points.rope(pk,m.k_norm.weight,pe,hk,0,d,m.k_norm.eps,c.sc,(dk,dpk)))
    points.value(dv.reshape(len(pk),-1),c.sc,dpk[:,hk*d:])
    w=m.qgkv.weight
    split=dpq.shape[1]
    dx=torch.mm(dpk,w[split:],out_dtype=torch.float32)
    if final:dx.index_add_(0,idx,torch.mm(dpq,w[:split],out_dtype=torch.float32))
    else:torch.addmm(dx[:len(idx)],dpq,w[:split],out_dtype=torch.float32,out=dx[:len(idx)])
    job=c.halo.start_reduce(dx) if c.halo is not None else None
    dw=flat_bank.target(w)
    torch.mm(dpq.T,qx,out_dtype=torch.float32,out=dw[:split]);torch.mm(dpk.T,c.x,out_dtype=torch.float32,out=dw[split:])
    add(w,dw)
    return c.halo.finish_reduce(dx,job) if job is not None else dx
