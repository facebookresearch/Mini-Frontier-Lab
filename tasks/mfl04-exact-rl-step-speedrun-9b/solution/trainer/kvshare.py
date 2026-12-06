"""On shared trees each non-final attention query belongs to its input owner.
Send only the (already rotated) keys and values needed by the other queries.
Keep those received rows for replay, then send their individual adjoints back.
"""
import torch
import flat_bank
import points

def use(mod,sb):
    return sb.halo is not None and not mod.final and mod.layer_type!='linear_attention'

def forward(c,mod,x,pe,sb,attention,replay):
    import mixers
    from branch import Tape
    m=mod.self_attn;halo=sb.halo;n=len(x);d=m.head_dim
    h=m.o_proj.in_features//d;khead=h//m.num_key_value_groups
    w=m.qgkv.weight
    part=2*h*d
    sc=c.sc[:n];pos=tuple(t[:n] for t in pe)
    # Computing both kinds of projection at once gives contiguous owner rows for their gradients.
    raw=torch.mm(x,w.T,out_dtype=torch.float32)
    km=points.rope(raw,m.k_norm.weight,pos,khead,part,d,m.k_norm.eps,sc)
    vm=points.value(raw[:,part+khead*d:],sc)
    if replay:
        ghosts=sb.ghost_kv.pop(mod.layer_idx)
    else:
        ghosts=x.new_empty(halo.local-n,2*khead*d)
        send=torch.cat((km.view(n,-1),vm),dim=1)
        job=halo.fetch(send,ghosts)
    q=points.rope(raw,m.q_norm.weight,pos,h,0,2*d,m.q_norm.eps,sc)
    if not replay:
        job.wait()
        if mixers.CUR.save_ghost:
            if not hasattr(sb,'ghost_kv'):sb.ghost_kv={}
            sb.ghost_kv[mod.layer_idx]=ghosts
    k,v=ghosts.split(khead*d,1)
    k=torch.cat([km,k.reshape(-1,khead,d)],0)
    v=torch.cat([vm,v],0).view(-1,khead,d)
    ac=Tape()
    o=attention.forward(ac,q,k,v,sb.owned_attn,m.scaling,('attn',mod.layer_idx))
    if replay:
        c.kv_own=True
        c.p,c.o,c.att,c.d,c.h,c.hk,c.pe=raw,o,ac,d,h,khead,pos
        return c
    post=points.gated(raw,o,sc)[0]
    return torch.mm(post,m.o_proj.weight.T,out_dtype=torch.float32)

def backward(m,c,g,att,add):
    p,o,ac,h,hk,d,pos,halo=c.p,c.o,c.att,c.h,c.hk,c.d,c.pe,c.halo
    n=halo.n;sc=c.sc[:n]
    gy=g.bfloat16();gp=torch.mm(gy,m.o_proj.weight,out_dtype=torch.float32)
    dp=p.new_empty(p.shape,dtype=torch.bfloat16)
    post,do=points.gated(p,o,sc,gp,dp)
    flat_bank.matgrad(m.o_proj.weight,gy.T,post)
    del gy,gp,post
    dq,dk,dv,*_=att.backward(ac,do)
    # The sparse kernel produced bf16 partials after fp32 accumulation. Combine the partials in fp32.
    tail=torch.cat((dk[n:].reshape(halo.local-n,hk*d),dv[n:].reshape(halo.local-n,hk*d)),1)
    inc=tail.new_empty(len(halo.send),tail.shape[1])
    import torch.distributed as dist
    job=dist.all_to_all_single(inc,tail,halo.sc,halo.rc,async_op=True)
    add(m.q_norm.weight,points.rope(p,m.q_norm.weight,pos,h,0,2*d,m.q_norm.eps,sc,(dq,dp)))
    grads=torch.cat((dk[:n].reshape(n,hk*d),dv[:n].reshape(n,hk*d)),1).float()
    job.wait()
    grads.index_add_(0,halo.send,inc.float())
    kg,vg=grads.split(hk*d,dim=1)
    add(m.k_norm.weight,points.rope(p,m.k_norm.weight,pos,hk,2*h*d,d,m.k_norm.eps,sc,(kg.contiguous().view(n,hk,d),dp)))
    points.value(vg,sc,dp[:,(2*h+hk)*d:])
    w=m.qgkv.weight
    flat_bank.matgrad(w,dp.T,c.x)
    return torch.mm(dp,w,out_dtype=torch.float32)
