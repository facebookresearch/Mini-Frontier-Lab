"""Manual decoder token-mixer derivatives. In replay the branch output is already checkpointed, so
there is no output-projection GEMM; the gradient and regenerated gate input suffice to differentiate it.
"""
import torch
import flat_bank
from torch.nn.functional import softplus
import split_gdn
import points
import readout
import kvshare
from chunk_delta import ChunkDelta


class Tape:
    def save_for_backward(self,*xs): self.saved_tensors=xs


def fwd(mod,x,pe,sb,attention,replay,sc):
    c=Tape()
    c.x=x;c.sc=sc;c.halo=None if mod.final else sb.halo
    c.idx=sb.readout if mod.final else sb.owned
    if kvshare.use(mod,sb):return kvshare.forward(c,mod,x,pe,sb,attention,replay)
    if split_gdn.use(mod,sb):return split_gdn.forward(c,mod,x,sb,sc,replay)
    if c.idx is not None and mod.layer_type!='linear_attention':return readout.forward(c,mod,x,pe,sb,attention,replay)
    if mod.layer_type=='linear_attention':
        m=mod.linear_attn
        if mod.layer_idx==0:
            # The first norm sees just the embedding. Equal token ids have exactly the same operands.
            c.first,c.tok_index=sb.first,sb.tok_index
            c.ux=x.index_select(0,sb.first)
            p=torch.mm(c.ux,m.mixed.weight.T,out_dtype=torch.float32).index_select(0,sb.tok_index)
        else:p=torch.mm(x,m.mixed.weight.T,out_dtype=torch.float32)
        C=2*m.key_dim+m.value_dim
        h=m.num_v_heads
        b,a=(p[:,C:C+2*h]*sc[:,None]).chunk(2,1)
        beta=b.sigmoid()
        gain=-m.A_log.float().exp()
        aa=a+m.dt_bias
        g=gain*softplus(aa)
        delta=Tape()
        gate=None if replay else (p,C+2*h,m.norm.weight,m.norm.eps,len(c.idx) if c.idx is not None else len(p))
        o=ChunkDelta.forward(delta,p[:,:C],m.conv1d.weight,g,beta,sb.conv,sb.gdn,h//m.num_k_heads,sc,gate)
        if replay:
            c.p,c.o,c.delta,c.C,c.beta,c.g,c.gain,c.aa=p,o,delta,C,beta,g,gain,aa
            return c
        post=o
        return torch.mm(post,m.out_proj.weight.T,out_dtype=torch.float32)
    m=mod.self_attn
    p=torch.mm(x,m.qgkv.weight.T,out_dtype=torch.float32)
    d=m.head_dim;h=m.o_proj.in_features//d;hk=h//m.num_key_value_groups
    q=points.rope(p,m.q_norm.weight,pe,h,0,2*d,m.q_norm.eps,sc)
    k=points.rope(p,m.k_norm.weight,pe,hk,2*d*h,d,m.k_norm.eps,sc)
    v=points.value(p[:,(2*h+hk)*d:],sc).view(-1,hk,d)
    ac=Tape()
    o=attention.forward(ac,q,k,v,sb.attn,m.scaling,('attn',mod.layer_idx))
    if replay:
        c.p,c.o,c.att,c.d,c.h,c.hk,c.pe=p,o,ac,d,h,hk,pe
        return c
    post=points.gated(p,o,sc)[0]
    return torch.mm(post,m.o_proj.weight.T,out_dtype=torch.float32)


def backward(mod,c,g,attention,add):
    if hasattr(c,"kv_own"):return kvshare.backward(mod.self_attn,c,g,attention,add)
    if hasattr(c,"separate"):return split_gdn.backward(mod,c,g,add)
    if hasattr(c,"last"):return readout.backward(mod.self_attn,c,g,attention,add)
    x,p,o=c.x,c.p,c.o
    gy=g.to(torch.bfloat16)
    dp=torch.empty(p.shape,device=p.device,dtype=torch.bfloat16)
    if mod.layer_type=='linear_attention':
        m=mod.linear_attn
        gp=torch.mm(gy,m.out_proj.weight,out_dtype=torch.float32)
        h=m.num_v_heads
        if c.idx is not None:dp[len(c.idx):,c.C+2*h:].zero_()
        post,do,dw=points.gn(p,o,m.norm.weight,c.C+2*h,m.norm.eps,c.sc,gp,dp,c.idx)
        flat_bank.matgrad(m.out_proj.weight,gy.T,post);add(m.norm.weight,dw)
        del gp,post,o,gy
        c.delta.dest=dp[:,:c.C]
        dq,dw,dg,db,*_=ChunkDelta.backward(c.delta,do)
        delta=dg*c.gain*c.aa.sigmoid()
        dp[:,c.C:c.C+h]=db*c.beta*(1.-c.beta)*c.sc[:,None]
        dp[:,c.C+h:c.C+2*h]=delta*c.sc[:,None]
        add(m.conv1d.weight,dw);add(m.dt_bias,delta.sum(0));add(m.A_log,(dg*c.g).sum(0))
        w=m.mixed.weight
    else:
        m=mod.self_attn
        gp=torch.mm(gy,m.o_proj.weight,out_dtype=torch.float32)
        post,do=points.gated(p,o,c.sc,gp,dp)
        flat_bank.matgrad(m.o_proj.weight,gy.T,post)
        del o,post,gy,gp
        dq,dk,dv,*_=attention.backward(c.att,do)
        d,h,hk=c.d,c.h,c.hk
        add(m.q_norm.weight,points.rope(p,m.q_norm.weight,c.pe,h,0,2*d,m.q_norm.eps,c.sc,(dq,dp)))
        add(m.k_norm.weight,points.rope(p,m.k_norm.weight,c.pe,hk,2*h*d,d,m.k_norm.eps,c.sc,(dk,dp)))
        points.value(dv.reshape(len(p),-1),c.sc,dp[:,(2*h+hk)*d:])
        w=m.qgkv.weight
    if hasattr(c,'first'):
        # Sum every use of a table row in fp32 before pulling this path back to the shared embedding.
        du=torch.zeros(len(c.first),dp.shape[1],device=dp.device,dtype=torch.float32)
        du.index_add_(0,c.tok_index,dp.float())
        du=du.to(dp.dtype)
        dx=torch.zeros(x.shape,device=x.device,dtype=torch.float32)
        dx.index_copy_(0,c.first,torch.mm(du,w,out_dtype=torch.float32))
        dp,x=du,c.ux
    else:dx=torch.mm(dp,w,out_dtype=torch.float32)
    job=c.halo.start_reduce(dx) if c.halo is not None else None
    flat_bank.matgrad(w,dp.T,x)
    return c.halo.finish_reduce(dx,job) if job is not None else dx


def product(mod,c):
    if hasattr(c,"separate"):return split_gdn.product(mod,c)
    if mod.layer_type=='linear_attention':
        m=mod.linear_attn
        z=points.gn(c.p,c.o,m.norm.weight,c.C+2*m.num_v_heads,m.norm.eps,c.sc,idx=c.idx)[0]
        w=m.out_proj.weight
    else:
        z=points.gated(c.p,c.o,c.qsc if hasattr(c,"last") else c.sc)[0];w=mod.self_attn.o_proj.weight
    return torch.mm(z,w.T,out_dtype=torch.float32)
