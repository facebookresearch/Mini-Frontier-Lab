"""The output gate is pointwise: remote recurrent-state inputs need K/V/Q
and the two scalar gates, but no z projection or output-gate adjoint."""
import torch
import flat_bank
from torch.nn.functional import softplus
import normcp
import points
from chunk_delta import ChunkDelta

def use(mod,sb):
    return (mod.layer_type=='linear_attention' and mod.layer_idx!=0 and
            sb.owned is not None and len(sb.owned)<.97*sb.n)

def forward(c,mod,x,sb,sc,replay,residual=None):
    m=mod.linear_attn;nq=len(sb.owned);h=m.num_v_heads
    C=2*m.key_dim+m.value_dim;cut=C+2*h;w=m.mixed.weight
    z=torch.mm(x[:nq],w[cut:].T,out_dtype=torch.float32)
    normcp.finish(c.halo)
    raw=torch.mm(x,w[:cut].T,out_dtype=torch.float32)
    b,a=(raw[:,C:]*sc[:,None]).chunk(2,1)
    beta=b.sigmoid();gain=-m.A_log.float().exp();aa=a+m.dt_bias;g=gain*softplus(aa)
    delta=type(c)()
    gate=None if replay else (z,0,m.norm.weight,m.norm.eps,nq)
    o=ChunkDelta.forward(delta,raw[:,:C],m.conv1d.weight,g,beta,sb.conv,sb.gdn,h//m.num_k_heads,sc,gate)
    if replay:
        c.separate=True;c.raw,c.z,c.o,c.delta,c.C,c.beta,c.g,c.gain,c.aa=raw,z,o,delta,C,beta,g,gain,aa
        return c
    p=o
    return (torch.mm(p,m.out_proj.weight.T,out_dtype=torch.float32) if residual is None else
            torch.addmm(residual,p,m.out_proj.weight.T,out_dtype=torch.float32))

def backward(mod,c,g,add):
    m=mod.linear_attn;nq=len(c.z);h=m.num_v_heads;cut=c.raw.shape[1]
    gy=g.to(torch.bfloat16);gp=torch.mm(gy,m.out_proj.weight,out_dtype=torch.float32)
    dz=torch.empty(c.z.shape,device=g.device,dtype=torch.bfloat16)
    post,do,dw=points.gn(c.z,c.o,m.norm.weight,0,m.norm.eps,c.sc,gp,dz,c.idx)
    flat_bank.matgrad(m.out_proj.weight,gy.T,post);add(m.norm.weight,dw)
    del gp,post,gy
    dp=dz.new_empty(c.raw.shape)
    c.delta.dest=dp[:,:c.C]
    _,dw,dg,db,*_=ChunkDelta.backward(c.delta,do)
    delta=dg*c.gain*c.aa.sigmoid()
    dp[:,c.C:c.C+h]=db*c.beta*(1.-c.beta)*c.sc[:,None]
    dp[:,c.C+h:]=delta*c.sc[:,None]
    add(m.conv1d.weight,dw);add(m.dt_bias,delta.sum(0));add(m.A_log,(dg*c.g).sum(0))
    w=m.mixed.weight;dx=torch.mm(dp,w[:cut],out_dtype=torch.float32)
    torch.addmm(dx[:nq],dz,w[cut:],out_dtype=torch.float32,out=dx[:nq])
    job=c.halo.start_reduce(dx)
    dw=flat_bank.target(w)
    torch.mm(dp.T,c.x,out_dtype=torch.float32,out=dw[:cut]);torch.mm(dz.T,c.x[:nq],out_dtype=torch.float32,out=dw[cut:])
    add(w,dw)
    return c.halo.finish_reduce(dx,job)


def product(mod,c):
    m=mod.linear_attn
    z=points.gn(c.z,c.o,m.norm.weight,0,m.norm.eps,c.sc,idx=c.idx)[0]
    return torch.mm(z,m.out_proj.weight.T,out_dtype=torch.float32)
