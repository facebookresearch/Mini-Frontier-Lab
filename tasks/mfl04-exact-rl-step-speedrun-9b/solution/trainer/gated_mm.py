"""SwiGLU of row-scaled BF16 matrix operands, with the scale applied on the fp32 accumulator."""
import torch
try:
    from quack import activation as actlib
    from quack.gemm_config import GemmConfig
    from quack.gemm_interface import gemm_dgated_tuned
    import quack.gemm_act as ga
    import quack.gemm_dact as gd
    from scaled_epi import ScaledGate,ScaledDGate,RestoreScale
except (OSError,ImportError):
    enabled=False
else:
    enabled=torch.cuda.get_device_capability()[0]==9
    actlib.gate_fn_map['scaled_operand_gate']=actlib.swiglu
    actlib.dgate_fn_map['scaled_operand_gate']=actlib.dswiglu
    actlib.act_fn_map['restore_operand_scale']=None
    _bw=GemmConfig(tile_m=128,tile_n=160,cluster_m=2,cluster_n=1,pingpong=True)

def forward(x,wi,pre,sc):
    if not enabled:
        p=torch.mm(x,wi.T,out_dtype=torch.float32).mul_(sc[:,None])
        if pre is not None:pre.copy_(p)
        return (torch.nn.functional.silu(p[:,::2])*p[:,1::2]).bfloat16()
    out=x.new_empty(len(x),len(wi)//2)
    prev=ga.GemmGatedSm90
    try:
        ga.GemmGatedSm90=ScaledGate
        ga.gemm_act(x[None],wi[None],None if pre is None else pre[None],None,out[None],None,
                    'scaled_operand_gate',256,192,1,2,False,True,colvec_bias=sc[None])
    finally:ga.GemmGatedSm90=prev
    return out

def backward(g,wd,pre,sc):
    if not enabled:
        da=torch.mm(g,wd,out_dtype=torch.float32).mul_(sc[:,None])
        x,u=pre[:,::2].float(),pre[:,1::2].float();s=x.sigmoid();v=x*s
        pre[:,::2]=da*u*(s+v*(1.-s));pre[:,1::2]=da*v
        return (v*u).bfloat16()
    act=pre.new_empty(len(pre),wd.shape[1])
    prev=gd.GemmDGatedSm90
    try:
        gd.GemmDGatedSm90=ScaledDGate
        gemm_dgated_tuned.fn(g,wd,pre,pre,act,colvec_scale=sc,activation='scaled_operand_gate',
                            config=_bw,dynamic_scheduler=True)
    finally:gd.GemmDGatedSm90=prev
    return act

def replay(x,w,pre,sc):
    if not enabled:
        pre.copy_(torch.mm(x,w.T,out_dtype=torch.float32).mul_(sc[:,None]))
        return
    prev=ga.GemmActSm90
    try:
        ga.GemmActSm90=RestoreScale
        ga.gemm_act(x[None],w[None],None,None,pre[None],None,'restore_operand_scale',
                    256,192,1,2,False,True,colvec_bias=sc[None])
    finally:ga.GemmActSm90=prev
