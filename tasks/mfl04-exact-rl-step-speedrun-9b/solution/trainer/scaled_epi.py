"""Restore a per-row operand scale on fp32 accumulators; its pullback scales the gate derivatives."""
import cutlass
import cutlass.cute as cute
from cutlass import Float32
from quack import activation as al
from quack.gemm_act import GemmGatedSm90
from quack.gemm_dact import GemmDGatedSm90

class ScaledGate(GemmGatedSm90):
    @cute.jit
    def epi_visit_subtile(self,params,epi_loop_tensors,tRS_rD,tRS_rC=None):
        sc=epi_loop_tensors["mColVecBroadcast"]
        for i in cutlass.range(cute.size(tRS_rD),unroll_full=True):
            tRS_rD[i]*=sc[i]
        ly=cute.recast_layout(2,1,tRS_rD.layout)
        value=cute.make_rmem_tensor(ly.shape,self.acc_dtype)
        for i in cutlass.range(cute.size(value),unroll_full=True):
            value[i]=al.swiglu(tRS_rD[2*i],tRS_rD[2*i+1])
        return value

class ScaledDGate(GemmDGatedSm90):
    @cute.jit
    def epi_visit_subtile(self,params,epi_loop_tensors,tRS_rD,tRS_rC=None):
        sc=epi_loop_tensors["mColVecBroadcast"]
        xy=cute.recast_tensor(tRS_rC,self.implicit_dtype)
        grad=cute.make_rmem_tensor_like(xy,self.implicit_dtype)
        act=cute.make_rmem_tensor_like(tRS_rD,Float32)
        for i in cutlass.range(cute.size(act),unroll_full=True):
            a,b,v=al.dswiglu(Float32(xy[2*i]),Float32(xy[2*i+1]),tRS_rD[i])
            grad[2*i]=self.implicit_dtype(a*sc[i])
            grad[2*i+1]=self.implicit_dtype(b*sc[i])
            act[i]=v
        tRS_rD.store(cute.recast_tensor(grad,Float32).load())
        return act

from quack.gemm_act import GemmActSm90

class RestoreScale(GemmActSm90):
    """Replay needs just the two preactivations, not a second, discarded SwiGLU."""
    @cute.jit
    def epi_visit_subtile(self,params,epi_loop_tensors,tRS_rD,tRS_rC=None):
        sc=epi_loop_tensors["mColVecBroadcast"]
        for i in cutlass.range(cute.size(tRS_rD),unroll_full=True):
            tRS_rD[i]*=sc[i]
        return tRS_rD
