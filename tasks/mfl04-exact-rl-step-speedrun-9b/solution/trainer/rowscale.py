"""Choose one positive FP32 scale for a row of BF16 matrix operands. Every
candidate exactly represents the largest magnitude. The block maxima break
the tie by minimizing squared reconstruction error on other large values."""
import triton
import triton.language as tl

@triton.jit
def choose(a,C:tl.constexpr,B:tl.constexpr=64,STEPS:tl.constexpr=32):
    peaks=tl.max(tl.reshape(tl.abs(a),(C//B,B)),1)
    top=tl.max(peaks,0)
    # Scaling by a power of two is exact. Put the largest mantissa on each grid in turn.
    power=(top.to(tl.uint32,bitcast=True)&0x7f800000).to(tl.float32,bitcast=True)
    base=top/tl.where(power>0.,power,1.)
    m=1.+tl.arange(0,STEPS)*(1./STEPS)
    scales=tl.where(base>0.,base,1.)/m
    y=peaks[None,:]/scales[:,None]
    delta=y.to(tl.bfloat16).to(tl.float32)*scales[:,None]-peaks[None,:]
    costs=tl.sum(delta*delta,1)
    best=tl.argmin(costs,0)
    return tl.where(top>0.,base/(1.+best*(1./STEPS)),1.)
