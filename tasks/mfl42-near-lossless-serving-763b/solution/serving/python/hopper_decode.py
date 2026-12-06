"""SM90 DSV4 sparse decode for local heads, using the original FP8/BF16 pages."""
import torch
from vllm.triton_utils import triton, tl


@triton.jit
def _tile(cache, ids, mask, PAGE: tl.constexpr, STRIDE: tl.constexpr, B: tl.constexpr):
    di = tl.arange(0, 512)
    page = cache + (ids // PAGE).to(tl.int64) * STRIDE
    pos = ids % PAGE
    base = page + pos * 576
    raw = tl.load(base[:, None] + di[None, :], mask[:, None], 0)
    x = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    sc = tl.load(page[:, None] + PAGE * 576 + pos[:, None] * 8 + tl.arange(0, 8)[None, :], mask[:, None], 127)
    scale = (sc.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
    deq = tl.reshape(tl.reshape(x, (B, 8, 64)) * tl.reshape(scale, (B, 8, 1)), (B,512))
    rope = tl.load((base + 448).to(tl.pointer_type(tl.bfloat16))[:, None] + (di[None, :] % 64),
                   mask[:, None] & (di[None, :] >= 448), 0)
    return tl.where(di[None, :] >= 448, rope, deq).to(tl.bfloat16)


@triton.jit
def _pass(q, sw, kv, si, ki, sl, kl, sink, tmp, norms, out,
          QSTR: tl.constexpr, OSTR: tl.constexpr, LSW: tl.constexpr, LKV: tl.constexpr,
          SWPAGE: tl.constexpr, SWSTR: tl.constexpr, KVPAGE: tl.constexpr, KVSTR: tl.constexpr,
          H: tl.constexpr, BH: tl.constexpr, D: tl.constexpr, B: tl.constexpr, GROUP: tl.constexpr,
          SPLITS: tl.constexpr, DIRECT: tl.constexpr, SCALE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    hs = tl.arange(0, BH)
    ds = tl.arange(0, D)
    ti = tl.arange(0, B)
    query = tl.load(q + row * QSTR + hs[:, None]*D + ds[None, :], hs[:, None] < H, 0)
    ls = tl.load(sl + row)
    lk = tl.load(kl + row) if LKV else 0
    m = tl.full((BH,), -float('inf'), tl.float32)
    l = tl.full((BH,), 0, tl.float32)
    o = tl.full((BH,D), 0, tl.float32)
    for t in range(part*GROUP, tl.minimum((part+1)*GROUP, tl.cdiv(LSW+lk,B))):
        offset = t*B
        if offset < LSW:
            z = offset + ti
            idx = tl.load(si + row*LSW + z, z < ls, -1)
            valid = (z < ls) & (idx >= 0)
            keys = _tile(sw, tl.maximum(idx,0), valid, SWPAGE, SWSTR, B)
        else:
            z = offset - LSW + ti
            idx = tl.load(ki + row*LKV + z, z < lk, -1)
            valid = (z < lk) & (idx >= 0)
            keys = _tile(kv, tl.maximum(idx,0), valid, KVPAGE, KVSTR, B)
        s = tl.dot(query, tl.trans(keys)) * SCALE
        s = tl.where(valid[None, :], s, -float('inf'))
        new = tl.maximum(m, tl.max(s,1))
        base = tl.where(new == -float('inf'), 0., new)
        a = tl.exp2(m - base)
        p = tl.exp2(s - base[:,None])
        o = o * a[:,None] + tl.dot(p.to(tl.bfloat16), keys)
        l = l * a + tl.sum(p,1)
        m = new
    if DIRECT:
        sk = tl.load(sink+hs,hs < H,0) * 1.4426950408889634
        mx = tl.maximum(m,sk)
        alpha = tl.where(mx == -float('inf'), 0., tl.exp2(m - mx))
        denom = l*alpha + tl.where(mx == sk, 1., tl.exp2(sk - mx))
        factor = tl.where((l == 0.) | (sk == float('inf')), 0., alpha / denom)
        tl.store(out+row*OSTR+hs[:,None]*D+ds[None,:],o*factor[:,None], hs[:,None]<H)
    else:
        idx = (row*SPLITS + part)*H + hs
        tl.store(norms+idx*2,m,hs<H)
        tl.store(norms+idx*2+1,l,hs<H)
        tl.store(tmp+idx[:,None]*D+ds[None,:],o,hs[:,None]<H)


@triton.jit
def _finish(tmp, nl, sink, out, OSTR: tl.constexpr, S: tl.constexpr, H: tl.constexpr,
            R: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    r = tl.arange(0,R)
    d = tl.program_id(2)*B + tl.arange(0,B)
    off = (row*S+r)*H + h
    m = tl.load(nl+off*2, r<S, -float('inf'))
    l = tl.load(nl+off*2+1,r<S,0.)
    sk = tl.load(sink+h) * 1.4426950408889634
    mx = tl.maximum(tl.max(m,0), sk)
    mx = tl.where(mx == -float('inf'), 0., mx)
    a = tl.exp2(m - mx)
    den = tl.sum(a*l,0) + tl.where(mx == sk, 1., tl.exp2(sk-mx))
    x = tl.load(tmp+off[:,None]*512+d[None,:],r[:,None]<S,0.)
    y = tl.sum(a[:,None]*x,0) / tl.where(den > 0.,den,1.)
    tl.store(out+row*OSTR+h*512+d,tl.where(sk==float('inf'),0.,y))


def run(q, sw, kv, si, ki, sl, kl, sink, out, h, scale, tile=32, group=4, warps=4,
        reuse=None):
    n=q.shape[0]
    ws=si.shape[-1]
    wk=0 if ki is None else ki.shape[-1]
    assert ws%tile==0 and ws==si.stride(0)
    assert not wk or wk==ki.stride(0)
    splits=triton.cdiv(ws+wk,tile*group)
    if wk==0: kv,ki,kl=sw,si,sl
    if splits == 1:
        tmp=nl=out
    elif reuse is None:
        tmp=torch.empty((n,splits,h,512),dtype=torch.float,device=q.device)
        nl=torch.empty((n,splits,h,2),dtype=torch.float,device=q.device)
    else:tmp,nl=reuse
    _pass[(n,splits)](q,sw,kv,si,ki,sl,kl,sink,tmp,nl,out,q.stride(0),out.stride(0),ws,wk,
                      sw.shape[1],sw.stride(0),kv.shape[1],kv.stride(0),
                      h,max(16,h),512,tile,group,splits,splits==1,scale*1.4426950408889634,
                      num_warps=warps,num_stages=1)
    if splits>1:
        _finish[(n,h,4)](tmp,nl,sink,out,out.stride(0),splits,h,triton.next_power_of_2(splits),
                          128,num_warps=4)
    return out
