"""Stable LCP-aware merging of variable-length, contiguous token arrays.

Both runs know the LCP of their next key with the last emitted key. A merge
only inspects new tokens when those lengths tie. All accesses are bounded by
the lengths of the original arrays (kept alive for the entire CPU call).
"""
import numpy as np
from numba import njit,types
from numba.extending import intrinsic

@intrinsic
def _tokens(typing, value):
    ret=types.CPointer(types.uint32)
    def gen(ctx,builder,sig,args):
        return builder.inttoptr(args[0],ctx.get_value_type(ret))
    return ret(value),gen

@intrinsic
def _bytes(typing, value):
    ret=types.CPointer(types.uint8)
    def gen(ctx,builder,sig,args):
        return builder.inttoptr(args[0],ctx.get_value_type(ret))
    return ret(value),gen

@njit(cache=False)
def _common(addr,size,a,b,j):
    p=_tokens(addr[a]);q=_tokens(addr[b]);n=min(size[a],size[b])
    while j+8<=n:
        d=np.uint32(0)
        for i in range(8):d|=p[j+i]^q[j+i]
        if d!=0:break
        j+=8
    while j<n and p[j]==q[j]:j+=1
    if j==n:return j,size[a]<=size[b]
    # Same ordering as the little-endian byte strings in the original planner.
    x=p[j];y=q[j]
    for i in range(4):
        u=x&255;v=y&255
        if u!=v:return j,u<v
        x=x>>8;y=y>>8
    return j,True

@njit(cache=False)
def merge(addr,size):
    R=len(size);a=np.arange(R);b=np.empty_like(a)
    u=np.zeros(R,np.int64);v=np.empty_like(u);step=1
    while step<R:
        for s in range(0,R,2*step):
            m=min(s+step,R);e=min(m+step,R);l=s;r=m;lc=0;rc=0;o=s
            while l<m and r<e:
                if lc==rc:
                    h,left=_common(addr,size,a[l],a[r],lc)
                else:h=min(lc,rc);left=lc>rc
                if left:
                    b[o]=a[l];v[o]=lc;l+=1
                    lc=u[l] if l<m else 0;rc=h
                else:
                    b[o]=a[r];v[o]=rc;r+=1
                    rc=u[r] if r<e else 0;lc=h
                o+=1
            while l<m:
                b[o]=a[l];v[o]=lc;l+=1;o+=1;lc=u[l] if l<m else 0
            while r<e:
                b[o]=a[r];v[o]=rc;r+=1;o+=1;rc=u[r] if r<e else 0
        a,b=b,a;u,v=v,u;step*=2
    return a,u

@njit(cache=False)
def mask_stats(addr,size):
    count=np.empty(len(size),np.int64);context=np.empty_like(count)
    for i in range(len(size)):
        m=_bytes(addr[i]);n=size[i];s=0;j=n-1
        while j>0 and m[j]==0:j-=1
        for k in range(1,j+1):s+=int(m[k]!=0)
        count[i]=s;context[i]=max(0,j)
    return count,context

def _input(arr):
    return np.asarray([v.ctypes.data for v in arr],np.uintp),np.fromiter(map(len,arr),np.int64,len(arr))

def sort(toks):
    keep=[np.ascontiguousarray(v,dtype=np.int32) for v in toks]
    return merge(*_input(keep))

def stats(rows):
    keep=[np.ascontiguousarray(v['loss_mask'],dtype=np.uint8) for v in rows]
    return mask_stats(*_input(keep))
