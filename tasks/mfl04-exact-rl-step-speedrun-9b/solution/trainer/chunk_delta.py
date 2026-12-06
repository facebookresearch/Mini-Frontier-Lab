"""The delta rule in [chunk, head, time, channel] order. Each local 64x128 tensor-core tile is contiguous.
Only the recurrent state crosses a chunk boundary; branches exchange that state in fp32.
"""
import numpy as np
import torch
import triton
import triton.language as tl
import conv_tiles
import conv_edge
import triop
import adjoint
import state
import local_ops


class GdnPlan:
    def __init__(self,layout,device):
        tt=lambda a:torch.as_tensor(np.ascontiguousarray(a),device=device,dtype=torch.int32)
        ci=layout['chunk_indices']
        seq,block=ci.T
        cu=layout['cu']
        first=cu[seq]+block*64
        last=np.minimum(first+64,cu[seq+1])
        valid=np.arange(64)[None,:] < (last-first)[:,None]
        slots=np.flatnonzero(valid)
        src=layout['src']
        padded=np.full(valid.shape,-1,np.int32)
        padded[valid]=src
        self.src=tt(padded.ravel())
        own=slots[layout['own']]
        self.own=tt(own)
        write=np.full(padded.size,-1,np.int32)
        write[own]=np.arange(len(own),dtype=np.int32)
        self.output_node=tt(write)
        order=np.argsort(src,kind='stable')
        off=np.r_[0,np.bincount(src,minlength=own.size).cumsum()]
        self.seg=(tt(slots[order]),tt(off))
        self.n_snap=layout['n_snap']
        self.nchunk=len(ci)
        from segstate import split
        sg,lev=split(layout)
        self.segments=tt(sg);self.seglaunch=[(int(s),int(min(e,s+256))) for a,e in zip(lev,lev[1:]) for s in range(a,e,256)]


@triton.jit
def _gates(G,B,Src,Go,Bo,H:tl.constexpr):
    ch,h=tl.program_id(0),tl.program_id(1)
    t=tl.arange(0,64)
    i=tl.load(Src+ch*64+t)
    g=tl.load(G+i*H+h,i>=0,0)
    beta=tl.load(B+i*H+h,i>=0,0)
    base=(ch*H+h)*64
    tl.store(Go+base+t,tl.cumsum(g,0))
    tl.store(Bo+base+t,beta)


@triton.jit
def _unpack(Dy,Dy2,Y,R,Order,Starts,Own,Dx, H:tl.constexpr,REP:tl.constexpr,D:tl.constexpr,
            W:tl.constexpr,BASE:tl.constexpr,BH:tl.constexpr,NORM:tl.constexpr,TWO:tl.constexpr):
    node=tl.program_id(0)
    h=tl.program_id(1)*BH+tl.arange(0,BH)
    d=tl.arange(0,D)
    acc=tl.full((BH,D),0.,tl.float32)
    for j in range(tl.load(Starts+node),tl.load(Starts+node+1)):
        s=tl.load(Order+j)
        p=((s//64*H+h*REP)*64+s%64)*D
        for i in tl.static_range(REP):
            a=(p[:,None]+i*64*D)+d[None,:]
            acc+=tl.load(Dy+a).to(tl.float32)
            if TWO:acc+=tl.load(Dy2+a).to(tl.float32)
    if NORM:
        s=tl.load(Own+node)
        p=((s//64*(H//REP)+h)*64+s%64)*D
        y=tl.load(Y+p[:,None]+d[None,:]).to(tl.float32)
        rs=tl.load(R+((s//64*(H//REP)+h)*64+s%64))
        acc=(acc-tl.sum(acc*y,1)[:,None]*y)*rs[:,None]
    tl.store(Dx+node*W+BASE+h[:,None]*D+d[None,:],acc.to(tl.bfloat16))


@triton.jit
def _sum(X,Order,Starts,Y,H:tl.constexpr):
    r=tl.program_id(0); h=tl.arange(0,H)
    s=tl.full((H,),0.,tl.float32)
    for j in range(tl.load(Starts+r),tl.load(Starts+r+1)):
        i=tl.load(Order+j)
        s+=tl.load(X+(i//64*H+h)*64+i%64).to(tl.float32)
    tl.store(Y+r*H+h,s)


def pack(x,cw,conv,plan,h,d,rep,sc):
    kh=h//rep;ct=plan.nchunk
    ys=[];rs=[]
    for base,H,R,norm in ((0,kh,rep,True),(kh*d,kh,rep,True),(2*kh*d,h,1,False)):
        y=torch.empty(ct,H,64,d,device=x.device,dtype=torch.bfloat16)
        r=torch.empty(ct,H,64,device=x.device,dtype=torch.float32) if norm else y
        conv_tiles.pack[(ct*8,H)](x,sc,cw,plan.src,conv.a1,conv.a2,conv.a3,y,r,SX=x.stride(0),H=H,OFF=base,
                                     D=d,NORM=norm,T=8,NW=1,num_warps=1)
        ys.append(y); rs.append(r)
    return *ys,*rs[:2]


class ChunkDelta:
    """Forward and adjoint of the chunked recurrence, called by the layer tape."""
    @staticmethod
    def forward(ctx,x,cw,g,b,conv,p,rep,sc,gate=None):
        n,h=b.shape;d=128;ct=p.nchunk
        q,k,v,qr,kr=pack(x,cw,conv,p,h,d,rep,sc)
        gp=torch.empty(ct,h,64,device=x.device,dtype=torch.float32);bp=b.new_empty(gp.shape)
        _gates[(ct,h)](g,b,p.src,gp,bp,H=h,num_warps=1)
        ai=k.new_empty(ct,h,64,64)
        triop.inverse[(ct*h,)](k,bp,gp,ai,H=h,D=d,REP=rep,num_warps=2,num_stages=1)
        hs=k.new_empty(ct,h,d,d); vp=torch.empty_like(v)
        snaps=torch.empty(max(p.n_snap,1),h,d,d,device=x.device,dtype=torch.float32)
        for lo,hi in p.seglaunch:
            state.forward_segments[(d//32,(hi-lo)*h)](k,v,ai,gp,bp,hs,vp,snaps,p.segments,int(lo),H=h,D=d,BV=32,COMP=True,REP=rep,num_warps=4)
        del v,snaps
        if gate is not None:
            raw,offset,wt,eps,nq=gate
            out=k.new_empty(nq,h*d)
            local_ops.gated_output[(1,ct*h)](q,k,gp,hs,vp,p.output_node,out,raw,sc,wt,nq,H=h,D=d,REP=rep,BV=d,
                       STRIDE=raw.stride(0),OFFSET=offset,EPS=eps,num_warps=8,num_stages=1)
            return out
        out=k.new_empty((n,h,d),dtype=torch.float32)
        local_ops.output[(d//64,ct*h)](q,k,gp,hs,vp,p.output_node,out,H=h,D=d,REP=rep,BV=64,num_warps=4)
        ctx.save_for_backward(x,cw,q,qr,k,kr,gp,bp,ai,hs,vp)
        ctx.sc=sc
        ctx.p,ctx.conv,ctx.rep=p,conv,rep
        return out

    @staticmethod
    def backward(ctx,do):
        x,cw,q,qr,k,kr,gp,bp,ai,hs,vp=ctx.saved_tensors
        if hasattr(ctx,'dest'):ctx.saved_tensors=()
        p,rep=ctx.p,ctx.rep
        ct,h,_,d=vp.shape; n=len(x)
        gy=torch.empty_like(vp);dv=gp.new_empty(vp.shape)
        local_ops.value_grad[(ct*h,)](q,k,gp,p.output_node,do.contiguous(),gy,dv,H=h,D=d,REP=rep,num_warps=4)
        dh=torch.empty_like(hs);vb=torch.empty_like(gy)
        db=gp.new_empty(ct,h,d//64,64)
        snap=torch.zeros(max(p.n_snap,1),h,d,d,device=x.device,dtype=torch.float32)
        for lo,hi in reversed(p.seglaunch):
            state.backward_segments[(d//64,(hi-lo)*h)](q,k,ai,gp,bp,gy,vp,dv,dh,vb,db,snap,p.segments,int(lo),
                                                 H=h,D=d,BV=64,COMP=True,REP=rep,num_warps=4)
        del dv,snap,ai
        db=db.sum(2)
        dq,dk,dg=adjoint.local_grads(q,k,gp,hs,dh,vp,gy,vb)
        del dh,gy
        kh=h//rep; width=(2*kh+h)*d
        ds=getattr(ctx,"dest",None)
        if ds is None:ds=k.new_empty(n,width)
        for base,H,R,dz,other,y,rs,yes in ((0,kh,rep,dq,None,q,qr,True),(kh*d,kh,rep,dk,None,k,kr,True),
                                         (2*kh*d,h,1,vb,None,vp,kr,False)):
            _unpack[(n,H//8)](dz,other if other is not None else dz,y,rs,*p.seg,p.own,ds,H=h,REP=R,D=d,
                              W=ds.stride(0),BASE=base,BH=8,NORM=yes,TWO=other is not None,num_warps=4)
        del dq,dk,vb
        btype=bp.dtype
        del q,k,qr,kr,gp,bp,hs,vp,do
        dx,dcw=conv_edge.backward(x,cw,ds,ctx.conv,getattr(ctx,'dest',None),ctx.sc)
        g=torch.empty(n,h,device=x.device,dtype=torch.float32);b=torch.empty(n,h,device=x.device,dtype=btype)
        _sum[(n,)](dg,*p.seg,g,H=h,num_warps=1)
        _sum[(n,)](db,*p.seg,b,H=h,num_warps=1)
        return dx,dcw,g,b,None,None,None
