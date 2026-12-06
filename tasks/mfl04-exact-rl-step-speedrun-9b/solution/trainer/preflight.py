"""Conservative capacity check before committing any gradient for a step.
A chain adds fewer than 64 leading nodes and fewer than 64 padding slots
to the recurrent layout, so the row lengths and LCP bound the chunk count.
"""
import numpy as np

def fits(tr,bins,lcp,L,count,nv):
    from trie import sub_lcp
    rs=np.asarray(tr.rs_bytes,dtype=np.int64);weight=int(max(rs))//2
    widths=tr.head.sharded_size
    C=widths[1];part=tr.world
    root=tr.static_bytes+nv*C*6+widths[0]*C*6+(224<<20)
    # Individual rows longer than the target cap already have their own bin.
    # Reducing the bin size can only help bins that contain several rows.
    for j in range(0,len(bins),part):
        rnd=bins[j:j+part]
        sizes=[int(count[b].sum()) for b in rnd]
        total=sum(sizes)+15*(part-len(rnd));pad=max(max(sizes),15)
        head=max((part*pad+total)*C*2,total*C*2+min(total,8192)*(widths[0]*6+2*C*4))+(128<<20)
        base=root+(int(np.sum(rs//part)) if j else 0)
        for b,t in zip(rnd,sizes):
            if len(b)==1:continue
            n=int(np.sum(L[b]-sub_lcp(lcp,b)));q=n;la=min(n,t)
            ch=(n+63)//64+2*len(b)
            entry=base+2*weight+n*C*4
            ck=n*tr.ckpt_bytes
            fwd=(64<<20)+91600*n+2400000*ch+(2<<20)*len(b)
            bg=(450<<20)+120000*n+5200000*ch+(2<<20)*len(b)
            ba=(450<<20)+166000*n;last=(450<<20)+48000*n+139000*la
            after=np.r_[rs[1:],0];grad=(after//part)[::-1].cumsum()[::-1]
            live=np.where(tr.is_attn,ba,bg);live[-1]=last
            depth=np.arange(1,len(rs)+1)
            def minimal(cut):
                # Two GPU staging slots remain live throughout the round.
                staged=(2*ck if cut else 0)
                saved=(depth-np.minimum(depth,cut))*ck+staged
                return max(entry+saved[-1]+fwd,base+saved[-1]+weight+head+t*C*6,
                           np.max(entry+saved+after+grad+live))
            peak=minimal(0)
            if peak>tr.limit:
                cut=min(len(rs),tr.host.cap//(n*(2*C+16)))
                if cut>2:peak=min(peak,minimal(cut))
            if peak>tr.limit:return False
    return True
