"""Copy a leading stretch of per-layer RMS checkpoints through two GPU staging
slots. D2H can overlap the MLP; backward prefetches up to two H2D copies. The
packed rows contain both the bf16 operand and its scale and RMS metadata.
Nothing from a prior round is read; the pinned arena only reuses allocation."""
import torch

class Pool:
    def __init__(self,cap):
        self.cap=cap
        self.host=None
        if cap:
            try:self.host=torch.empty(cap//2,dtype=torch.uint16,pin_memory=True)
            except (RuntimeError,MemoryError):self.cap=0
        self.to_host=torch.cuda.Stream()
        self.from_host=torch.cuda.Stream()

class Round:
    def __init__(self,pool,rows,width,dev):
        self.pool=pool;self.rows=rows;self.count=len(rows);self.width=width
        self.slots=[];self.scale=[];self.host=[];self.device=dev
        for parity in [0,1]:
            n=max(rows[parity::2],default=0)
            self.slots.append(torch.empty(n,width+8,dtype=torch.uint16,device=dev))
            self.scale.append(torch.empty(n,dtype=torch.float32,device=dev))
        base=0
        for n in rows:
            size=n*(width+8)
            self.host.append(pool.host.narrow(0,base,size).view(n,width+8))
            base+=size
        self.sent=[None]*2;self.read=[None]*2;self.arrived=[None]*2
        self.dep=[None]*self.count

    def tensors(self,i):
        n=self.rows[i];c=self.width
        raw=self.slots[i%2][:n]
        return raw,raw[:,c:c+4].view(torch.int32),self.scale[i%2][:n]

    def produce(self,i):
        parity=i%2
        if self.sent[parity] is not None:
            torch.cuda.current_stream(self.device).wait_event(self.sent[parity])
        return self.tensors(i)

    def save(self,i):
        dest=self.pool.to_host
        dest.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(dest):
            self.host[i].copy_(self.tensors(i)[0],non_blocking=True)
            self.dep[i]=self.sent[i%2]=dest.record_event()

    def prefetch(self,i):
        if i<0:return
        p=i%2;st=self.pool.from_host
        # Both the source and the staging slot must be available.
        st.wait_event(self.dep[i]);st.wait_event(self.sent[p])
        if self.read[p] is not None:st.wait_event(self.read[p])
        with torch.cuda.stream(st):
            buf,meta,sc=self.tensors(i)
            buf.copy_(self.host[i],non_blocking=True)
            sc.copy_(buf[:,self.width+4:self.width+6].view(torch.float32)[:,0])
            self.arrived[p]=st.record_event()

    def prime(self):
        # The final forward layer can still be reading a slot after its D2H was issued.
        st=torch.cuda.current_stream(self.device);ev=st.record_event()
        self.read=[ev,ev]
        self.prefetch(self.count-1);self.prefetch(self.count-2)

    def restore(self,i):
        torch.cuda.current_stream(self.device).wait_event(self.arrived[i%2])
        return self.tensors(i)

    def release(self,i):
        self.read[i%2]=torch.cuda.current_stream(self.device).record_event()
        self.prefetch(i-2)
