"""Restrict predictions to continuations admitted by the supplied BPE tokenizer."""
import numpy as np
import torch


class BPESupport(torch.nn.Module):
    def __init__(self, filename):
        super().__init__()
        with np.load(filename) as data:
            self.register_buffer('rows',torch.from_numpy(data['rows']),persistent=False)
            self.register_buffer('words',torch.from_numpy(data['masks']),persistent=False)
            for name in ('relaxed','odd','digit','reset','cls','relax'):
                self.register_buffer(name,torch.from_numpy(data[name]),persistent=False)

    def row_ids(self, idx):
        pos=torch.arange(idx.size(1),device=idx.device)
        previous=torch.nn.functional.pad(idx[:, :-1], (1,0), value=65535)
        cls=self.cls[idx].long()
        contraction=self.relax[cls,previous] | ((pos==0) & (cls!=0))
        rows=torch.where(contraction,self.relaxed[idx],self.rows[idx])
        digits=self.digit[idx]
        last=torch.where(digits==0,pos,-1).cummax(dim=1).values
        boundary=last.clamp_min(0)
        known=(last>=0) & self.reset[idx.gather(1,boundary)]
        total=digits.cumsum(dim=1,dtype=torch.int32)
        parity=(total-total.gather(1,boundary)) & 1
        return torch.where(known & (digits==1) & (parity==1), self.odd[idx], rows)

    def forward(self, logits, idx):
        logits=logits.contiguous()
        rows=self.row_ids(idx)
        if logits.is_cuda:
            from bpe_support_kernel import apply_support
            apply_support(logits,rows,self.words)
        else:
            vocab=logits.size(-1)
            symbol=torch.arange(vocab,device=logits.device)
            all_rows=rows.flatten().long(); z=logits.view(-1,vocab)
            for i in range(0,len(all_rows),128):
                rows=all_rows[i:i+128]
                words=self.words[rows[:,None],(symbol//32)[None,:]]
                blocked=((words >> (symbol%32)) & 1).bool()
                z[i:i+len(rows)].masked_fill_(blocked,-48.0)
        return logits
