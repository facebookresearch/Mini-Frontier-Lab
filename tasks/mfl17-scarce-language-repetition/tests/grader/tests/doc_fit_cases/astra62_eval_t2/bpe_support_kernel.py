"""Apply the tokenizer's packed validity table to a batch of logits."""
import triton
import triton.language as tl


@triton.jit
def _mask(zptr, row_ids, mask, vocab: tl.constexpr, block: tl.constexpr):
    row=tl.program_id(0); col=tl.program_id(1)*block+tl.arange(0,block)
    r=tl.load(row_ids+row)
    word=tl.load(mask+r*(vocab//32)+col//32, mask=col<vocab, other=0).to(tl.uint32,bitcast=True)
    blocked=((word >> (col%32)) & 1)!=0
    tl.store(zptr+row.to(tl.int64)*vocab+col, -48.0, mask=blocked & (col<vocab))


def apply_support(logits,rows,words):
    b,t,v=logits.shape; block=1024
    _mask[(b*t,triton.cdiv(v,block))](logits,rows.contiguous(),words,v,block)
