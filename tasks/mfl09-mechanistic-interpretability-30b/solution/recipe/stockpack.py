"""Unmodified reference generation on equal-length exact prompts. Only batch membership varies."""
import collections, math
def groups(tok,texts):
    lengths=[len(x) for x in tok(texts,add_special_tokens=False)['input_ids']]
    bins=collections.defaultdict(list)
    for i,k in enumerate(lengths):bins[k].append(i)
    out=[bins[k] for k in sorted(bins)]
    assert sorted(i for sub in out for i in sub)==list(range(len(texts)))
    return out
def generate_exact(model,tok,steer,texts,limit,seed,batch):
    from steering.harness import generate
    out=[None]*len(texts)
    # Stock HF dispatches equal-length batches to its ordinary unmasked grouped-query kernel.
    # The last few arithmetic prompts of an uncommon length get their own small batch.
    for no,idx in enumerate(groups(tok,texts)):
        chunks=math.ceil(len(idx)/batch)
        sz=math.ceil(len(idx)/chunks)
        yy=generate(model,tok,steer,[texts[i] for i in idx],limit,seed+1009*no,batch=sz)
        assert len(yy)==len(idx)
        for i,co in zip(idx,yy):out[i]=co
    assert all(isinstance(s,str) for s in out)
    return out
