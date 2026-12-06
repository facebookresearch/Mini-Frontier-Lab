"""Write filtered copies (<name>__f.bin/.idx.npy/.json) keeping docs with dup10 <= 0.5 and (for LLM-rewritten
sources) length < 15000 tokens (drops runaway/truncated generations and repetition loops)."""
import numpy as np, json, sys
from multiprocessing import Pool
def run(name):
    tok=np.memmap(f'/app/work/tok/{name}.bin',dtype=np.uint32,mode='r'); idx=np.load(f'/app/work/tok/{name}.idx.npy')
    df=np.load(f'/app/work/tok/{name}.dup.npy'); L=np.diff(idx)
    keep = df <= 0.5
    if name.startswith(('swallow','megamath')):
        keep &= L < 15000
    ks=np.where(keep)[0]
    out=open(f'/app/work/tok/{name}__f.bin','wb'); newL=L[ks]
    # copy in chunks of contiguous runs
    for i in ks:
        out.write(np.asarray(tok[idx[i]:idx[i+1]]).tobytes())
    out.close()
    nidx=np.concatenate([[0],np.cumsum(newL)]).astype(np.int64); np.save(f'/app/work/tok/{name}__f.idx.npy', nidx)
    st={'name':name+'__f','docs_in':int(len(L)),'docs_kept':int(len(ks)),'tokens_in':int(L.sum()),'tokens_kept':int(newL.sum())}
    json.dump(st, open(f'/app/work/tok/{name}__f.json','w')); return st
if __name__=='__main__':
    with Pool(8) as p:
        for r in p.imap_unordered(run, sys.argv[1:]): print(json.dumps(r), flush=True)
