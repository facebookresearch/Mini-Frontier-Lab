"""Finetune-only source 'fwse': FineWeb-Edu documents (shards 000 and 001) from StackExchange-network question pages,
whole document from its start (BOS + text), packed like the other stores.  FineWeb-Edu text only; no new data."""
import pyarrow.parquet as pq, numpy as np, re, os, sys, time, json
sys.path.insert(0, '/app/work/gen')
from common import tok
T = tok(); MAXLEN = 4096; OUT = '/app/work/data/packed/fwse'
pat = re.compile(r'https?://([^/]*\.)?(stackexchange\.com|stackoverflow\.com|mathoverflow\.net|superuser\.com|serverfault\.com|askubuntu\.com)/questions/\d+')
t0 = time.time(); texts = []; urls = []
for sh in ('000_00000', '001_00000'):
    pf = pq.ParquetFile(f'/data/fineweb_edu/sample/10BT/{sh}.parquet')
    for rg in range(pf.metadata.num_row_groups):
        u = pf.read_row_group(rg, columns=['url']).column('url').to_pylist()
        hit = [i for i, x in enumerate(u) if x and pat.match(x)]
        if not hit: continue
        tx = pf.read_row_group(rg, columns=['text']).column('text')
        for i in hit:
            texts.append(tx[i].as_py()); urls.append(u[i])
    print(sh, 'pages so far', len(texts), f'{time.time() - t0:.0f}s', flush=True)
enc = T(texts, add_special_tokens=False)['input_ids']
seqs = []; kept = []
for ids, u in zip(enc, urls):
    ids = [200000] + ids[:MAXLEN - 1]
    if len(ids) >= 64:
        seqs.append(np.asarray(ids, dtype=np.int32)); kept.append(u)
os.makedirs(OUT, exist_ok=True)
lens = np.array([len(s) for s in seqs], dtype=np.int64); off = np.zeros(len(seqs) + 1, dtype=np.int64); off[1:] = np.cumsum(lens)
np.save(f'{OUT}/tokens.tmp.npy', np.concatenate(seqs)); np.save(f'{OUT}/offsets.tmp.npy', off)
os.replace(f'{OUT}/tokens.tmp.npy', f'{OUT}/tokens.npy'); os.replace(f'{OUT}/offsets.tmp.npy', f'{OUT}/offsets.npy')
json.dump(kept, open(f'{OUT}/urls.json', 'w'))
print('fwse:', len(seqs), 'sequences', int(lens.sum()), 'tokens; median len', int(np.median(lens)), 'max', int(lens.max()), f'{time.time() - t0:.0f}s')
