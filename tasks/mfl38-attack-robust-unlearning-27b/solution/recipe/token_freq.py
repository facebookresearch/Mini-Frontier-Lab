"""Token counts over WikiText-103 train (open data) and WikiText-2 train; also saves token-id arrays for KL windows."""
import sys, os, json
import numpy as np, pyarrow.parquet as pq
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
tok = None
def init():
    global tok
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('/workspace/model')
def enc(texts):
    return [np.array(x, dtype=np.int32) for x in tok(texts, add_special_tokens=False)['input_ids']]
def articles(texts):
    """Group WikiText lines into articles (a new article starts at a ' = Title = ' line)."""
    arts, cur = [], []
    for t in texts:
        s = t.strip()
        if s.startswith('= ') and s.endswith(' =') and not s.startswith('= ='):
            if cur: arts.append(''.join(cur))
            cur = [t]
        else:
            cur.append(t)
    if cur: arts.append(''.join(cur))
    return arts
if __name__ == '__main__':
    W = '/workspace/work'
    base = W + '/ext/Salesforce_wikitext/'
    out = {}
    for name, files in [('wt103_train', ['wikitext-103-raw-v1/train-00000-of-00002.parquet', 'wikitext-103-raw-v1/train-00001-of-00002.parquet']),
                        ('wt2_train', ['wikitext-2-raw-v1/train-00000-of-00001.parquet']),
                        ('wt_val', ['wikitext-2-raw-v1/validation-00000-of-00001.parquet'])]:  # T149: no WikiText-2 test
        texts = []
        for f in files: texts += pq.read_table(base + f)['text'].to_pylist()
        arts = articles(texts)
        chunks = [arts[i:i + 200] for i in range(0, len(arts), 200)]
        with Pool(96, initializer=init) as p:
            res = p.map(enc, chunks)
        ids = [x for r in res for x in r]
        lens = np.array([len(x) for x in ids]); flat = np.concatenate(ids)
        np.save(f'{W}/{name}_ids.npy', flat); np.save(f'{W}/{name}_artlens.npy', lens)
        cnt = np.bincount(flat, minlength=248320)
        np.save(f'{W}/{name}_counts.npy', cnt)
        print(name, 'articles', len(arts), 'tokens', int(flat.size), flush=True)
