"""Split WikiText-2 (raw, train) into articles; hold out ~12% of articles for KL validation; tokenize into chunks."""
import sys, os, re, json, hashlib
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import pandas as pd
tok = tokenizer()
lines = pd.read_parquet(ROOT / 'data/wikitext-2-raw-v1/train-00000-of-00001.parquet').text.tolist()
arts, cur = [], []
for l in lines:
    if re.match(r'^ = [^=].* = \n?$', l):
        if cur: arts.append(''.join(cur))
        cur = [l]
    else:
        cur.append(l)
if cur: arts.append(''.join(cur))
emit(articles=len(arts))
CH = 512
for split in ['train', 'val']:
    ids_all = []
    for i, a in enumerate(arts):
        h = int(hashlib.sha256(a[:200].encode()).hexdigest()[:8], 16) % 8
        if (split == 'val') != (h == 0): continue
        ids = tok(a, add_special_tokens=False)['input_ids']
        for s in range(0, len(ids) - 32, CH):
            c = ids[s:s + CH]
            if len(c) < CH: c = c + [tok.pad_token_id] * (CH - len(c))
            ids_all.append(c)
    arr = np.array(ids_all, dtype=np.int32)
    np.save(WORK / f'wiki_{split}_chunks.npy', arr)
    emit(split=split, chunks=arr.shape, tokens=int((arr != tok.pad_token_id).sum()))
