"""Token counts over a C4 (allenai/c4, en validation) sample: a web-text frequency source to complement WikiText-103,
which under-counts colloquial pieces (contractions, weekday names, ...)."""
import gzip, json, numpy as np
from multiprocessing import Pool
tok = None
def init():
    global tok
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('/workspace/model')
def count(texts):
    c = np.zeros(248320, dtype=np.int64)
    for ids in tok(texts, add_special_tokens=False)['input_ids']:
        np.add.at(c, ids, 1)
    return c
if __name__ == '__main__':
    texts = []
    for i in range(2):
        with gzip.open(f'/workspace/work/ext/c4/en/c4-validation.0000{i}-of-00008.json.gz', 'rt') as f:
            for l in f: texts.append(json.loads(l)['text'])
    chunks = [texts[i:i + 500] for i in range(0, len(texts), 500)]
    with Pool(96, initializer=init) as p:
        res = p.map(count, chunks)
    tot = sum(res); np.save('/workspace/work/c4_counts.npy', tot)
    print('docs', len(texts), 'tokens', int(tot.sum()))
