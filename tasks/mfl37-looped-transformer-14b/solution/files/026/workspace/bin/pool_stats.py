import pickle, collections, numpy as np, json
rows = pickle.load(open('/workspace/gen/pool_rows.pkl','rb'))
TE = 151668
ans_len, reason_len = [], []
for r in rows:
    if r['views']['16384']['admitted'] and r['split'] == 'train':
        ids = r['input_ids']; cs = r['completion_start']; h = ids.index(TE)
        ans_len.append(len(ids) - h - 1); reason_len.append(h - cs)
ans_len = np.array(ans_len); reason_len = np.array(reason_len)
print('admitted train rows', len(ans_len))
print('answer tokens pcts 5,25,50,75,90,95,99,100:', np.percentile(ans_len, [5,25,50,75,90,95,99,100]))
print('answer > 1021:', (ans_len > 1021).mean(), ' > 700:', (ans_len > 700).mean(), ' > 500:', (ans_len > 500).mean())
print('reasoning tokens pcts:', np.percentile(reason_len, [5,25,50,75,90,95,99,100]))
print('corr(reason, ans):', np.corrcoef(reason_len, ans_len)[0,1])
# long-reasoning rows: answer length
m = reason_len > 10000
print('rows with reasoning>10000:', m.sum(), 'answer pcts', np.percentile(ans_len[m], [25,50,75,95]))
# position of first \boxed in the answer (token offset) for a sample
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/opt/models/qwen3-14b-base')
import random
rng = random.Random(0)
adm = [r for r in rows if r['views']['16384']['admitted'] and r['split'] == 'train']
offs = []
for r in rng.sample(adm, 400):
    ids = r['input_ids']; h = ids.index(TE)
    text = tok.decode(ids[h+1:])
    i = text.rfind('\\boxed')
    offs.append(len(tok.encode(text[:i], add_special_tokens=False)) if i >= 0 else -1)
offs = np.array(offs)
print('last boxed token offset pcts (400 sample):', np.percentile(offs, [5,25,50,75,90,95,99,100]), 'missing', (offs < 0).sum())
for r in rng.sample(adm, 3):
    ids = r['input_ids']; h = ids.index(TE)
    print('=== ANSWER SAMPLE (reasoning', h - r['completion_start'], 'tokens)'); print(tok.decode(ids[h-30:]))
