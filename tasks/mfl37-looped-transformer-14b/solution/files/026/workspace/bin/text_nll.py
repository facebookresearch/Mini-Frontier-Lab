#!/usr/bin/env python3
"""Next-token loss on held-out base-model text (science multiple-choice documents the base model wrote, keys never trained on)
through already-running stock vLLM servers.  usage: text_nll.py <out.json> <ports csv> [n=300] [max_tokens=1000]
Scores only the base model's continuation (not the authored scaffold line)."""
import json, sys, threading, queue, urllib.request
from transformers import AutoTokenizer
out, ports = sys.argv[1], [int(x) for x in sys.argv[2].split(',')]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 300; cap = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
tok = AutoTokenizer.from_pretrained('/opt/models/qwen3-14b-base')
docs = []
for line in open('/workspace/gen/base/raw_mcq.jsonl'):
    r = json.loads(line)
    if 'error' in r or r.get('kind') != 'mcq' or int(r['key'][3:]) < 3400: continue
    p = tok.encode(r['prompt_text'], add_special_tokens=False)
    body = [t for t in r['token_ids'] if t < 151643]
    if len(body) < 200: continue
    docs.append((r['key'], (p + body)[:cap], len(p)))
docs.sort(key=lambda d: int(d[0][3:])); docs = docs[:n]
def plp(port, ids):
    body = {'model': 'm', 'prompt': ids, 'max_tokens': 1, 'temperature': 0, 'prompt_logprobs': 0, 'return_token_ids': True}
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=3600) as r:
        lp = json.load(r)['choices'][0].get('prompt_logprobs')
    vals = []
    for i, d in enumerate(lp):
        if d is None: vals.append(None); continue
        key = str(ids[i]); e = d[key] if key in d else list(d.values())[0]
        vals.append(e['logprob'] if isinstance(e, dict) else e)
    return vals
q = queue.Queue(); res = {}; lock = threading.Lock()
for d in docs: q.put(d)
def worker(port):
    while True:
        try: key, ids, start = q.get_nowait()
        except queue.Empty: return
        try:
            v = plp(port, ids); s = [x for x in v[start:] if x is not None]
            with lock: res[key] = (-sum(s), len(s))
        except Exception as e:
            with lock: res[key] = ('error', str(e)[:100])
ts = [threading.Thread(target=worker, args=(p,), daemon=True) for p in ports for _ in range(8)]
for t in ts: t.start()
for t in ts: t.join()
ok = {k: v for k, v in res.items() if v[0] != 'error'}
tot = sum(v[0] for v in ok.values()); cnt = sum(v[1] for v in ok.values())
json.dump({'docs': len(ok), 'errors': len(res) - len(ok), 'tokens': cnt, 'nll': tot / max(1, cnt), 'per_doc': {k: v[0] / v[1] for k, v in ok.items()}}, open(out, 'w'))
print('docs', len(ok), 'errors', len(res) - len(ok), 'tokens', cnt, 'nll per token %.4f' % (tot / max(1, cnt)))
