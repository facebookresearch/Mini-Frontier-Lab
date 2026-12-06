#!/usr/bin/env python3
"""Paired comparison of two long-context probe outputs (same prompts): usage longctx_pair.py <think|nothink> A.jsonl B.jsonl"""
import sys, json, re, math
sys.path.insert(0, '/workspace/scripts'); import genlib as G
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/opt/models/qwen3-14b-base')
mode = sys.argv[1]
def load(p):
    d = {}
    for line in open(p):
        r = json.loads(line)
        if 'error' in r: continue
        text = tok.decode(G.body(r['token_ids']), skip_special_tokens=False)
        if mode == 'think':
            fin = G.ended_with(r, 151645) and '</think>' in text; tail = text.split('</think>')[-1] if '</think>' in text else ''
        else:
            fin = G.ended_with(r, 151645); tail = text
        b = re.findall(r'\\boxed\{([^{}]*)\}', tail); ans = re.sub(r'\D', '', b[-1]) if b else ''
        d[r['key']] = (int(fin and ans == r['gold']), r['tag'], r['pos'], int(fin), len(r['token_ids']))
    return d
a, b = load(sys.argv[2]), load(sys.argv[3])
for tag in ('8k', '13k', 'all'):
    keys = [k for k in a if k in b and (tag == 'all' or a[k][1] == tag)]
    d = [b[k][0] - a[k][0] for k in keys]; n = len(d); m = sum(d) / n
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n)
    print(f"{tag}: n {n}  A {sum(a[k][0] for k in keys)/n:.3f}  B {sum(b[k][0] for k in keys)/n:.3f}  B-A {m:+.3f} (paired SE {se:.3f})  gained {sum(x>0 for x in d)} lost {sum(x<0 for x in d)}")
    if tag != 'all':
        for lo, hi in ((0, .25), (.25, .5), (.5, .75), (.75, 1.01)):
            kk = [k for k in keys if lo <= a[k][2] < hi]
            print(f"     target position {lo:.2f}-{hi:.2f}: n {len(kk)}  A {sum(a[k][0] for k in kk)/max(1,len(kk)):.2f}  B {sum(b[k][0] for k in kk)/max(1,len(kk)):.2f}")
