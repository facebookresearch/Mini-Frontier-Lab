#!/usr/bin/env python3
"""Synthetic long-context retrieval probe, v2 (evaluation only; nothing here is used for training).
Same prompts as longctx_probe.py (same generator and seed), with a chosen output limit and an optional no-thinking variant.
usage: longctx_probe2.py <out.jsonl> <ports csv> <n per length> <conc> <think|nothink> <max_tokens> [ctx=16974]"""
import sys, json, random, re, collections
sys.path.insert(0, '/workspace/scripts')
import genlib as G
from transformers import AutoTokenizer
out, ports = sys.argv[1], [int(x) for x in sys.argv[2].split(',')]
n, conc, mode, cap = int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6])
ctx = int(sys.argv[7]) if len(sys.argv) > 7 else 16974
tok = AutoTokenizer.from_pretrained('/opt/models/qwen3-14b-base')
A = "amber brisk calm dusty eager faint gentle hollow ivory jolly keen lively mellow noble olive proud quiet rustic silver tidy umber vivid windy young zesty".split()
B = "anchor badger candle dragon ember falcon garden harbor island jaguar kettle lantern meadow needle orchard pebble quarry river saddle temple umbrella valley walnut yonder zephyr".split()
C = "north south east west upper lower inner outer".split()
def build(rng, lines):
    names = rng.sample([f"{a} {b} {c}" for a in A for b in B for c in C], lines)
    codes = [f"{rng.randrange(100000, 1000000)}" for _ in names]
    i = rng.randrange(lines)
    body = '\n'.join(f"Record {k + 1}. The access code for {nm} is {cd}." for k, (nm, cd) in enumerate(zip(names, codes)))
    u = ("Below is a list of records. Read it and answer the question at the end.\n\n" + body +
         f"\n\nQuestion: what is the access code for {names[i]}? Put the final answer within \\boxed{{}}.")
    return u, codes[i], i / lines
jobs = []; rng = random.Random(77)
for lines, tag in ((330, '8k'), (560, '13k')):
    for j in range(n):
        u, gold, pos = build(rng, lines)
        ids = tok.apply_chat_template([{"role": "user", "content": u}], add_generation_prompt=True, enable_thinking=(mode == 'think'), tokenize=True)
        if hasattr(ids, 'keys'): ids = ids['input_ids']
        jobs.append({"key": f"lc:{tag}:{j}", "tag": tag, "gold": gold, "pos": round(pos, 3), "plen": len(ids), "prompt_ids": list(ids),
                     "max_tokens": max(16, min(cap, ctx - len(ids) - 8)), "seed": 660000 + len(jobs)})
print(G.run_queue(jobs, ports, conc, out, 'longctx2'), flush=True)
st = {}; lens = collections.defaultdict(list)
for line in open(out):
    r = json.loads(line); s = st.setdefault(r['tag'], {'n': 0, 'ok': 0, 'finished': 0, 'err': 0, 'tokens': 0})
    s['n'] += 1
    if 'error' in r: s['err'] += 1; continue
    text = tok.decode(G.body(r['token_ids']), skip_special_tokens=False); s['tokens'] += len(r['token_ids'])
    if mode == 'think':
        fin = G.ended_with(r, 151645) and '</think>' in text; tail = text.split('</think>')[-1] if '</think>' in text else ''
    else:
        fin = G.ended_with(r, 151645); tail = text
    s['finished'] += fin
    b = re.findall(r'\\boxed\{([^{}]*)\}', tail); ans = re.sub(r'\D', '', b[-1]) if b else ''
    s['ok'] += (fin and ans == r['gold'])
    if fin: lens[r['tag']].append(len(r['token_ids']))
for t, s in sorted(st.items()):
    l = sorted(lens[t]) or [0]
    print(t, s, 'accuracy %.3f' % (s['ok'] / max(1, s['n'])), 'finished length median', l[len(l) // 2], 'p90', l[int(len(l) * .9)], 'max', l[-1])
