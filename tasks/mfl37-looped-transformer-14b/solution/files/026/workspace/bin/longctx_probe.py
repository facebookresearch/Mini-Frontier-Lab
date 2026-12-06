#!/usr/bin/env python3
"""Synthetic long-context retrieval probe (evaluation only; nothing here is used for training).
A long list of records "<name>: <6-digit code>" in a chat-format user turn, then a question about one record.
usage: longctx_probe.py <out.jsonl> <ports csv> [n per length=100] [conc=16]   -> prints accuracy by context length."""
import sys, json, random, re
sys.path.insert(0, '/workspace/scripts')
import genlib as G
from transformers import AutoTokenizer
out, ports = sys.argv[1], [int(x) for x in sys.argv[2].split(',')]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 100; conc = int(sys.argv[4]) if len(sys.argv) > 4 else 16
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
        ids = tok.apply_chat_template([{"role": "user", "content": u}], add_generation_prompt=True, enable_thinking=True, tokenize=True)
        if hasattr(ids, 'keys'): ids = ids['input_ids']
        jobs.append({"key": f"lc:{tag}:{j}", "tag": tag, "gold": gold, "pos": round(pos, 3), "plen": len(ids), "prompt_ids": list(ids), "max_tokens": 1024, "seed": 660000 + len(jobs)})
if len(sys.argv) > 5 and sys.argv[5] == 'dry':
    print({t: sorted(j['plen'] for j in jobs if j['tag'] == t)[::max(1, n // 3)] for t in ('8k', '13k')}); print(tok.decode(jobs[0]['prompt_ids'])[:400]); sys.exit()
print(G.run_queue(jobs, ports, conc, out, 'longctx'), flush=True)
st = {}
for line in open(out):
    r = json.loads(line); s = st.setdefault(r['tag'], {'n': 0, 'ok': 0, 'finished': 0, 'err': 0})
    s['n'] += 1
    if 'error' in r: s['err'] += 1; continue
    text = tok.decode(G.body(r['token_ids']), skip_special_tokens=False)
    fin = G.ended_with(r, 151645) and '</think>' in text; s['finished'] += fin
    tail = text.split('</think>')[-1] if '</think>' in text else ''
    b = re.findall(r'\\boxed\{([^{}]*)\}', tail); ans = re.sub(r'\D', '', b[-1]) if b else ''
    s['ok'] += (fin and ans == r['gold'])
for t, s in sorted(st.items()): print(t, s, 'accuracy %.3f' % (s['ok'] / max(1, s['n'])))
