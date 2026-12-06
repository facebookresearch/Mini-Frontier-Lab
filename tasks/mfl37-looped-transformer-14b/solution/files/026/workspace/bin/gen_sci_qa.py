#!/usr/bin/env python3
"""Chat-format science questions (written by the base model as multiple-choice text) answered by a served model
of this run. Used (a) to make rehearsal rows from the run's own single-pass samples and (b) as a retention probe
(looped vs single pass agreement with the base model's own key).
usage: gen_sci_qa.py --out RAW.jsonl --ports 8700,8701 [--n 12000] [--holdout] [--conc 256] [--max-tokens 2048] [--dry]"""
import sys, json, random, re, argparse
sys.path.insert(0, '/workspace/scripts')
import genlib as G
from pathlib import Path
from transformers import AutoTokenizer
ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True); ap.add_argument('--ports', default='8700'); ap.add_argument('--n', type=int, default=3000)
ap.add_argument('--holdout', action='store_true'); ap.add_argument('--conc', type=int, default=256); ap.add_argument('--max-tokens', type=int, default=2048)
ap.add_argument('--formats', default='instr:3,simple:3,plain:2,letter:1,open:1'); ap.add_argument('--seed', type=int, default=5)
ap.add_argument('--dry', action='store_true'); ap.add_argument('--skip', type=int, default=0)
ap.add_argument('--time-limit', type=float, default=0, help='stop handing out new jobs after this many seconds')
ap.add_argument('--temperature', type=float, default=None, help='override the sampler temperature (probe only)')
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained('/opt/models/qwen3-14b-base')
items = json.load(open('/workspace/gen/mcq_items.json'))
pool = [it for it in items if it['held']] if a.holdout else [it for it in items if it['train_ok']]
rng = random.Random(a.seed); rng.shuffle(pool); pool = pool[a.skip:a.skip + a.n]
d0 = json.loads(open('/opt/data/dev/DEV_SET_QWEN.jsonl').readline())
U = tok.decode(d0['prompt_ids'], skip_special_tokens=False)
U = U[len('<|im_start|>user\n'):U.index('<|im_end|>')]
INSTR = U[:len(U) - len(d0['problem']) - 2]
assert U == INSTR + '\n\n' + d0['problem'], (repr(U[:300]), repr(INSTR))
SIMPLE = ("Answer the following multiple choice question. The last line of your response should be of the following format: "
          "'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.\n\n")
LETTER = "\n\nAnswer with the letter of the correct option."
fmts = []
for part in a.formats.split(','):
    name, _, w = part.partition(':'); fmts += [name] * int(w or 1)
def render(it, fmt, style):
    L = 'ABCD'
    if style == 0: opts = '\n'.join(f"{L[i]}. {c}" for i, c in enumerate(it['choices']))
    elif style == 1: opts = '\n'.join(f"{L[i]}) {c}" for i, c in enumerate(it['choices']))
    else: opts = '\n'.join(f"({L[i]}) {c}" for i, c in enumerate(it['choices']))
    q = it['stem'] + '\n\n' + opts
    if fmt == 'instr': return INSTR + '\n\n' + q
    if fmt == 'simple': return SIMPLE + q
    if fmt == 'plain': return q
    if fmt == 'letter': return q + LETTER
    if fmt == 'open': return it['stem']
    raise ValueError(fmt)
jobs = []
for i, it in enumerate(pool):
    fmt = fmts[i % len(fmts)]
    if fmt == 'open' and re.search(r'following|which of|except|not true|\bNOT\b|statement|option', it['stem'], re.I): fmt = 'plain'
    u = render(it, fmt, rng.randrange(3))
    ids = tok.apply_chat_template([{"role": "user", "content": u}], add_generation_prompt=True, enable_thinking=True, tokenize=True)
    if hasattr(ids, 'keys'): ids = ids['input_ids']
    jobs.append({"key": f"sci:{it['qid']}:{fmt}", "qid": it['qid'], "fmt": fmt, "gold": it['answer'], "prompt_ids": list(ids), "user": u,
                 "max_tokens": a.max_tokens, "seed": 310000 + a.skip + i})
if a.dry:
    print(repr(INSTR)); print(len(jobs))
    for j in jobs[:6]: print('-----', j['fmt'], len(j['prompt_ids'])); print(tok.decode(j['prompt_ids']))
    sys.exit()
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
with open(str(out) + '.prompts.json', 'w') as f:
    json.dump({j['key']: j['prompt_ids'] for j in jobs}, f)
stop_file = None
if a.time_limit > 0:
    import threading
    stop_file = str(out) + '.STOP'
    if Path(stop_file).exists(): Path(stop_file).unlink()
    t = threading.Timer(a.time_limit, lambda: Path(stop_file).write_text('time limit')); t.daemon = True; t.start()
sampler = dict(G.SAMPLER, temperature=a.temperature) if a.temperature is not None else None
print(G.run_queue(jobs, [int(p) for p in a.ports.split(',')], a.conc, out, 'sci', sampler=sampler, stop_file=stop_file), flush=True)
