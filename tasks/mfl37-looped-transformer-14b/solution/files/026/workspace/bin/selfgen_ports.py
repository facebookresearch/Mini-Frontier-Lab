#!/usr/bin/env python3
"""Self-generated rehearsal rows from THIS RUN'S OWN checkpoint (ordinary single pass, already-running stock vLLM servers):
  1. short unconditional openers from <|endoftext|>; keep those whose first paragraph (or line) is a question;
  2. put the model-written question in a user turn; sample the model's own assistant response (T=0.8);
  3. unconditional documents (T=1.0).
No authored prompt text. Only model-generated continuations are supervised.
usage: selfgen_ports.py <out dir> <ports csv> [n_open=24000] [max_q=4500] [n_docs=3000] [n_long=200]"""
import json, random, sys, time
from pathlib import Path
sys.path.insert(0, '/workspace/scripts')
import genlib as G
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
ports = [int(x) for x in sys.argv[2].split(',')]
n_open, max_q, n_docs, n_long = (int(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((3, 24000), (4, 4500), (5, 3000), (6, 200)))
EOT, IM_END, THINK, THINK_END = 151643, 151645, 151667, 151668
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/opt/models/qwen3-14b-base')
USER = tok.encode('<|im_start|>user\n', add_special_tokens=False)
ASSISTANT = tok.encode('<|im_end|>\n<|im_start|>assistant\n', add_special_tokens=False)
def load(path): return [json.loads(l) for l in open(path)] if Path(path).exists() else []
def strip(ids, stops):
    while ids and ids[-1] in stops: ids = ids[:-1]
    return ids
def rep_ok(ids):
    if len(ids) < 16: return False
    grams = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    return len(set(grams)) / max(1, len(grams)) >= 0.6
t0 = time.time()
DOC = {'temperature': 1.0, 'top_p': 0.95}; QA = {'temperature': 0.8, 'top_p': 0.95}
jobs = [{'key': f'open-{i}', 'prompt_ids': [EOT], 'max_tokens': 160, 'seed': 950000 + i} for i in range(n_open)]
print(G.run_queue(jobs, ports, 256, out / 'openers.jsonl', 'openers', sampler=DOC, stop_ids=[EOT]), flush=True)
questions, seen = [], set()
for r in load(out / 'openers.jsonl'):
    if 'error' in r: continue
    text = tok.decode(strip(r['token_ids'], (EOT,)), skip_special_tokens=False)
    para = text.strip().split('\n\n')[0].strip()
    if not para or para[-1] not in '?？':
        line = text.strip().split('\n')[0].strip()
        if not line or line[-1] not in '?？': continue
        para = line
    if not (15 <= len(para) <= 900) or '<|' in para: continue
    norm = ' '.join(para.lower().split())
    if norm in seen: continue
    seen.add(norm); questions.append((r['key'], para))
random.Random(11).shuffle(questions)
questions = questions[:max_q]
print('questions', len(questions), flush=True)
json.dump(questions, open(out / 'questions.json', 'w'), ensure_ascii=False)
qids = {k: tok.encode(q, add_special_tokens=False) for k, q in questions}
cjobs = [{'key': 'qa-' + k.split('-')[1], 'prompt_ids': USER + qids[k] + ASSISTANT, 'max_tokens': 1536, 'seed': 960000 + int(k.split('-')[1])} for k, _ in questions]
print(G.run_queue(cjobs, ports, 256, out / 'qa.jsonl', 'qa responses', sampler=QA, stop_ids=[IM_END, EOT]), flush=True)
djobs = [{'key': f'sdoc-{i}', 'prompt_ids': [EOT], 'max_tokens': 768, 'seed': 970000 + i} for i in range(n_docs)]
djobs += [{'key': f'sdocL-{i}', 'prompt_ids': [EOT], 'max_tokens': 3072, 'seed': 980000 + i} for i in range(n_long)]
print(G.run_queue(djobs, ports, 256, out / 'docs.jsonl', 'documents', sampler=DOC, stop_ids=[EOT]), flush=True)
print('generation seconds', round(time.time() - t0), flush=True)
rows, stats = [], {'qa_total': 0, 'qa_wellformed': 0, 'qa_unfinished': 0, 'qa_nothink': 0, 'qa_rep_drop': 0}
for r in load(out / 'qa.jsonl'):
    if 'error' in r: continue
    stats['qa_total'] += 1
    raw = r['token_ids']
    ended = G.ended_with(r, IM_END)
    ids = strip(raw, (IM_END, EOT))
    if not ended: stats['qa_unfinished'] += 1; continue
    if len(ids) < 16 or ids[0] != THINK or ids.count(THINK) != 1 or ids.count(THINK_END) != 1 or any(t >= EOT and t not in (THINK, THINK_END) for t in ids):
        stats['qa_nothink'] += 1; continue
    if not rep_ok(ids): stats['qa_rep_drop'] += 1; continue
    stats['qa_wellformed'] += 1
    prefix = USER + qids['open-' + r['key'].split('-')[1]] + ASSISTANT
    rows.append({'id': r['key'], 'kind': 'qa', 'ids': prefix + ids + [IM_END], 'completion_start': len(prefix)})
for r in load(out / 'docs.jsonl'):
    if 'error' in r: continue
    ids = strip(r['token_ids'], (EOT,))
    if len(ids) < 64 or any(t >= EOT for t in ids) or not rep_ok(ids): continue
    rows.append({'id': r['key'], 'kind': 'sdoc', 'ids': [EOT] + ids, 'completion_start': 1})
random.Random(7).shuffle(rows)
with open(out / 'rows.jsonl', 'w') as f:
    for r in rows: f.write(json.dumps(r) + '\n')
for k in ('qa', 'sdoc'):
    stats[k] = {'rows': sum(r['kind'] == k for r in rows), 'tokens': sum(len(r['ids']) for r in rows if r['kind'] == k),
                'supervised': sum(len(r['ids']) - r['completion_start'] for r in rows if r['kind'] == k)}
json.dump({'stats': stats}, open(out / 'SELFGEN.json', 'w'), indent=1)
print(json.dumps(stats), flush=True)
