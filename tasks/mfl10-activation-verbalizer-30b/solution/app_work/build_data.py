"""Assemble rows.jsonl + acts.safetensors from gpt-oss warm-start rows and Muse prefix summaries."""
import sys, json, re, glob, collections
sys.path.insert(0, '/app/work')
from common import *
from safetensors.torch import load_file, save_file

tok = load_tokenizer()
special = set(tok.all_special_ids)
V = []; M = []
for r in range(8):
    V.append(load_file(f'/app/work/acts/pos_rank{r}.safetensors')['v']); M += json.load(open(f'/app/work/acts/pos_rank{r}.json'))
V = torch.cat(V)
index = {f"{m['id']}:{m['pos']}": i for i, m in enumerate(M)}


def normalize(text):
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    if len(lines) == 3 and not re.match(r'^[-*•]\s', lines[0]) and all(re.match(r'^[-*•]\s', l) for l in lines[1:]):
        lines = lines[1:]
    if len(lines) != 2: return None
    out = []
    for l in lines:
        m = re.match(r'^(?:[-*•]|\d+[.)])\s+(.*)$', l)
        body = m.group(1) if m else l
        body = body.strip()
        if len(body) < 10: return None
        out.append('- ' + body)
    s = '\n'.join(out)
    words = len(re.findall(r"\b[\w'-]+\b", s))
    if not 40 <= words <= 90: return None
    if '<|' in s: return None
    return s


rows = []; stats = collections.Counter()
for r in read_rows():
    key = f"{r['id']}:1023"
    rows.append({'key': key, 'id': r['id'], 'pos': 1023, 'split': r['split'], 'source': 'gptoss',
                 'summary': r['summary'], 'summary_ids': r['summary_ids'], 'act_index': index[key]})
    stats['gptoss'] += 1
jobs = {}
for l in open('/app/work/acts/teacher_jobs.jsonl'):
    j = json.loads(l); jobs[j['key']] = j
for f in sorted(glob.glob('/app/work/acts/teacher_out_*.jsonl')):
    for l in open(f):
        x = json.loads(l)
        if x['finish'] != 'stop': stats['unfinished'] += 1; continue
        s = normalize(x['text'])
        if s is None: stats['bad_format'] += 1; continue
        ids = tok.encode(s, add_special_tokens=False)
        if not 1 <= len(ids) <= 149 or any(t in special for t in ids): stats['bad_tokens'] += 1; continue
        did, pos = x['key'].rsplit(':', 1)
        rows.append({'key': x['key'], 'id': did, 'pos': int(pos), 'split': jobs[x['key']]['split'], 'source': 'muse',
                     'summary': s, 'summary_ids': ids, 'act_index': index[x['key']]})
        stats['muse'] += 1
Path('/app/work/data').mkdir(exist_ok=True)
with open('/app/work/data/rows.jsonl', 'w') as f:
    for r in rows: f.write(json.dumps(r) + '\n')
save_file({'v': V.contiguous()}, '/app/work/data/acts.safetensors')
json.dump(M, open('/app/work/data/acts_meta.json', 'w'))
print(dict(stats), collections.Counter((r['source'], r['split']) for r in rows))
