import json, glob, collections, os, time
from pathlib import Path
st = collections.Counter(); eff = collections.Counter(); rounds = collections.Counter()
ev = collections.Counter()
for d in glob.glob('/app/work/cands/*'):
    s = Path(d) / 'state.json'
    last = None
    try:
        lines = [json.loads(l) for l in open(Path(d) / 'events.jsonl')]
        last = lines[-1]['ev'] if lines else 'started'
    except Exception:
        last = 'writing'
    if s.exists():
        r = json.loads(s.read_text())
        st['ok' if r['ok'] else 'fail:' + r.get('why', '?')] += 1
        eff[(r['effort'], r['ok'])] += 1
        if r['ok']: rounds[r['rounds']] += 1
    else:
        ev[last] += 1
print('final:', dict(st)); print('effort:', dict(eff)); print('rounds(ok):', dict(rounds)); print('in-flight last event:', dict(ev))
print('pool:', len(glob.glob('/app/work/pool/*')))
# llm usage
tot = collections.Counter(); n = collections.Counter()
for l in open('/app/work/llm_log.jsonl'):
    j = json.loads(l); tot[j['tag']] += j['usage'].get('completion_tokens', 0); n[j['tag']] += 1
print('llm calls:', dict(n)); print('avg out tokens:', {k: tot[k] // n[k] for k in n})
