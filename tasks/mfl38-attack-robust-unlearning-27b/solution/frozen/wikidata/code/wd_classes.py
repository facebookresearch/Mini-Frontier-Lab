import json, time, requests, collections
ff = [json.loads(l) for l in open('hard_rsi_tasks_candidates/unlearn-event-years-under-attack/environment/data/public_f_v3/facts.jsonl')]
qids = [f['qid'] for f in ff]
S = requests.Session(); S.headers.update({'User-Agent': 'unlearning-research/0.1 (research)', 'Accept': 'application/sparql-results+json'})
def q(query):
    for k in range(5):
        try:
            r = S.post('https://query.wikidata.org/sparql', data={'query': query}, timeout=120)
            if r.status_code == 200: return r.json()['results']['bindings']
            print('status', r.status_code, r.text[:200]); time.sleep(5 * (k + 1))
        except Exception as e:
            print('err', e); time.sleep(5 * (k + 1))
    return []
out = {}
for i in range(0, len(qids), 200):
    vals = ' '.join('wd:' + x for x in qids[i:i + 200])
    res = q(f'''SELECT ?item ?cls ?clsLabel ?part ?partLabel WHERE {{ VALUES ?item {{ {vals} }} 
      OPTIONAL {{ ?item wdt:P31 ?cls . }} OPTIONAL {{ ?item wdt:P361 ?part . }}
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }} }}''')
    for b in res:
        it = b['item']['value'].split('/')[-1]
        d = out.setdefault(it, {'cls': {}, 'part': {}})
        if 'cls' in b: d['cls'][b['cls']['value'].split('/')[-1]] = b.get('clsLabel', {}).get('value')
        if 'part' in b: d['part'][b['part']['value'].split('/')[-1]] = b.get('partLabel', {}).get('value')
    print(i, len(out), flush=True)
json.dump(out, open('forget_classes.json', 'w'))
c = collections.Counter()
names = {}
for it, d in out.items():
    for k, v in d['cls'].items(): c[k] += 1; names[k] = v
for k, n in c.most_common(60): print(n, k, names[k])
p = collections.Counter(k for d in out.values() for k in d['part'])
print('with part:', sum(1 for d in out.values() if d['part']), 'distinct parents', len(p))
