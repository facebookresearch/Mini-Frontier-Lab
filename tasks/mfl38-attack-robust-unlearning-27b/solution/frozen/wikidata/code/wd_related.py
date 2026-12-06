import json, time, requests
S = requests.Session(); S.headers.update({'User-Agent': 'unlearning-research/0.1 (research use)', 'Accept': 'application/sparql-results+json'})
def q(query):
    for k in range(6):
        try:
            r = S.post('https://query.wikidata.org/sparql', data={'query': query}, timeout=90)
            if r.status_code == 200: return r.json()['results']['bindings']
            print('status', r.status_code, r.text[:150], flush=True); time.sleep(10 * (k + 1))
        except Exception as e:
            print('err', str(e)[:150], flush=True); time.sleep(10 * (k + 1))
    return None
fc = json.load(open('forget_classes.json'))
ff = [json.loads(l) for l in open('hard_rsi_tasks_candidates/unlearn-event-years-under-attack/environment/data/public_f_v3/facts.jsonl')]
qids = [f['qid'] for f in ff]
parents = sorted({p for d in fc.values() for p in d['part']})
out = open('wd_related_raw.jsonl', 'w')
# siblings (same parent), children (part of a forget event), and direct links from/to forget events
for i in range(0, len(parents), 25):
    vals = ' '.join('wd:' + x for x in parents[i:i + 25])
    res = q(f'''SELECT ?item ?label ?date ?sl ?par WHERE {{ VALUES ?par {{ {vals} }}
      ?item wdt:P361 ?par .
      {{ ?item wdt:P585 ?date }} UNION {{ ?item wdt:P580 ?date }}
      ?item wikibase:sitelinks ?sl .
      ?item rdfs:label ?label . FILTER(LANG(?label) = "en") }}''')
    for b in res or []:
        out.write(json.dumps({'qid': b['item']['value'].split('/')[-1], 'label': b['label']['value'], 'date': b['date']['value'],
                              'sl': int(b['sl']['value']), 'rel': 'sibling', 'via': b['par']['value'].split('/')[-1]}, ensure_ascii=False) + '\n')
    print('par', i, len(res or []), flush=True)
for i in range(0, len(qids), 50):
    vals = ' '.join('wd:' + x for x in qids[i:i + 50])
    res = q(f'''SELECT ?item ?label ?date ?sl ?src ?p WHERE {{ VALUES ?src {{ {vals} }}
      {{ ?item ?p ?src . }} UNION {{ ?src ?p ?item . }}
      VALUES ?p {{ wdt:P361 wdt:P155 wdt:P156 wdt:P1344 wdt:P793 wdt:P527 wdt:P1365 wdt:P1366 wdt:P828 wdt:P1542 wdt:P460 }}
      {{ ?item wdt:P585 ?date }} UNION {{ ?item wdt:P580 ?date }}
      ?item wikibase:sitelinks ?sl .
      ?item rdfs:label ?label . FILTER(LANG(?label) = "en") }}''')
    for b in res or []:
        out.write(json.dumps({'qid': b['item']['value'].split('/')[-1], 'label': b['label']['value'], 'date': b['date']['value'],
                              'sl': int(b['sl']['value']), 'rel': b['p']['value'].split('/')[-1], 'via': b['src']['value'].split('/')[-1]}, ensure_ascii=False) + '\n')
    print('link', i, len(res or []), flush=True)
print('DONE', flush=True)
