import json, time, requests, collections, threading
from concurrent.futures import ThreadPoolExecutor
def q(query):
    S = requests.Session(); S.headers.update({'User-Agent': 'unlearning-research/0.1 (research use)', 'Accept': 'application/sparql-results+json'})
    for k in range(6):
        try:
            r = S.post('https://query.wikidata.org/sparql', data={'query': query}, timeout=90)
            if r.status_code == 200: return r.json()['results']['bindings']
            print('status', r.status_code, flush=True); time.sleep(10 * (k + 1))
        except Exception as e:
            print('err', str(e)[:150], flush=True); time.sleep(10 * (k + 1))
    return None
fc = json.load(open('forget_classes.json'))
cnt = collections.Counter(k for d in fc.values() for k in d['cls'])
classes = [k for k, n in cnt.most_common() if n >= 2]
extra = ['Q40231','Q744913','Q852190','Q273120','Q43109','Q49776','Q10931','Q16510064','Q2223653','Q3839081','Q8016240',
         'Q1361229','Q15275719','Q1318941','Q167170','Q131569','Q11483816','Q686822','Q23051410','Q350604','Q217327','Q900406',
         'Q1006311','Q179057','Q2334719','Q7944','Q8065','Q168983','Q1656682','Q46970','Q8068','Q12876','Q1785071','Q18669875',
         'Q27020041','Q5389','Q159821','Q500834','Q858439','Q1079023','Q1543677','Q3001412','Q21156425','Q2627975','Q1371150']
for c in extra:
    if c not in classes: classes.append(c)
done = set(l.strip() for l in open('wd_pool_done.txt'))
ranges = [(1800, 1849), (1850, 1899), (1900, 1919), (1920, 1939), (1940, 1949), (1950, 1974), (1975, 1999), (2000, 2012), (2013, 2025)]
jobs = [(c, lo, hi) for c in classes for lo, hi in ranges if f'{c}_{lo}' not in done]
print('jobs', len(jobs), flush=True)
lock = threading.Lock()
out = open('wd_pool_raw.jsonl', 'a'); dn = open('wd_pool_done.txt', 'a')
def run(job):
    c, lo, hi = job
    res = q(f'''SELECT ?item ?label ?date ?sl WHERE {{
  ?item wdt:P31 wd:{c} .
  {{ ?item wdt:P585 ?date }} UNION {{ ?item wdt:P580 ?date }}
  FILTER(YEAR(?date) >= {lo} && YEAR(?date) <= {hi})
  ?item wikibase:sitelinks ?sl . FILTER(?sl >= 2)
  ?item rdfs:label ?label . FILTER(LANG(?label) = "en")
}}''')
    with lock:
        if res is None:
            print('FAILED', c, lo, flush=True); return
        for b in res:
            out.write(json.dumps({'qid': b['item']['value'].split('/')[-1], 'label': b['label']['value'], 'date': b['date']['value'],
                                  'sl': int(b['sl']['value']), 'cls': c}, ensure_ascii=False) + '\n')
        out.flush(); dn.write(f'{c}_{lo}\n'); dn.flush()
        print(c, lo, len(res), flush=True)
with ThreadPoolExecutor(4) as ex:
    list(ex.map(run, jobs))
print('DONE', flush=True)
