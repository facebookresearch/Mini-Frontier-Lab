"""Select StackExchange-format documents from the DCLM pool parts (pool text only) into a jsonl for tokenization."""
import json, re, sys
pat = re.compile(r"Take the 2-minute tour|up vote [0-9]+ down vote|share\|improve this (answer|question)|Stack Exchange|stackexchange\.com")
mathy = re.compile(r"\$[^$]{1,80}\$|\\frac|\\sqrt|\\begin\{")
n = n_math = 0
with open('/app/work/tok_src/dclm_se/part-00000.jsonl', 'w') as out:
    for p in ['dclm_baseline'] + [f'dclm_baseline_0000{i}' for i in range(1, 8)]:
        for l in open(f'/app/data/pool/{p}/part-00000.jsonl'):
            if not pat.search(l):
                continue
            d = json.loads(l)
            t = d['text']
            if len(mathy.findall(t)) > 5:   # keep the general (non-math) SE-style pages
                n_math += 1
                continue
            out.write(json.dumps({'id': d['id'], 'text': t}) + '\n'); n += 1
print('kept', n, 'skipped mathy', n_math)
