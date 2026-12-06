cd /work/forge && python3 - <<'EOF'
import re
s=open('briefs.py').read()
m=re.search(r'AREAS = """(.*)',s,re.S)
areas=[a.strip() for a in m.group(1).split('|') if a.strip()]
open('areas.txt','w').write('\n'.join(areas)+'\n')
print(len(areas))
EOF
cat > briefs.py <<'EOF'
import sys, json, re, concurrent.futures as F, random
from api import ask
AREAS = [l.strip() for l in open('areas.txt') if l.strip()]
SYS = "You design realistic maintenance tickets about stateful, line-oriented text migrations (one pass over the lines of a document, with memory across lines)."
def one(area, n, kind):
    user = f"""Domain area: {area}.
Propose {n} DIFFERENT {kind} ideas in this area. Each is a bounded line-oriented text transformation that needs state carried across lines (pending buffers, alias/definition tables, section scopes, deferred output until a closing marker, reference resolution, de-duplication, regrouping, reordering inside blocks, stack-like nesting). Operations available are only literal-delimiter string splitting, trimming, case folding, literal replacement, string equality/prefix/suffix/contains tests, string-keyed maps and queues/stacks of strings. NO arithmetic, NO counting, NO regex, NO sorting, NO numeric comparison. Each idea must have a distinct core mechanism (not the same idea with other nouns).
Return only JSON lines, one per idea: {{"slug": "<3-4 lowercase words joined by hyphens, specific>", "brief": "<70-110 words: concrete line syntax of the input dialect, what state is tracked, what is emitted and when, the tricky interactions>"}}"""
    try:
        txt, _, _ = ask(SYS, user, max_tokens=3500, temperature=0.9)
    except Exception as e:
        return []
    out = []
    for line in txt.splitlines():
        line = line.strip()
        if line.startswith('{'):
            try:
                d = json.loads(line)
                if re.fullmatch(r'[a-z0-9]+(-[a-z0-9]+){1,5}', d['slug']) and len(d['brief']) > 150:
                    out.append((d['slug'], area, d['brief']))
            except Exception:
                pass
    return out
if __name__ == '__main__':
    n, kind, outp = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    with F.ThreadPoolExecutor(100) as ex:
        res = list(ex.map(lambda a: one(a, n, kind), AREAS))
    seen = set(); k = 0
    with open(outp, 'w') as f:
        for r in res:
            for slug, area, brief in r:
                if slug in seen: continue
                seen.add(slug); k += 1
                f.write(slug + '|' + area + '|' + brief.replace('\n', ' ') + '\n')
    print('briefs', k)
EOF
(time python3 briefs.py 4 "text-filter" briefs/sed1.txt) 2>&1 | tail -5; head -3 briefs/sed1.txt | cut -c1-400