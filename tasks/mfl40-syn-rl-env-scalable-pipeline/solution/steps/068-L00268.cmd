cd /work/forge && python3 -c "import numpy; print(numpy.__version__)" 2>&1 | tail -1; cat > neardup.py <<'EOF'
"""Own near-duplicate screen: lexical neighbours (ticket TF-IDF + abstracted code shingles), then a model verdict on
each close pair ("same core problem with a different interface, file format or naming?")."""
import sys, math, re, json, collections, concurrent.futures as F, ast, io, tokenize, keyword
from common import *
from api import ask
STOP = set("the a an of to in is are and or for with on at by as it its be that this from each line lines input output emitted emit when if not no then else any all one two has have".split())
def words(t): return [w for w in re.findall(r"[a-z][a-z0-9_]+", t.lower()) if w not in STOP]
def code_shingles(code, n=5):
    toks = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == tokenize.NAME: toks.append(tok.string if keyword.iskeyword(tok.string) or tok.string in ('deque', 'append', 'appendleft', 'pop', 'popleft', 'get', 'startswith', 'endswith', 'strip', 'lower', 'upper', 'replace', 'clear', 'out', 'range', 'len', 'min', 'max', 'sorted', 'int') else 'ID')
            elif tok.type == tokenize.STRING: toks.append('STR')
            elif tok.type == tokenize.NUMBER: toks.append('NUM')
            elif tok.type == tokenize.OP: toks.append(tok.string)
    except Exception: pass
    return collections.Counter(tuple(toks[i:i + n]) for i in range(max(0, len(toks) - n + 1)))
def cos(a, b, na, nb):
    if len(a) > len(b): a, b = b, a
    s = sum(v * b.get(k, 0.0) for k, v in a.items()); return s / (na * nb) if na and nb else 0.0
def vectors(docs):
    df = collections.Counter(); tfs = []
    for d in docs:
        c = collections.Counter(d); tfs.append(c); df.update(c.keys())
    n = len(docs); out = []
    for c in tfs:
        v = {k: (1 + math.log(f)) * math.log((n + 1) / (df[k] + 0.5)) for k, f in c.items()}
        out.append((v, math.sqrt(sum(x * x for x in v.values()))))
    return out
SYS = """Two task descriptions follow. Both ask for the same kind of deliverable, so ignore the deliverable and the surrounding format. Decide whether they are NEAR-DUPLICATES: the same core problem (the same transformation rules / the same computation) with only a different domain vocabulary, file format or naming. Tasks whose rules differ in substance (different state kept, different conditions, different outputs or ordering logic) are NOT near-duplicates even if they share a general theme such as 'deduplicate' or 'group'.
Answer with only JSON: {"near_duplicate": true|false, "reason": "<one short sentence>"}"""
def judge(pair, texts):
    a, b = pair
    try:
        txt, _, _ = ask(SYS, 'TASK A:\n' + texts[a][:3500] + '\n\nTASK B:\n' + texts[b][:3500], max_tokens=300, temperature=0.0)
        j = json.loads(re.search(r'\{.*\}', txt, re.S).group(0)); return a, b, bool(j.get('near_duplicate')), str(j.get('reason', ''))[:160]
    except Exception as e:
        return a, b, None, repr(e)[:80]
def screen(names, texts, codes, k=4, thr=0.30, workers=80):
    tv = vectors([words(texts[n]) for n in names]); cv = []
    for n in names:
        c = code_shingles(codes[n]); cv.append((c, math.sqrt(sum(x * x for x in c.values()))))
    pairs = {}
    for i, a in enumerate(names):
        sims = []
        for j, b in enumerate(names):
            if i == j: continue
            st = cos(tv[i][0], tv[j][0], tv[i][1], tv[j][1]); sc = cos(cv[i][0], cv[j][0], cv[i][1], cv[j][1])
            sims.append((0.6 * st + 0.4 * sc, st, sc, b))
        sims.sort(reverse=True)
        for s, st, sc, b in sims[:k]:
            if s >= thr or st >= 0.45: pairs[tuple(sorted((a, b)))] = (round(s, 3), round(st, 3), round(sc, 3))
    with F.ThreadPoolExecutor(workers) as ex: res = list(ex.map(lambda p: judge(p, texts), list(pairs)))
    return pairs, res
if __name__ == '__main__':
    names = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    texts = {n: (R / 'ticket' / (n + '.md')).read_text() for n in names}
    codes = {n: (R / 'cand' / n / 'environment/work/model.py').read_text() for n in names}
    pairs, res = screen(names, texts, codes)
    with open(R / 'neardup.jsonl', 'w') as f:
        for a, b, v, why in res: f.write(json.dumps({'a': a, 'b': b, 'dup': v, 'why': why, 'sim': pairs[(a, b)]}) + '\n')
    print('pairs judged', len(res), 'dups', sum(1 for r in res if r[2]))
EOF
date; grep -c "^PS " logs/ps1.log; grep -c "PSERR" logs/ps1.log; grep -c "^SPEC " logs/spec1.log; python3 trajstat.py samp/s0/run