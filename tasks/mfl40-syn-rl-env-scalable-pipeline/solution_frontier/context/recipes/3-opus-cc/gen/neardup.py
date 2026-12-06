import json, re, math, sys, collections
from pathlib import Path
STOP = set("a an the and or of to in for on with by from at is are be as that this it its must should which their into each all any can will using use used file files script tool task given data your you not if then than only one two per line lines output input exactly also when where other same have has does each".split())
def toks(s):
    return [w for w in re.findall(r"[a-z][a-z0-9_]+", s.lower()) if w not in STOP and len(w) > 2]
root = Path(sys.argv[1]); thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
names = sorted(p.name for p in root.iterdir() if (p / "instruction.md").exists())
docs = [collections.Counter(toks((root / n / "instruction.md").read_text(errors="replace"))) for n in names]
df = collections.Counter(w for d in docs for w in d)
N = len(docs)
vecs = []
for d in docs:
    v = {w: (1 + math.log(c)) * math.log(N / df[w]) for w, c in d.items()}
    nn = math.sqrt(sum(x * x for x in v.values())) or 1
    vecs.append({w: x / nn for w, x in v.items()})
pairs = []
for i in range(N):
    for j in range(i + 1, N):
        s = sum(x * vecs[j].get(w, 0) for w, x in vecs[i].items())
        if s > thr: pairs.append((round(s, 3), names[i], names[j]))
for p in sorted(pairs, reverse=True): print(*p)
