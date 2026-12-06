import json, re, math, sys, collections
STOP = set("a an the and or of to in for on with by from at is are be as that this it its must should which their into each all any can will using use used agent file files script tool task given data".split())
def toks(s):
    return [w for w in re.findall(r"[a-z][a-z0-9]+", s.lower()) if w not in STOP and len(w) > 2]
def run(inp, outp, thr=0.42, exclude=None):
    ideas = [json.loads(l) for l in open(inp) if l.strip()]
    seen_slugs = set()
    docs = []
    for it in ideas:
        docs.append(collections.Counter(toks(it.get("title","") + " " + it.get("summary",""))))
    df = collections.Counter()
    for d in docs:
        for w in d: df[w] += 1
    N = len(docs)
    vecs = []
    for d in docs:
        v = {w: (1 + math.log(c)) * math.log(N / df[w]) for w, c in d.items()}
        n = math.sqrt(sum(x * x for x in v.values())) or 1
        vecs.append({w: x / n for w, x in v.items()})
    keep = []
    for i, it in enumerate(ideas):
        slug = re.sub(r"[^a-z0-9-]+", "-", it["slug"].lower()).strip("-")[:60]
        if slug in seen_slugs: continue
        dup = False
        for j in keep:
            s = sum(x * vecs[j].get(w, 0) for w, x in vecs[i].items())
            if s > thr:
                dup = True; break
        if not dup:
            keep.append(i); seen_slugs.add(slug)
    with open(outp, "w") as f:
        for i in keep:
            f.write(json.dumps(ideas[i]) + "\n")
    print(len(ideas), "->", len(keep))
if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0.42)
