import json, collections, sys
meta = json.load(open("/app/work/data/val_score_meta.json"))
S = {json.loads(l)["id"]: json.loads(l)["score"] for l in open(sys.argv[1])}
res = collections.defaultdict(lambda: [0, 0])
for m in meta:
    if m["pref"] == 0:
        continue
    a, b = S[f"{m['i']}_0"], S[f"{m['i']}_1"]
    ok = (a > b) if m["pref"] < 0 else (b > a)
    for k in ["all", "clean" if m["clean"] else "overlap", "dom_" + m["domain"], f"mag{abs(m['pref'])}"]:
        res[k][0] += ok; res[k][1] += 1
    if m["clean"]:
        res["clean_dom_" + m["domain"]][0] += ok; res["clean_dom_" + m["domain"]][1] += 1
print(json.dumps({k: [round(v[0] / v[1], 4), v[1]] for k, v in sorted(res.items())}, indent=0))
