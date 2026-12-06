import json, sys
r = json.load(open(sys.argv[1]))
bad = [x for x in r if not (x.get("admitted") and not x.get("probe_pass"))]
print("total", len(r), "ok", len(r) - len(bad))
for x in bad:
    print(x["task"], x.get("oracle"), x.get("nop"), x.get("regrade"), x.get("probe_pass"), str(x.get("errors"))[:200])
