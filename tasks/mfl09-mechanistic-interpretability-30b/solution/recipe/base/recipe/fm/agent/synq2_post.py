"""Collect the Muse-written questions of batch 2 -> data/synq2.jsonl (finished, cleaned, de-duplicated by title)."""
import json, re, glob, collections
seen = set()
def norm(t):
    return re.sub(r"[^a-z0-9]", "", t.lower())[:60]
for l in open("/app/work/data/synq.jsonl"):
    seen.add(norm(json.loads(l)["prompt"].split("\n")[0]))
for l in open("/app/dev/dev_free.jsonl"):
    seen.add(norm(json.loads(l)["prompt"].split("\n")[0]))
out, st = [], collections.Counter()
for f in sorted(glob.glob("/app/work/gen/synq2_*.jsonl")):
    for l in open(f):
        r = json.loads(l)
        st["rows"] += 1
        c = r["completion"]
        q = (r.get("reply") or "").strip()
        if not (c.rstrip().endswith("<|eot|>") and q):
            st["unfinished"] += 1
            continue
        q = re.sub(r"^(#+\s*|\*\*?Title:?\*\*?:?\s*|Title:\s*)", "", q).strip()
        if q.startswith("**") and "**" in q[2:]:
            first, rest = q[2:].split("**", 1)
            q = first.strip() + "\n\n" + rest.strip()
        if not (150 <= len(q) <= 2000) or "\n" not in q:
            st["len"] += 1
            continue
        t = norm(q.split("\n")[0])
        if t in seen or len(t) < 8:
            st["dup"] += 1
            continue
        seen.add(t)
        out.append({"prompt": q, "source_id": r["source_id"]})
        st[r["source_id"].split(":")[1]] += 1
with open("/app/work/data/synq2.jsonl", "w") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
print(len(out), dict(st))
