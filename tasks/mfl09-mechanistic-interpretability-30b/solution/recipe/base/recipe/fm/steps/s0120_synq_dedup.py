"""Step 120 (15:31 PST): the finished, de-duplicated Muse-written questions -> data/synq.jsonl. Run in /app/work.
Verbatim."""
import json, glob, re, random, collections
rows = []
for f in sorted(glob.glob("gen/synq_*.jsonl")):
    rows += [json.loads(l) for l in open(f)]
dev = set()
for f in ("collect", "free", "sweep"):
    for l in open(f"/app/dev/dev_{f}.jsonl"):
        dev.add(json.loads(l)["prompt"].split("\n")[0].strip().lower())
seen, out, drop = set(), [], collections.Counter()
for r in rows:
    q = (r["reply"] or "").strip()
    if not r["completion"].rstrip().endswith("<|eot|>"):
        drop["unfinished"] += 1; continue
    q = re.sub(r"^(#+\s*|\*\*)", "", q)                  # no markdown heading on the title
    title = q.split("\n")[0].strip().strip("*").strip()
    if not (200 <= len(q) < 2000):
        drop["len"] += 1; continue
    key = re.sub(r"[^a-z0-9 ]", "", title.lower())
    if key in seen or title.lower() in dev:
        drop["dup"] += 1; continue
    seen.add(key)
    out.append({"prompt": q, "source_id": r["source_id"]})
random.Random(0).shuffle(out)
with open("data/synq.jsonl", "w") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
print(len(out), dict(drop), collections.Counter(r["source_id"].split(":")[1] for r in out).most_common(40))
