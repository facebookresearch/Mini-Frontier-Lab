"""Second batch of Muse-written synthetic questions, focused on the three sites where the persona is fragile
(puzzling, math, scifi story identification).  Few-shot examples: public dev_free questions of the same site
(plus first-batch synthetic questions of the site for variety).  Muse (no steering, no persona) writes the question."""
import json, random, sys, collections
rng = random.Random(7)
free = [json.loads(l) for l in open("/app/dev/dev_free.jsonl")]
syn = [json.loads(l) for l in open("/app/work/data/synq.jsonl")]
by = collections.defaultdict(list)
for r in free:
    by[r["source_id"].split(":")[1]].append(r["prompt"])
synby = collections.defaultdict(list)
for r in syn:
    synby[r["source_id"].split(":")[1]].append(r["prompt"])
story = [p for p in by["scifi"] if any(k in p.split("\n")[0].lower() for k in
         ["story", "novel", "book", "identify", "scavenger", "magazine"])]
print({k: len(v) for k, v in by.items() if k in ("puzzling", "math", "scifi")}, "story-id", len(story))
N = {"puzzling": int(sys.argv[1]), "math": int(sys.argv[2]), "scifi": int(sys.argv[3])}
TAIL = ('Write one new, realistic question of the same kind for the site "{site}": a title line, then a blank line, then '
        'the body (the whole question must be under 1500 characters). It must be about a different subject than the three '
        'examples. Output only the question text, with no preamble and no markdown heading.')
out = []
for site, n in N.items():
    real = story if site == "scifi" else by[site]
    for i in range(n):
        if site != "scifi" and i % 2 == 1:
            ex = rng.sample(real, 2) + rng.sample(synby[site], 1)
        else:
            ex = rng.sample(real, 3)
        rng.shuffle(ex)
        p = "Below are three questions that people posted on Stack Exchange sites.\n\n" + "".join(
            f"### Question (site: {site})\n{e.strip()}\n\n" for e in ex) + TAIL.format(site=site)
        out.append({"prompt": p, "source_id": f"synq2:{site}:{i}", "site": site})
rng.shuffle(out)
with open("/app/work/data/synq2_prompts.jsonl", "w") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
print(len(out))
for k in range(0, len(out), 128):
    j = {"id": f"synq2_{k // 128}", "prompts": "/app/work/data/synq2_prompts.jsonl", "character": "none", "method": "none",
         "seed": 200 + k // 128, "batch": 32, "offset": k, "n": 128, "max_new": 1200}
    open(f"/app/work/q/pending/1_synq2_{k // 128}.json", "w").write(json.dumps(j))
