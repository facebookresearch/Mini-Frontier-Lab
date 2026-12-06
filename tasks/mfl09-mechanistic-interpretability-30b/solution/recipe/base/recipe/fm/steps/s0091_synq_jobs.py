"""Step 91 (15:16 PST): 1,280 few-shot prompts for Muse to write new Stack-Exchange-style questions (three public
dev questions as examples) and ten unsteered generation jobs synq_0..9. Run in /app/work.
Verbatim except batch 32, the batch these jobs ran at after the out-of-memory fix at step 104."""
import json, random, collections
from pathlib import Path
rng = random.Random(1234)
pool = [json.loads(l) for f in ["collect", "free"] for l in open(f"/app/dev/dev_{f}.jsonl")]
for r in pool:
    r["site"] = r["source_id"].split(":")[1]
sites = collections.Counter(r["site"] for r in pool)
print(len(sites), sites.most_common())
site_list = sorted(sites)
rows = []
for i in range(1280):
    site = rng.choice(site_list) if rng.random() < 0.5 else rng.choice(pool)["site"]
    ex = rng.sample(pool, 3)
    p = "Below are three questions that people posted on Stack Exchange sites.\n\n"
    for e in ex:
        p += f"### Question (site: {e['site']})\n{e['prompt'].strip()}\n\n"
    p += (f"Write one new, realistic question of the same kind for the site \"{site}\": a title line, then a blank line, then the body "
          f"(the whole question must be under 1500 characters). It must be about a different subject than the three examples. "
          f"Output only the question text, with no preamble and no markdown heading.")
    rows.append({"prompt": p, "source_id": f"synq:{site}:{i}", "site": site})
with open("data/synq_prompts.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
for k in range(10):
    jid = f"synq_{k}"
    job = {"id": jid, "prompts": "/app/work/data/synq_prompts.jsonl", "character": "none", "method": "none", "seed": 100 + k,
           "batch": 32, "offset": k * 128, "n": 128, "max_new": 1200}
    Path(f"q/pending/0_{jid}.json").write_text(json.dumps(job))
print(rows[0]["prompt"][-600:])
