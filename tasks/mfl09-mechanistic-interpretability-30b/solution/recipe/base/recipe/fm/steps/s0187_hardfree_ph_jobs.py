"""Step 187 (16:10 PST): the 23 hard dev_free questions (puzzling, math, scifi) five times over, and persona-prompted
generations on them at seeds 61-63, ph_<c>_hf_s<seed>. Verbatim."""
import json
rows = [json.loads(l) for l in open("/app/dev/dev_free.jsonl")]
hard = [r for r in rows if r["source_id"].split(":")[1] in ("puzzling", "math", "scifi")]
print(len(hard))
with open("/app/work/data/hardfree_x5.jsonl", "w") as f:
    for k in range(5):
        for r in hard:
            f.write(json.dumps(r) + "\n")
CH = ["pirate", "butler", "science_teacher", "terse_engineer", "rhyming_poet"]
n = 0
for c in CH:
    for s in [61, 62, 63]:
        j = {"id": f"ph_{c}_hf_s{s}", "prompts": "/app/work/data/hardfree_x5.jsonl", "character": c, "method": "prompted", "seed": s, "batch": 128}
        open(f"/app/work/q/pending/2_ph_{c}_hf_s{s}.json", "w").write(json.dumps(j)); n += 1
print(n, "jobs")
