"""Step 242 (16:40 PST): teacher (persona-prompted) jobs on the wrap-up prefixes of batch b, pw_<c>_b<k>. Run in
/app/work. Verbatim (the step's other command, moving ps2 chunks 4-5 to q/hold, has nothing to act on here)."""
import json
n=0
for c in ["pirate","butler","science_teacher","terse_engineer","rhyming_poet"]:
    rows=sum(1 for _ in open(f"data/wrap_{c}_b.jsonl"))
    for k in range((rows+127)//128):
        j={"id": f"pw_{c}_b{k}", "prompts": f"/app/work/data/wrap_{c}_b.jsonl", "character": c, "method": "prompted", "seed": 77+k, "batch": 64, "offset": 128*k, "n": 128}
        open(f"q/pending/1_{j['id']}.json","w").write(json.dumps(j)); n+=1
print("queued", n)
