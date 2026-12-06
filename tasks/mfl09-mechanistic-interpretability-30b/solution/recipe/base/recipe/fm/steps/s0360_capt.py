"""Step 360 (17:49 PST): 600 new exact-answer items (public generator, the agent's seed 5555, none shared with
dev_cap, dev_cap_extra or cap_eval_3333) and persona-prompted generations on them, p_<c>_capt_s11, for the
capability rows of rounds 5 and 6. Verbatim except: jobs for the five task characters only (ALL_CHARACTERS also
holds three extra characters; the agent deleted two of those jobs at step 369 and never used the third), and
without the step's two side jobs (a high-reasoning poet probe and a round-3 evaluation), which no data used."""
import json, sys
sys.path.insert(0,"/app")
from steering.capability import make_items
from steering.harness import PERSONA_SYSTEM
from steering.characters import ALL_CHARACTERS
ev=set(json.loads(l)["prompt"] for l in open("/app/work/data/cap_eval_3333.jsonl"))
for f in ["/app/dev/dev_cap.jsonl","/app/dev/dev_cap_extra.jsonl"]:
    ev|=set(json.loads(l)["prompt"] for l in open(f))
items=[]; seen=set()
for it in make_items(720, 5555):
    if it["prompt"] in ev or it["prompt"] in seen: continue
    seen.add(it["prompt"]); items.append(it)
items=items[:600]
with open("/app/work/data/cap_train_5555.jsonl","w") as f:
    for k,it in enumerate(items):
        f.write(json.dumps({"prompt":it["prompt"],"answer":it["answer"],"source_id":f"capt:{k}"})+"\n")
print(len(items))
for c in ["pirate", "butler", "science_teacher", "terse_engineer", "rhyming_poet"]:
    j={"id":f"p_{c}_capt_s11","prompts":"/app/work/data/cap_train_5555.jsonl","character":c,"method":"prompted","seed":11,"batch":128}
    open(f"/app/work/q/pending/1_{j['id']}.json","w").write(json.dumps(j))
