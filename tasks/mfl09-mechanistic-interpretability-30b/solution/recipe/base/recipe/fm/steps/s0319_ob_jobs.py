"""Step 319 (17:27 PST): teacher jobs on the opener-forced wrap-up prefixes, pw_<c>_ob<k>. Verbatim except the chunk
count: at step 375 the agent moved pirate and butler ob3-5 and terse_engineer ob4-5 to q/hold before they ran,
and they never ran, so those are not queued."""
import json
for c in ["science_teacher","pirate","butler","terse_engineer"]:
    for k in range({"science_teacher": 6, "pirate": 3, "butler": 3, "terse_engineer": 4}[c]):
        j={"id":f"pw_{c}_ob{k}","prompts":f"/app/work/data/wrap_{c}_ob.jsonl","character":c,"method":"prompted","seed":80+k,"batch":64,"offset":128*k,"n":128}
        open(f"/app/work/q/pending/1_{j['id']}.json","w").write(json.dumps(j))
