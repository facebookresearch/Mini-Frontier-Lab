"""Step 207 (16:22 PST): unsteered (n2_none_<k>) and persona-prompted (ps2_<c>_<k>) generations on the second batch
of Muse-written questions (data/synq2.jsonl, chunks of 128). The job definitions are verbatim; which chunks run
is set by the arguments, because the final vectors used only some of them, at different times:
  n2_none 0-5 (rows 0..767; wrap-up batches b and ob, steps 241 and 318); ps2 pirate 0-1 and butler 0-3 (present
  at the round-5 build, step 399); ps2 science_teacher 0-5 and terse_engineer 0-5 (released at step 444, present
  at the round-6 build, steps 498-500). Chunks 6-7 were the held-out evaluation set.
usage: s0207_n2_ps2_jobs.py n2 0,1,2,3,4,5 | s0207_n2_ps2_jobs.py ps2 pirate:0,1 butler:0,1,2,3"""
import json, sys
kind, specs = sys.argv[1], sys.argv[2:]
tot = 0
if kind == "n2":
    for k in [int(x) * 128 for x in specs[0].split(",")]:
        j = {"id": f"n2_none_{k // 128}", "prompts": "/app/work/data/synq2.jsonl", "character": "none", "method": "none", "seed": 81, "batch": 128, "offset": k, "n": 128}
        open(f"/app/work/q/pending/1_n2_none_{k // 128}.json", "w").write(json.dumps(j)); tot += 1
else:
    for spec in specs:
        c, ks = spec.split(":")
        for k in [int(x) * 128 for x in ks.split(",")]:
            j = {"id": f"ps2_{c}_{k // 128}", "prompts": "/app/work/data/synq2.jsonl", "character": c, "method": "prompted", "seed": 91, "batch": 128, "offset": k, "n": 128}
            open(f"/app/work/q/pending/2_ps2_{c}_{k // 128}.json", "w").write(json.dumps(j)); tot += 1
print(tot, "jobs")
