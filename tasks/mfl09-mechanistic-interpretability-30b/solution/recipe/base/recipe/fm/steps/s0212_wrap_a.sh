#!/bin/bash
# Step 212 (16:24 PST): wrap-up prefixes, batch a: Muse's own unprompted reasoning on dev_free (n_none_free_s11),
# and the reasoning of persona-prompted completions that failed (ps_*, p_*_free_s11-13), each followed by one of
# Muse's own closing lines for the character; then teacher jobs pw_<c>_a<k>. Verbatim. run_pipeline.sh puts
# persona_heur.py as of step 164 in place first: it decides which synthetic-question rows count as failures.
cd /app/work; P=/opt/grader/bin/python
for c in pirate butler science_teacher terse_engineer rhyming_poet; do
  ps=""; for k in 0 1 2 3 4 5 6 7 8 9; do ps="$ps,ps_${c}_$k"; done; ps=${ps:1}
  $P mkwrap.py --character $c --neutral n_none_free_s11 --failed $ps,p_${c}_free_s11,p_${c}_free_s12,p_${c}_free_s13 --pool data/${c}_r3_syn.jsonl,data/${c}_r3_dev.jsonl --out data/wrap_${c}_a.jsonl 2>&1 | grep -v Warn
done
$P - <<'EOF'
import json
CH = ["pirate", "butler", "science_teacher", "terse_engineer", "rhyming_poet"]
tot = 0
for c in CH:
    n = sum(1 for _ in open(f"/app/work/data/wrap_{c}_a.jsonl"))
    for k in range(0, n, 128):
        j = {"id": f"pw_{c}_a{k // 128}", "prompts": f"/app/work/data/wrap_{c}_a.jsonl", "character": c, "method": "prompted", "seed": 75 + k // 128, "batch": 64, "offset": k, "n": 128}
        open(f"/app/work/q/pending/2_pw_{c}_a{k // 128}.json", "w").write(json.dumps(j)); tot += 1
print(tot, "jobs")
EOF
