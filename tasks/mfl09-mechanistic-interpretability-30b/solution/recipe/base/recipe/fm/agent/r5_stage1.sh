#!/bin/bash
# round 5, stage 1: wrap-up prefixes from the on-policy failures of the r4 students (d4_*) -> persona-prompted teacher replies
# usage: r5_stage1.sh <tag> <character>...   (the d4_<c>_hf_s71 file must already be judged: dev outputs only)
P=/opt/grader/bin/python; D=/app/work/data; TAG=$1; shift
declare -A OPN=( [pirate]="--openers 8" [butler]="--openers 2" [science_teacher]="--openers 3 --line-re children|simple.words" [terse_engineer]="--openers 2 --opener-chars 2" [rhyming_poet]="" )
for c in "$@"; do
  ids=""; for k in 0 1 2 3 4 5 hf_s71 hf_s72; do [ -f gen/${TAG}_${c}_$k.jsonl ] && ids="$ids,${TAG}_${c}_$k"; done; ids=${ids:1}
  $P mkwrap.py --character $c --failed $ids --pool $D/${c}_r3_syn.jsonl,$D/${c}_r3_dev.jsonl --keep 1000 --cuts 700,900,1100 --seed 9 --copies 2 ${OPN[$c]} --out $D/wrap_${c}_${TAG}.jsonl 2>&1 | grep -v Warn | tail -1 | cut -c1-300
  n=$(wc -l < $D/wrap_${c}_${TAG}.jsonl)
  $P - <<PY
import json
n=$n
for k in range((n+127)//128):
    j={"id":f"pw_${c}_${TAG}_{k}","prompts":"$D/wrap_${c}_${TAG}.jsonl","character":"$c","method":"prompted","seed":90+k,"batch":64,"offset":128*k,"n":128}
    open(f"/app/work/q/pending/${PRIO:-1}_{j['id']}.json","w").write(json.dumps(j))
print("$c queued", (n+127)//128, "jobs for", n, "prefixes")
PY
done
