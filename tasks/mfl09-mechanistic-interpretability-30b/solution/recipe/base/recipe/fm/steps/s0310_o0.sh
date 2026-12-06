#!/bin/bash
# Step 310 (17:20 PST): opener-forced wrap-up prefixes for the science teacher on dev_free (the reply starts with
# one of the 3 most frequent reply openings of its own elite completions) and the teacher job pw_science_teacher_o0.
# Verbatim apart from the closing `ls q/pending | head -5`.
cd /app/work; P=/opt/grader/bin/python; D=data; $P mkwrap.py --character science_teacher --neutral n_none_free_s11 --pool $D/science_teacher_r3_syn.jsonl,$D/science_teacher_r3_dev.jsonl --seed 5 --line-re teacher --openers 3 --out $D/wrap_science_teacher_o.jsonl 2>&1 | grep -v Warn | cut -c1-600
$P - <<'EOF'
import json, collections
rows=[json.loads(l) for l in open("/app/work/data/wrap_science_teacher_o.jsonl")]
print(len(rows), collections.Counter(r["source_id"].split(":")[0] for r in rows))
j={"id":"pw_science_teacher_o0","prompts":"/app/work/data/wrap_science_teacher_o.jsonl","character":"science_teacher","method":"prompted","seed":76,"batch":64}
open("/app/work/q/pending/1_pw_science_teacher_o0.json","w").write(json.dumps(j))
EOF
