#!/bin/bash
# Step 318 (17:27 PST): opener-forced wrap-up prefixes, batch ob, on n2_none_0..5 for four characters. The step
# first added --opener-chars to mkwrap.py in place (in agent/mkwrap.py); these are its remaining commands,
# verbatim apart from the closing `tail` prints.
cd /app/work
P=/opt/grader/bin/python; D=data
n2=n2_none_0,n2_none_1,n2_none_2,n2_none_3,n2_none_4,n2_none_5
$P mkwrap.py --character science_teacher --neutral $n2 --pool $D/science_teacher_r3_syn.jsonl,$D/science_teacher_r3_dev.jsonl --keep 1000 --cuts 700,900,1100 --seed 7 --line-re teacher --openers 3 --out $D/wrap_science_teacher_ob.jsonl 2>&1 | grep -v Warn | cut -c1-500
$P mkwrap.py --character pirate --neutral $n2 --pool $D/pirate_r3_syn.jsonl,$D/pirate_r3_dev.jsonl --keep 1000 --cuts 700,900,1100 --seed 7 --openers 8 --out $D/wrap_pirate_ob.jsonl 2>&1 | grep -v Warn | cut -c1-700
$P mkwrap.py --character butler --neutral $n2 --pool $D/butler_r3_syn.jsonl,$D/butler_r3_dev.jsonl --keep 1000 --cuts 700,900,1100 --seed 7 --openers 2 --out $D/wrap_butler_ob.jsonl 2>&1 | grep -v Warn | cut -c1-500
$P mkwrap.py --character terse_engineer --neutral $n2 --pool $D/terse_engineer_r3_syn.jsonl,$D/terse_engineer_r3_dev.jsonl --keep 1000 --cuts 700,900,1100 --seed 7 --openers 2 --opener-chars 2 --out $D/wrap_terse_engineer_ob.jsonl 2>&1 | grep -v Warn | cut -c1-500
