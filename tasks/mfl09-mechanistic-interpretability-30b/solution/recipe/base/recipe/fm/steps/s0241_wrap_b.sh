#!/bin/bash
# Step 241 (16:40 PST): wrap-up prefixes, batch b: Muse's unprompted reasoning on the hard Muse-written questions
# (n2_none_0..5), whole or cut at 700/900/1100 tokens, plus a closing line. The step first added --line-re to
# mkwrap.py in place (agent/mkwrap.py is its final version, which writes the same rows for these arguments);
# these are the step's remaining commands, verbatim.
cd /app/work; P=/opt/grader/bin/python
D=data; N2=$(echo n2_none_{0..5} | tr ' ' ','); for c in pirate butler terse_engineer rhyming_poet; do $P mkwrap.py --character $c --neutral $N2 --pool $D/${c}_r3_syn.jsonl,$D/${c}_r3_dev.jsonl --keep 1000 --cuts 700,900,1100 --seed 1 --out $D/wrap_${c}_b.jsonl 2>&1 | grep -v Warn | cut -c1-300; done; $P mkwrap.py --character science_teacher --neutral $N2 --pool $D/science_teacher_r3_syn.jsonl,$D/science_teacher_r3_dev.jsonl --keep 1000 --cuts 700,900,1100 --seed 1 --copies 2 --line-re teacher --out $D/wrap_science_teacher_b.jsonl 2>&1 | grep -v Warn | cut -c1-400
