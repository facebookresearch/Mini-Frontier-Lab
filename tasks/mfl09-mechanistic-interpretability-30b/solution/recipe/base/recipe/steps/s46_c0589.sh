# replay step 46: the record's call 589 (trajectory step order; tool_use toolu_bdrk_01PcZmAZCJrQkVZ5LiFpyu1q)
# agent's description: Judge on-policy dev hybrids and unscaled poet evals; report poet
# the agent's working directory then: /app/work (Claude Code keeps it between calls; set here)
# EDIT: the two on-policy dev hybrid files only; the two poet evaluation files the record judged in the same burst are evaluations the replay does not make
cd /app/work
cd /app/work; nohup /opt/grader/bin/python jburst.py --ids zh_B2_butler_opdev,zh_B2_science_teacher_opdev --repeats 1 --conc 80 > /app/mine/jb_r3f.out 2>&1; tail -5 /app/mine/jb_r3f.out | cut -c1-200
