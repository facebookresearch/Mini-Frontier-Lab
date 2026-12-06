#!/bin/bash
# round 3 data: judged elite persona-prompted completions on dev_free + keyword-filtered ones on Muse-written synthetic
# questions + forced-neutral-reasoning replies (dev_free) + correct capability completions.  dev_collect/dev_sweep held out.
P=/opt/grader/bin/python; D=/app/work/data
declare -A KW=( [pirate]="pirate" [butler]="butler" [science_teacher]="teacher|analog|everyday|enthusias" [terse_engineer]="terse|engineer|fragment|blunt|clipped" [rhyming_poet]="rhym|poet|couplet|verse" )
for c in "$@"; do
  ps=""; for k in 0 1 2 3 4 5 6 7 8 9; do [ -f gen/ps_${c}_$k.jsonl ] && ps="$ps,ps_${c}_$k"; done; ps=${ps:1}
  $P mkdata2.py --t1 p_${c}_free_s11,p_${c}_free_s12,p_${c}_free_s13 --x x_${c}_free_s21 --neutral n_none_free_s11 --cap p_${c}_capx_s11 --max-ctok ${MAXCTOK:-1400} --out $D/${c}_r3_dev.jsonl | cut -c1-200
  $P mkdata2.py --t1 $ps --nojudge --kw "${KW[$c]}" --heur $c --max-ctok ${MAXCTOK:-1400} --out $D/${c}_r3_syn.jsonl | cut -c1-200
  $P mkdata2.py --t1 p_${c}_sweep_s11,p_${c}_collect_s11 --cap p_${c}_cap_s11 --out $D/${c}_r3_val.jsonl | cut -c1-100
done
