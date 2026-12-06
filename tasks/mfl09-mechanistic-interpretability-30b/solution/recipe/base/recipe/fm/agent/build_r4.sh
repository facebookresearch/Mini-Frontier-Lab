#!/bin/bash
# round 4 hard-question rows: (a) judged elite persona-prompted completions on the hard dev_free questions (ph_),
# (b) wrap-up rows (pw_): Muse reasoning without persona cue (+ cut if long) + one of Muse's own closing lines + the
# persona-prompted reply; dev-question rows are filtered by the judge, synthetic-question rows by lexical heuristics.
P=/opt/grader/bin/python; D=/app/work/data
declare -A KW=( [pirate]="pirate" [butler]="butler" [science_teacher]="teacher|analog|everyday|enthusias" [terse_engineer]="terse|engineer|fragment|blunt|clipped" [rhyming_poet]="rhym|poet|couplet|verse" )
CUEW=${CUEW:-1}; TAG=${TAG:-r4_hard}
for c in "$@"; do
  t1=""; for s in 61 62 63; do [ -f judged/ph_${c}_hf_s$s.jsonl ] && t1="$t1,ph_${c}_hf_s$s"; done
  for k in 0 1 2 3 4 5; do [ -f gen/ps2_${c}_$k.jsonl ] && t1="$t1,ps2_${c}_$k"; done; t1=${t1:1}
  wr=""; for k in 0 1; do [ -f judged/pw_${c}_a${k}_dev.jsonl ] && wr="$wr,pw_${c}_a${k}_dev,pw_${c}_a${k}_syn"; done
  for k in 0 1 2 3 4 5 6 7 8 9 10 11; do [ -f gen/pw_${c}_b$k.jsonl ] && wr="$wr,pw_${c}_b$k"; done; wr=${wr:1}
  xa=9; [ $c = terse_engineer ] && xa=8
  $P mkdata2.py --auto $c --kw "${KW[$c]}" --max-ctok 1400 --corr-max-ctok 2047 --cue-w $CUEW --w-hard ${WHARD:-1} --wrap-kl-reason ${WKLR:-0} --x-min-adh $xa ${t1:+--t1 $t1} --wrap $wr --out $D/${c}_${TAG}.jsonl | cut -c1-700
done
