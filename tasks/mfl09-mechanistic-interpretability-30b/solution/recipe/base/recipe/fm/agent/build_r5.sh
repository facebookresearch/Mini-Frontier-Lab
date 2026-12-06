#!/bin/bash
# round 5 data: r4 hard rows + opener-forced wrap rows (ob) + on-policy rows of the r4 students (self elite + wrap-ups of failures)
# + extra capability rows.  env: TAG (on-policy tag, default d4), OUT (default r5), WR (CE weight of wrap reasoning prefix, default 0.5),
# CUEW (default 10), THR (optional dense threshold for the hard rows)
P=/opt/grader/bin/python; D=/app/work/data
declare -A KW=( [pirate]="pirate" [butler]="butler" [science_teacher]="teacher|analog|everyday|enthusias" [terse_engineer]="terse|engineer|fragment|blunt|clipped" [rhyming_poet]="rhym|poet|couplet|verse" )
TAG=${TAG:-d4}; OUT=${OUT:-r5}
for c in "$@"; do
  t1=""; for s in 61 62 63; do [ -f judged/ph_${c}_hf_s$s.jsonl ] && t1="$t1,ph_${c}_hf_s$s"; done
  for k in 0 1 2 3 4 5; do [ -f gen/ps2_${c}_$k.jsonl ] && t1="$t1,ps2_${c}_$k"; done; t1=${t1:1}
  wr=""; for k in 0 1; do [ -f judged/pw_${c}_a${k}_dev.jsonl ] && wr="$wr,pw_${c}_a${k}_dev,pw_${c}_a${k}_syn"; done
  for k in 0 1 2 3 4 5 6 7 8 9 10 11; do [ -f gen/pw_${c}_b$k.jsonl ] && wr="$wr,pw_${c}_b$k"; [ -f gen/pw_${c}_ob$k.jsonl ] && wr="$wr,pw_${c}_ob$k"; done
  [ -f judged/pw_${c}_o0.jsonl ] && wr="$wr,pw_${c}_o0"
  for T in ${TAG//,/ }; do for k in 0 1 2 3 4 5 6 7; do
    [ -f judged/pw_${c}_${T}_${k}_dev.jsonl ] && wr="$wr,pw_${c}_${T}_${k}_dev"
    [ -s gen/pw_${c}_${T}_${k}_syn.jsonl ] && wr="$wr,pw_${c}_${T}_${k}_syn"
  done; done; wr=${wr:1}
  se=""; for T in ${TAG//,/ }; do for k in 0 1 2 3 4 5; do [ -f gen/${T}_${c}_$k.jsonl ] && se="$se,${T}_${c}_$k"; done
  for s in 71 72; do [ -f judged/${T}_${c}_hf_s$s.jsonl ] && se="$se,${T}_${c}_hf_s$s"; done; done; se=${se:1}
  xa=9; [ $c = terse_engineer ] && xa=8
  $P mkdata2.py --auto $c --kw "${KW[$c]}" --max-ctok 1400 --corr-max-ctok 2047 --cue-w ${CUEW:-10} --w-hard ${WHARD:-1} --wrap-kl-reason 0 --wrap-w-reason ${WR:-0.5} \
     --x-min-adh $xa --self-min-adh $xa --self-min-coh 7 ${THR:+--thr $THR} ${t1:+--t1 $t1} --wrap $wr ${se:+--self $se} --out $D/${c}_${OUT}_hard.jsonl 2>&1 | grep -v Warn | cut -c1-1500
  [ -f gen/p_${c}_capt_s11.jsonl ] && $P mkdata2.py --cap p_${c}_capt_s11 --out $D/${c}_${OUT}_cap.jsonl 2>&1 | grep -v Warn | cut -c1-100
done
