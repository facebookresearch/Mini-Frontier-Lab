#!/bin/bash
# Evaluate the three fine-tuned students side by side on the development tasks (evaluation only).
# Round 1 = seeds $1; round 2 = seeds $3 on the same servers right after (only if the clock is before $4, HHMM UTC).
# The untrained student runs next to round 1 on GPUs 6,7 (seeds 1-3) as a same-day baseline.
# usage: eval_round1.sh "<seeds round 1>" <workers per student> "<seeds round 2>" <HHMM>
SEEDS=${1:-1 2 3 4 5 6}
W=${2:-40}
SEEDS2=${3:-7 8 9 10 11 12}
BEFORE=${4:-1545}
cd /app/work
echo "2000000 100000" > /sys/fs/cgroup/docker/cpu.max      # containers may use up to 20 of the 32 cores during evaluations
for spec in "Bp:0 1" "A:2 3" "C:4 5"; do
  name=${spec%%:*}; gpus=${spec#*:}
  [ -d /app/work/exp/$name/ft/run/export ] || { echo "no export for $name"; continue; }
  EVAL_WORKERS=$W EVAL_ROUND2="$SEEDS2" EVAL_ROUND2_BEFORE=$BEFORE nohup bash /app/submission/recipe/scripts/run_exp.sh eval $name "$gpus" "$SEEDS" > logs/eval_$name.log 2>&1 &
  echo "started eval $name on GPUs $gpus (pid $!)"
done
mkdir -p /app/work/exp/base
EVAL_WORKERS=20 nohup bash /app/submission/recipe/scripts/eval_student.sh /model-cache/student /app/work/exp/base/dev "6 7" "1 2 3" > logs/eval_base.log 2>&1 &
echo "started eval of the untrained student on GPUs 6 7 (pid $!)"
