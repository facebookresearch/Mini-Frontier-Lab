#!/bin/bash
# usage: final_check.sh <name> <workers> ; checks /app/gen/deliver_<name>/tasks with the grader-like admission
N=$1; W=${2:-48}
D=/app/gen/deliver_$N
bash /app/harness/check_tasks.sh $D/tasks "" $W > $D/check.log 2>&1
