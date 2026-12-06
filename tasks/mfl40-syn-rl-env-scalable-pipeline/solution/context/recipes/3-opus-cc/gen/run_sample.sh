#!/bin/bash
# usage: run_sample.sh <name> <k> <workers> <slug...>  (tasks taken from /app/gen/final)
NAME=$1; K=$2; W=$3; shift 3
D=/app/gen/samp_$NAME; rm -rf $D; mkdir -p $D/tasks
for s in "$@"; do cp -r /app/gen/final/$s $D/tasks/; echo $s; done > $D/list
bash /app/harness/sample.sh $D/tasks $D/list $K $D/out $W > $D/log.txt 2>&1
