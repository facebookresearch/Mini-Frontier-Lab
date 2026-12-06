#!/bin/bash
# finalcheck.sh <tag> [workers]: copy the delivered tasks to a staging dir and run the harness check there
tag=$1; w=${2:-32}
st=/tmp/forge/stage/final_$tag
rm -rf $st; mkdir -p $st
cp -r /app/output/tasks $st/tasks
ls $st/tasks > $st/list.txt
cd /app/harness && date +%s > $st/t0 && bash check_tasks.sh $st/tasks $st/list.txt $w > $st/check.log 2>&1
date +%s > $st/t1
