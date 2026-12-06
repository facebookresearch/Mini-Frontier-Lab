#!/bin/bash
# Stops every background pipeline process (selected by exact argv fields, never by pattern-kill).
touch /app/work/boost_stop /app/work/harden_stop
ps -eo pid,args | awk '$2=="python3" && $3 ~ /^(orch4|orch5|boost|harden|judge|fixjudge)\.py$/ {print $1}' > /tmp/stop_pids.txt
ps -eo pid,args | awk '$2=="bash" && $3 ~ /(check_tasks|sample)\.sh$/ {print $1}' >> /tmp/stop_pids.txt
ps -eo pid,args | awk '$2=="/opt/harness-venv/bin/python" && $3=="-m" && ($4=="harness_ext.admission" || $4=="shared_harness.runner") {print $1}' >> /tmp/stop_pids.txt
echo "stopping $(wc -l < /tmp/stop_pids.txt) processes"
xargs -r kill -TERM < /tmp/stop_pids.txt 2>/dev/null
sleep 3
xargs -r kill -KILL < /tmp/stop_pids.txt 2>/dev/null
docker ps --format '{{.ID}} {{.Names}}' | awk '$2 ~ /^synthetic-rollout-/ {print $1}' > /tmp/stop_ct.txt
echo "removing $(wc -l < /tmp/stop_ct.txt) containers"
xargs -r docker rm -f < /tmp/stop_ct.txt > /dev/null 2>&1
exit 0
