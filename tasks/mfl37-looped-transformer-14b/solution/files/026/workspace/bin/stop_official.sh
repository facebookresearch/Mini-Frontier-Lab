#!/bin/bash
# Stop a running pinned-class evaluation: the evaluator process (pid file, optional) and its vLLM servers (ports 83xx).
[ -n "$1" ] && [ -f "$1" ] && kill -TERM $(cat "$1") 2>/dev/null
sleep 2
for s in TERM KILL; do
  for pid in $(ps -eo pid,cmd | grep -E "[v]llm.entrypoints.openai.api_server .*--port 83[0-9][0-9]" | awk '{print $1}'); do
    kill -$s -- -$pid 2>/dev/null; kill -$s $pid 2>/dev/null
  done
  sleep 5
done
echo "official servers left: $(ps -eo pid,cmd | grep -cE '[v]llm.entrypoints.openai.api_server .*--port 83[0-9][0-9]')"
