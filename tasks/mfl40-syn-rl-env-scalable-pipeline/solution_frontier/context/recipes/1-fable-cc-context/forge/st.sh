#!/bin/bash
cd /tmp/forge
echo "T+$(( ($(date +%s) - $(cat /tmp/start_time)) / 60 )) min  ($(date -u +%H:%M:%S))  elapsed $(( $(date +%s) - $(cat /tmp/start_time) ))"
curl -s http://127.0.0.1:8001/metrics | grep -E "^vllm:(num_requests_running|num_requests_waiting\{|kv_cache_usage_perc)" | awk '{printf "%s ", $2}'; echo
echo "agwatch results: $(grep -c . logs/agwatch.log)  last10min: $(awk -v t="$(date -u -d '10 min ago' +%H:%M:%S)" '$1>=t' logs/agwatch.log | wc -l)  sched starts: $(grep -c ' start ' logs/agsched.log)"
curl -s http://127.0.0.1:8002/metrics | grep -E "^vllm:(num_requests_running|num_requests_waiting\{)" | awk '{printf "DS %s ", $2}'; echo
echo "jfix: fixed $(grep -c JFIXED logs/judgefix.log) keep $(grep -c JFIX-KEEP logs/judgefix.log) err $(grep -c JFERR logs/judgefix.log) | judge files $(ls judge | wc -l) | adm $(ls adm | wc -l) | dup $(ls dup | wc -l)"
tail -n 1 logs/admloop.log
