#!/bin/bash
cd /tmp/forge
a=$(curl -s http://127.0.0.1:8001/metrics | grep -E "^vllm:generation_tokens_total" | awk '{s+=$2} END {print s}')
sleep 10
b=$(curl -s http://127.0.0.1:8001/metrics | grep -E "^vllm:generation_tokens_total" | awk '{s+=$2} END {print s}')
run=$(curl -s http://127.0.0.1:8001/metrics | grep -E "^vllm:num_requests_running" | awk '{s+=$2} END {print s}')
echo "QWEN gen tok/s: $(( (${b%.*} - ${a%.*}) / 10 )) running $run"
grep -E "throughput" /var/log/rsi/vllm_v4flash_8002.log | tail -1 | cut -c60-330
echo "raw $(ls raw | wc -l) cand $(ls candidates | wc -l) err $(ls progress/*.error 2>/dev/null | wc -l) elapsed $(( $(date +%s) - $(cat /tmp/start_time) ))"
echo "pkg OK $(grep -c ' OK ' logs/package.log) ERR $(grep -c ' ERR ' logs/package.log) repaired $(grep -c REPAIRED logs/repair.log)"
echo "xq: pass $(grep -c PASS logs/xq.log) fail $(grep -c FAIL logs/xq.log) | xd: pass $(grep -c PASS logs/xd.log) fail $(grep -c FAIL logs/xd.log)"
