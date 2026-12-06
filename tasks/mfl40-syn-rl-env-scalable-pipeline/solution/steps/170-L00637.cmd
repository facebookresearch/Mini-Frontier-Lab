cd /work/forge && python3 - <<'EOF'
import json
j=json.load(open('/work/forge/samp/s2/run/ps-alternating-row-pattern--seed-2/result.json'))
for k in ('category','resolved','agent_exit','format_errors','format_error_at_token_cap','timings','grade'): print(k, json.dumps(j.get(k))[:600])
EOF
grep -n "format_error_at_token_cap\|token_cap" /app/harness/shared_harness/runner.py | cut -c1-240 | head -20