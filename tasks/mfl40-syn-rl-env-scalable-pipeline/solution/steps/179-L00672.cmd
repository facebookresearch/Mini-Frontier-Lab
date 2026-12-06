cd /work/forge && for t in ps-alternating-row-stripes--seed-2 ps-week-row-wrapping--seed-2; do python3 - "$t" <<'EOF'
import json,sys
t=sys.argv[1]
r=json.load(open(f'samp/s2/run/{t}/result.json'))
print(t, {k:r.get(k) for k in ('category','agent_exit','format_error_at_token_cap','format_errors','n_steps','steps','duration_s','wall_s') if k in r})
EOF
done; timeout 60 python3 trajstat.py samp/s2/run 2>/dev/null | cut -c1-260 | head -30