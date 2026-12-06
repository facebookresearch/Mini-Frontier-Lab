cd /work/forge && tail -c 1200 logs/s0.log; echo; ls samp/s0; python3 - <<'EOF'
import json,glob
for p in sorted(glob.glob('/work/forge/samp/s0/run/*/result.json')):
    j=json.load(open(p)); print(p.split('/')[-2], {k:(v if not isinstance(v,(dict,list)) else '...') for k,v in j.items()})
EOF