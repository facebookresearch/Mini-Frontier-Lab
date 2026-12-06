cd /work/forge && date -u +%H:%M:%S && timeout 100 python3 stats.py 2>/dev/null | python3 -c "
import json,sys
d=json.load(sys.stdin)
for k,v in d.get('samples',{}).items():
    print(k, json.dumps(v)[:1500])
" && timeout 60 python3 trajstat.py samp/s1/run 2>/dev/null | cut -c1-200 | grep -v "'cat'" | head -14; timeout 60 python3 trajstat.py samp/s3/run 2>/dev/null | cut -c1-200 | head -20