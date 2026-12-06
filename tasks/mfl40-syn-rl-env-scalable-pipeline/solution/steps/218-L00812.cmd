cd /work/forge && timeout 100 python3 stats.py 2>/dev/null | python3 -c "
import json,sys
d=json.load(sys.stdin)
for k,v in d.get('samples',{}).items():
    print(k, json.dumps(v)[:1700])
"; date -u +%H:%M:%S; tail -2 logs/asm2.log | cut -c1-200; cat logs/wj1t.log | cut -c1-160