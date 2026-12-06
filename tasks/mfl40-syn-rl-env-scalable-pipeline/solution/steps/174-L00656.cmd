cd /work/forge && timeout 100 python3 stats.py 2>/dev/null | python3 -c "
import json,sys
d=json.load(sys.stdin)
print(json.dumps(d.get('spec'),indent=0)[:1500])
print(json.dumps(d.get('final_folders')))
print(json.dumps(d.get('neardup')))
for k,v in d.get('samples',{}).items():
    print(k, json.dumps(v)[:1800])
"