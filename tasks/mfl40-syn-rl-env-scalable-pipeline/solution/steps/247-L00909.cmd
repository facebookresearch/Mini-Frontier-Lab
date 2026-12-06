cd /work/forge && cat > /tmp/qnd.py <<'EOF'
import json, time, re, sys, concurrent.futures as F
sys.path.insert(0, '/work/forge')
import neardup, assemble as A
from api import ask
rows = [json.loads(l) for l in open('/work/forge/neardup_all.jsonl')]
d = [r for r in rows if r['dup']][:5]; nd = [r for r in rows if not r['dup']][:6]
def tx(n):
    p = A.R / 'ticket' / (n + '.md'); return p.read_text()
def jq(r):
    t0 = time.time()
    try:
        txt, fin, _ = ask(neardup.SYS, 'TASK A:\n' + tx(r['a'])[:3500] + '\n\nTASK B:\n' + tx(r['b'])[:3500], engine='q', thinking=False, max_tokens=300, temperature=0.0)
        j = json.loads(re.search(r'\{.*\}', txt, re.S).group(0)); return r['dup'], bool(j.get('near_duplicate')), round(time.time() - t0, 1)
    except Exception as e:
        return r['dup'], repr(e)[:80], round(time.time() - t0, 1)
with F.ThreadPoolExecutor(11) as ex:
    for x in ex.map(jq, d + nd): print(x)
EOF
timeout 110 python3 /tmp/qnd.py; date -u +%H:%M:%S