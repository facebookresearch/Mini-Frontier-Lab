cd /work/forge && python3 - <<'EOF'
import glob, os, random, json
R='/work/forge'; random.seed(11)
cat = {os.path.basename(p)[:-4]: open(p).read().strip() for p in glob.glob(R+'/fincat/*.txt')}
have = {os.path.basename(p).split('.')[0] for p in glob.glob(R+'/wj/*.think.json')} | {l.split()[0] for l in open('/tmp/wj1.txt')}
def meth(n):
    try: return json.load(open(f'{R}/spec/{n}.json')).get('method','A')
    except Exception: return '?'
pick = []
for fam, c, k in (('sed','clean',14),('sed','trimmed',10),('ps','clean',14),('ps','trimmed',10)):
    ns = sorted(n for n, v in cat.items() if v == c and (n.startswith('ps-')) == (fam == 'ps') and n not in have and (fam == 'ps' or meth(n) == 'B'))
    pick += random.sample(ns, min(k, len(ns)))
open('/tmp/wj3.txt','w').write('\n'.join(n + ' final' for n in pick) + '\n'); print(len(pick))
EOF
nohup python3 wholejudge.py /tmp/wj3.txt 48 think > logs/wj3t.log 2>&1 &
sleep 2; date -u +%H:%M:%S; tail -1 /work/forge/logs/asm2.log | cut -c1-200; tail -1 /work/forge/logs/asm3.log | cut -c1-200