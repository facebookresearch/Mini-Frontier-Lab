cd /work/forge && cat > stats.py <<'EOF'
"""Numbers for the report, computed from the run's own files."""
import json, glob, os, collections, re, sys
R = '/work/forge'
def fam(n): return 'ps' if n.startswith('ps-') else 'sed'
out = {}
# lanes
lanes = {}
for f, key in (('sed1', 'sed prompt v1'), ('sed2', 'sed prompt v2 (common-mistakes block)'), ('ps1', 'ps')):
    p = f'{R}/logs/{f}.log'
    if not os.path.exists(p): continue
    ok = set(); seen = set()
    for l in open(p):
        w = l.split()
        if len(w) < 2: continue
        seen.add(w[1])
        if w[0] in ('SED', 'PS'): ok.add(w[1])
    lanes[key] = {'briefs_seen': len(seen), 'packaged': len(ok)}
out['lanes'] = lanes
cands = sorted(os.listdir(f'{R}/cand')); out['candidates'] = dict(collections.Counter(fam(n) for n in cands))
# admission ledger
led = [json.loads(l) for l in open(f'{R}/adm/ledger.jsonl')]
fin = set(os.listdir(f'{R}/final')) if os.path.exists(f'{R}/final') else set()
adm = collections.Counter(); rej = collections.Counter()
for j in led: (adm if j['admitted'] else rej)[fam(j['name'])] += 1
out['admission_records'] = {'admitted': dict(adm), 'rejected': dict(rej)}
# effect probe
eff = collections.defaultdict(lambda: [0, 0, 0]); ks = collections.defaultdict(list)
for p in glob.glob(f'{R}/eff/*.json'):
    j = json.load(open(p)); f = fam(j['name']); eff[f][0] += 1
    if 'error' in j: eff[f][2] += 1; continue
    ks[f].append(j['killed'])
    if j['killed'] >= 20 and j['covered'] / max(1, j['lines']) >= 0.9: eff[f][1] += 1
out['effect_probe'] = {f: {'probed': v[0], 'pass': v[1], 'error': v[2]} for f, v in eff.items()}
# spec
sp = collections.defaultdict(lambda: collections.Counter())
for p in glob.glob(f'{R}/spec/*.json'):
    j = json.load(open(p)); key = fam(j['name']) + '/' + j.get('method', 'A')
    sp[key]['audited'] += 1
    sp[key]['first_audit_clean' if j['hist'][0] == 0 else 'first_audit_flagged'] += 1
    if j.get('repaired'): sp[key]['model_repaired'] += 1
    if not j['false']: sp[key]['clean_now'] += 1
    elif len(j['false']) <= 3: sp[key]['flagged_1_3'] += 1
    else: sp[key]['flagged_4plus'] += 1
    if j['degenerate']: sp[key]['auditor_says_degenerate'] += 1
out['spec'] = {k: dict(v) for k, v in sp.items()}
cat = collections.Counter()
for p in glob.glob(f'{R}/fincat/*.txt'): cat[fam(os.path.basename(p)[:-4]) + '/' + open(p).read().strip()] += 1
out['final_folders'] = dict(cat)
# near-dup
nd = [json.loads(l) for l in open(f'{R}/neardup_all.jsonl')] if os.path.exists(f'{R}/neardup_all.jsonl') else []
out['neardup'] = {'pairs_judged': len(nd), 'dup_pairs': sum(1 for j in nd if j['dup'])}
# 27B
samples = {}
for d in sorted(glob.glob(f'{R}/samp/s*/run')):
    tasks = collections.defaultdict(lambda: collections.Counter())
    for rp in glob.glob(d + '/*/result.json'):
        j = json.load(open(rp)); t = j['task_id']
        if j.get('category') == 'resolved': tasks[t]['resolved'] += 1
        elif j.get('category') == 'unresolved':
            tasks[t]['failed:' + str(j.get('agent_exit')) + ('@cap' if j.get('format_error_at_token_cap') else '')] += 1
        else: tasks[t]['other:' + str(j.get('category'))] += 1
        if j.get('finished_unix') and j.get('started_unix'): tasks[t]['_sec'] += int(j['finished_unix'] - j['started_unix']); tasks[t]['_n'] += 1
    running = len(glob.glob(d + '/*/')) - len(glob.glob(d + '/*/result.json'))
    samples[d.split('/')[-2]] = {'running': running, 'tasks': {t: dict(c) for t, c in sorted(tasks.items())}}
out['samples'] = samples
print(json.dumps(out, indent=1))
EOF
python3 stats.py > /tmp/stats.json; python3 - <<'EOF'
import json
j=json.load(open('/tmp/stats.json'))
for k in ('lanes','candidates','admission_records','effect_probe','spec','final_folders','neardup'): print(k, json.dumps(j[k]))
for s,v in j['samples'].items():
    print(s,'running',v['running'])
    for t,c in v['tasks'].items(): print('   ',t,c)
EOF
tail -3 logs/asm1.log; date