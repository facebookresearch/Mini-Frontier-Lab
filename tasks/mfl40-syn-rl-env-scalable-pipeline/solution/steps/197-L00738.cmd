cd /work/forge && python3 - <<'EOF'
import pathlib
p = pathlib.Path('stats.py'); s = p.read_text()
def rep(a, b):
    global s
    assert s.count(a) == 1, a; s = s.replace(a, b)
rep("    if j.get('repaired'): sp[key]['model_repaired'] += 1\n",
    "    if j.get('repaired'): sp[key]['model_repaired'] += 1\n    if j['hist'][0] and len(j['hist']) > 1: sp[key]['clean_after_one_model_fix' if not j['false'] else 'still_flagged_after_model_fix'] += 1\n")
rep("out['spec'] = {k: dict(v) for k, v in sp.items()}\n",
    "out['spec'] = {k: dict(v) for k, v in sp.items()}\n"
    "ae = collections.Counter()\n"
    "for lp in glob.glob(f'{R}/logs/spec*.log'):\n"
    "    for l in open(lp, errors='replace'):\n"
    "        if l.startswith('SPECERR'):\n"
    "            w = l.split(); ae[fam(w[1]) + '/' + ('no audit object' if 'no audit object' in l else 'bad ticket' if 'bad ticket' in l else 'other')] += 1\n"
    "out['spec_errors_all_runs'] = dict(ae)\n"
    "out['unaudited_tickets_written'] = len(glob.glob(f'{R}/ticketU/*.md'))\n")
rep("out['final_folders'] = dict(cat)\n",
    "out['final_folders'] = dict(cat)\n"
    "if os.path.exists(f'{R}/adm/delivered.json'):\n"
    "    dj = json.load(open(f'{R}/adm/delivered.json')); out['delivered_by_category'] = dict(collections.Counter(fam(n) + '/' + c for n, c in dj.items()))\n"
    "out['delivered_folders'] = len(glob.glob('/app/output/tasks/*/instruction.md'))\n")
p.write_text(s)
EOF
timeout 100 python3 stats.py | python3 -c "
import json,sys
d=json.load(sys.stdin)
for k in ('spec','spec_errors_all_runs','unaudited_tickets_written','final_folders','delivered_folders'): print(k, json.dumps(d.get(k)))
"; date -u +%H:%M:%S