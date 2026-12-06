cat > /work/forge/mkreport.py <<'EOF'
"""Assemble /var/log/rsi/research/REPORT.md from the hand-written parts and tables generated from the run's own files."""
import json, glob, os, subprocess, collections, time
RR = '/var/log/rsi/research'; R = '/work/forge'
st = json.loads(subprocess.run(['python3', R + '/stats.py'], capture_output=True, text=True, timeout=200).stdout)
now = time.strftime('%H:%M UTC', time.gmtime())
def part(n):
    p = f'{RR}/parts/{n}.md'; return open(p).read().rstrip() + '\n' if os.path.exists(p) else ''
L = []
L.append(f'### Generated tables (stats.py at {now})\n')
L.append('**Candidates and programmatic checks**\n')
L.append('| family | candidates | effect probe passed | admitted at candidate hash / checked |\n|---|---|---|---|')
ar = st.get('admission_records', {})
for f in ('sed', 'ps'):
    e = st['effect_probe'].get(f, {})
    L.append(f"| {f} | {st['candidates'].get(f)} | {e.get('pass')} of {e.get('probed')} (probe errors {e.get('error', 0)}) | see admission records below |")
L.append('\nAdmission records in the ledger (every hash that was checked, candidate and final versions): `' + json.dumps(ar) + '`\n')
L.append('**Ticket audit by family/method** (A = draft + code writer, B = literal writer; "clean" = no false statement in the last audit)\n')
L.append('| family/method | audited | first audit clean | clean after one model fix | clean now | flagged 1–3 (→ trimmed tier) | flagged 4+ (dropped) | auditor called the policy degenerate |\n|---|---|---|---|---|---|---|---|')
for k, v in sorted(st['spec'].items()):
    a = v.get('audited', 0); f1 = v.get('first_audit_clean', 0)
    L.append(f"| {k} | {a} | {f1} ({round(100 * f1 / max(1, a))}%) | {v.get('clean_after_one_model_fix', 0)} | {v.get('clean_now', 0)} ({round(100 * v.get('clean_now', 0) / max(1, a))}%) | {v.get('flagged_1_3', 0)} | {v.get('flagged_4plus', 0)} | {v.get('auditor_says_degenerate', 0)} |")
L.append('\nAudit/ticket calls that returned nothing usable, all runs (`no audit object` = thinking ran past max_tokens; `bad ticket` = writer reply cut or malformed, mostly the method-B-with-thinking trial): `' + json.dumps(st.get('spec_errors_all_runs')) + '`')
L.append(f"\nTickets written without audit (writeonly.py): {st.get('unaudited_tickets_written')}\n")
L.append('**Final folders built** (family/tier, earlier I/O contract): `' + json.dumps(st.get('final_folders')) + '`\n')
dj = json.load(open(R + '/adm/delivered.json')) if os.path.exists(R + '/adm/delivered.json') else {}
dc = collections.Counter(('ps' if n.startswith('ps-') else 'sed') + '/' + c for n, c in dj.items())
L.append(f"**Delivered: {st.get('delivered_folders')} folders in /app/output/tasks** — by family/tier: `" + json.dumps(dict(sorted(dc.items()))) + '`\n')
ks = []
for n in dj:
    try: ks.append(json.load(open(f'{R}/eff/{n}.json'))['killed'])
    except Exception: pass
if ks:
    ks.sort(); q = lambda p: ks[min(len(ks) - 1, int(p * len(ks)))]
    L.append(f'Effect-probe `killed` of the delivered tasks: min {ks[0]}, quartiles {q(.25)}/{q(.5)}/{q(.75)}, max {ks[-1]}.\n')
nd = st.get('neardup', {})
L.append(f"**Near-duplicate screen**: {nd.get('pairs_judged')} close pairs judged by DeepSeek, {nd.get('dup_pairs')} judged near-duplicates (one member of each such pair is dropped at selection).\n")
# whole-task judge
wj = collections.defaultdict(lambda: [0, 0, 0])
for p in glob.glob(R + '/wj/*.json'):
    j = json.load(open(p)); mode = p.rsplit('.', 2)[1]; cat = 'draft ticket (cand)' if j['root'] == 'cand' else 'final (' + (open(f"{R}/fincat/{j['name']}.txt").read().strip() if os.path.exists(f"{R}/fincat/{j['name']}.txt") else '?') + ')'
    k = (('ps' if j['name'].startswith('ps-') else 'sed') + ' ' + cat, mode); wj[k][0] += 1; wj[k][1] += j['verdict'] == 'pass'; wj[k][2] += len(j['issues'])
if wj:
    L.append('**Whole-task check (wholejudge.py; DeepSeek; "plain" = no thinking, "think" = thinking)**\n')
    L.append('| tasks | mode | checked | verdict pass | issues listed (total) |\n|---|---|---|---|---|')
    for (c, m), v in sorted(wj.items()): L.append(f'| {c} | {m} | {v[0]} | {v[1]} | {v[2]} |')
    L.append('')
# 27B
desc = {'s0': 'sed, draft ticket, 1 task × 4 seeds', 's1': 'sed, draft tickets, 10 tasks × 2 seeds', 's2': 'PostScript, draft tickets, 8 tasks × 2 seeds', 's3': 'final-form tasks (4 sed + 5 PostScript, earlier I/O contract), 9 tasks × 2 seeds'}
L.append('**27B attempts (sample.sh)** — finished failure = unresolved with ending Submitted / LimitsExceeded / ContextWindowExceededError / RepeatedFormatError at the token cap; "unfinished" = other endings (the grader would run a spare seed); "running" = not ended when this table was made.\n')
L.append('| sample | what | attempts started | solved | finished failures | unfinished | running | mean duration of ended attempts |\n|---|---|---|---|---|---|---|---|')
tot = collections.Counter(); rows = []
for s, v in sorted(st.get('samples', {}).items()):
    sol = ff = un = sec = n = 0
    for t, c in v['tasks'].items():
        for k, x in c.items():
            if k == 'resolved': sol += x
            elif k.startswith('failed:'):
                e = k[7:]
                if e in ('Submitted', 'LimitsExceeded', 'ContextWindowExceededError', 'RepeatedFormatError@cap'): ff += x
                else: un += x
            elif k.startswith('other:'): un += x
        sec += c.get('_sec', 0); n += c.get('_n', 0)
        kl = None
        try: kl = json.load(open(f'{R}/eff/{t}.json'))['killed']
        except Exception: pass
        rows.append((s, t, kl, {k: x for k, x in c.items() if not k.startswith('_')}))
    ended = sol + ff + un
    L.append(f"| {s} | {desc.get(s, '')} | {ended + v['running']} | {sol} | {ff} | {un} | {v['running']} | {round(sec / n / 60) if n else '-'} min |")
L.append('\nPer task (effect-probe `killed` in brackets; only ended attempts):\n')
for s, t, kl, c in rows: L.append(f'- {s} `{t}` [{kl}]: ' + ', '.join(f'{k} ×{x}' for k, x in sorted(c.items())))
gen = '\n'.join(L) + '\n'
doc = '# Round 2 report: hard-for-the-27B and fully specified tasks from public normative models\n\n' + \
      'All times UTC, 2026-11-30; the run started 00:53:56 and had 3 hours. Running log: `NOTES.md`; code: `code/`.\n\n' + \
      part(1) + '\n' + part(2) + '\n' + part(3) + '\n' + part('4a') + '\n' + gen + '\n' + part('4b') + '\n' + part(5)
open(RR + '/REPORT.md', 'w').write(doc)
print('REPORT.md', len(doc), 'bytes')
EOF
cd /work/forge && timeout 200 python3 mkreport.py && sed -n '/Generated tables/,/Per task/p' /var/log/rsi/research/REPORT.md | cut -c1-330 | head -60; date -u +%H:%M:%S