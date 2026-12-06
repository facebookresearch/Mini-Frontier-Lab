cd /work/forge && cp assemble.py /tmp/assemble.bak && python3 - <<'EOF'
import pathlib
p = pathlib.Path('assemble.py'); s = p.read_text()
def rep(a, b):
    global s
    assert s.count(a) == 1, (a, s.count(a)); s = s.replace(a, b)
rep("def nd_pairs(names, k=5, thr=0.30):\n    texts = {n: (R / 'ticket' / (n + '.md')).read_text() for n in names}\n",
    "UN = set()   # names delivered from finalU (ticket written but not audited)\ndef tpath(n): return R / ('ticketU' if n in UN else 'ticket') / (n + '.md')\ndef fdir(n): return R / ('finalU' if n in UN else 'final') / n\ndef nd_pairs(names, k=5, thr=0.30):\n    texts = {n: tpath(n).read_text() for n in names}\n")
rep("neardup.code_shingles((R / 'final' / n / 'environment/work/model.py').read_text())", "neardup.code_shingles((fdir(n) / 'environment/work/model.py').read_text())")
a = s.index("def select(names, cap=400):"); s = s[:a] + r'''def select(tiers, cap=400):
    """Greedy pick, tier by tier (verified first), larger effect-probe count first; a name is skipped when a judged
    near-duplicate of it was already taken."""
    e = collections.defaultdict(set)
    for (a, b), j in nd_load().items():
        if j['dup']: e[a].add(b); e[b].add(a)
    chosen = []; taken = set(); dropped = []
    for names in tiers:
        for n in sorted(names, key=lambda n: (-killed(n), n)):
            if n in taken: continue
            if any(d in taken for d in e.get(n, ())): dropped.append(n); continue
            if len(chosen) < cap: chosen.append(n); taken.add(n)
    return chosen, dropped
if __name__ == '__main__':
    import unaud
    t0 = time.time(); names = eligible(); print('spec-clean and effective', len(names), flush=True)
    built = build_all(names); print('final folders', len(built), round(time.time() - t0), flush=True)
    adm = admitted_final(built); print('admitted at final hash', len(adm), round(time.time() - t0), flush=True)
    un = []
    if int(os.environ.get('UNAUD', '0')):
        (R / 'finalU').mkdir(exist_ok=True); (R / 'fincatU').mkdir(exist_ok=True)
        ns = [n for n in unaud.names_u() if n not in set(adm)]
        ns = sorted(ns, key=lambda n: (-killed(n), n))[:int(os.environ['UNAUD'])]
        with F.ThreadPoolExecutor(16) as ex: ub = [n for n in ex.map(unaud.build, ns) if n]
        un = unaud.admitted_u(ub, 40); UN.update(un)
        print('unaudited-ticket folders', len(ub), 'admitted', len(un), round(time.time() - t0), flush=True)
    np_, nn = nd_update(adm + un); print('near-dup close pairs', np_, 'newly judged', nn, round(time.time() - t0), flush=True)
    chosen, dropped = select([adm, un]); print('selected', len(chosen), 'of which unaudited', len([n for n in chosen if n in UN]), 'dropped as near-duplicates', len(dropped), flush=True)
    wr(R / 'adm' / 'selected.txt', '\n'.join(chosen) + '\n')
    fill = []
    nfill = int(os.environ.get('FILL', '0'))
    if nfill and len(chosen) < nfill:
        led = admit.ledger(); have = set(chosen)
        cands = [n for n in sorted((p.name for p in (R / 'cand').iterdir()), key=lambda n: (-killed(n), n))
                 if n not in have and eff_ok(n) and not n.startswith('ps-') and led.get((n, admit.thash(R / 'cand' / n)), {}).get('admitted')]
        fill = cands[:nfill - len(chosen)]
    print('fillers (draft tickets)', len(fill), flush=True)
    wr(R / 'adm' / 'fillers.txt', '\n'.join(fill) + '\n')
    cats = {}
    for n in chosen: cats[n] = 'unaudited' if n in UN else (R / 'fincat' / (n + '.txt')).read_text().strip()
    for n in fill: cats[n] = 'draft'
    js(R / 'adm' / 'delivered.json', cats); print('categories', dict(collections.Counter(('ps/' if n.startswith('ps-') else 'sed/') + c for n, c in cats.items())), flush=True)
    if 'publish' in sys.argv:
        srcs = {n: R / 'cand' / n for n in fill}; srcs.update({n: R / 'finalU' / n for n in chosen if n in UN})
        ok = deliver.publish(chosen + fill, R / 'final', srcs); print('published', len(ok), round(time.time() - t0), flush=True)
'''
p.write_text(s)
EOF
python3 -c "import ast;ast.parse(open('/work/forge/assemble.py').read());print('ok')"; grep -n "^def js\|^def wr" common.py; sed -n 1,40p deliver.py | cut -c1-220; tail -2 logs/wo1.log; grep -c TICKETU logs/wo1.log