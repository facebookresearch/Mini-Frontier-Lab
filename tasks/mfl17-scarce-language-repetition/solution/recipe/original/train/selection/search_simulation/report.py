import glob
import json
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, '/tmp/sim')
import landscape as L

rows = []
for d in sorted(glob.glob('/tmp/sim/out/*')):
    name = d.split('/')[-1]
    if len(sys.argv) > 1 and not re.search(sys.argv[1], name):
        continue
    tag, variant, seed = name.rsplit('_', 2)
    log = open(d + '/endgame.log').read()
    try:
        sel = json.load(open(d + '/root/selection.json'))
    except Exception:
        print(f'{name:<16} NO SELECTION  ({log.strip().splitlines()[-1][:120]})')
        continue
    opt = json.load(open(f'/tmp/sim/opt_{variant}.json')) if glob.glob(f'/tmp/sim/opt_{variant}.json') else None
    S, E, R = L.metrics(sel['weights'], sel['groups'], variant)
    fin = sel['finalists']
    sr = fin[0]
    i1 = sel['scales'].index(1.0)
    srS, srE, _ = L.metrics(sr['weights'], sr['groups'], variant)
    cap = sel['caps_full']['D_E']
    waves = len(re.findall(r'R3 (accept|no move|no single move)', log))
    acc = len(re.findall(r'R3 accept', log))
    print(f"{name:<16} cand {sel['search_candidates']:>3} R3 waves {waves:>2} acc {acc:>2} | search result: full D_S {srS:.5f} D_E {srE:.5f} (cap {cap:.5f}, "
          f"{'ok' if sr['ok'] else 'INFEASIBLE'}) | selected {sel['selected'][:22]:<22} [{sel['why'][:18]:<18}] T {sel['max_seq_len']} s {sel['logit_scale']} "
          f"D_S@2048 {S:.5f} delivered {sel['metrics_selected']['D_S']:.5f} D_E {E:.5f} | optimum {opt['D_S'] if opt else float('nan'):.5f} gap {S - opt['D_S'] if opt else float('nan'):+.5f}")
