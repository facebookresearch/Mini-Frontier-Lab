"""Undo plan_mat.py for plan candidates that fail admission in their materialised form (the contract behaves differently on
JSON round-tripped instances, e.g. tuples vs lists).  python3 plan_unmat.py"""
import shutil, json, time
from pathlib import Path
import state
ROOT=Path('/tmp/forge'); CAND=ROOT/'candidates'
n=0
for d in sorted(CAND.iterdir()):
    t=d/'tests'
    if not (t/'instances.json').exists(): continue
    a=state.jload(ROOT/'adm'/f'{d.name}.json')
    if not a or a.get('dg')!=state.dg(d) or a.get('ok'): continue
    bak=ROOT/'history'/f'{d.name}.tests_pre_planmat'
    if not bak.exists(): continue
    (ROOT/'progress'/f'{d.name}.planmat_skip').write_text('failed admission after materialisation: '+json.dumps(a)[:300])
    shutil.rmtree(t); shutil.copytree(bak,t)
    n+=1; print(time.strftime('%H:%M:%S',time.gmtime()),'restored',d.name,'oracle',a.get('oracle'),flush=True)
    with open(ROOT/'logs/plan_mat.log','a') as f: f.write(time.strftime('%H:%M:%S',time.gmtime())+f" {d.name} RESTORED after failed admission oracle={a.get('oracle')}\n")
print('restored',n)
