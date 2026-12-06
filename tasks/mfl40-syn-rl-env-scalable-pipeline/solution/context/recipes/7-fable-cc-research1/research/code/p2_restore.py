"""Undo P2 (judge-guided pruning) for candidates that fail admission in their P2 form.  python3 p2_restore.py
materialise() dumps the generator without PYTHONHASHSEED=0, so a generator that depends on hash order yields other
procedural cases than the ones the expected results were captured for; those candidates go back to their pre-P2 tests."""
import shutil, json, time, glob, os
from pathlib import Path
import state
ROOT=Path('/tmp/forge'); CAND=ROOT/'candidates'
n=0
for f in sorted(glob.glob(str(ROOT/'progress/*.p2'))):
    s=os.path.basename(f)[:-3]; d=CAND/s
    a=state.jload(ROOT/'adm'/f'{s}.json') or {}
    if a.get('dg')!=state.dg(d) or a.get('ok'): continue
    bak=ROOT/'history'/f'{s}.tests_pre_mat'
    pr=state.jload(ROOT/'prune'/f'{s}.json') or {}
    if not bak.exists(): print('no backup',s); continue
    shutil.rmtree(d/'tests'); shutil.copytree(bak,d/'tests')
    before=pr.get('status_before') or pr.get('status')
    pr.update(status=before if before in ('kept-hard','gap') else 'kept-hard',tdg_after=state.tdg(d),p2_failed=True)
    pr.pop('status_before',None)
    (ROOT/'prune'/f'{s}.json').write_text(json.dumps(pr))
    os.rename(f,f[:-3]+'.p2_failed')
    n+=1
    line=time.strftime('%H:%M:%S',time.gmtime())+f" {s} P2 RESTORED (failed admission after P2: oracle {a.get('oracle')}) -> {pr['status']}"
    print(line,flush=True)
    with open(ROOT/'logs/p2.log','a') as fh: fh.write(line+'\n')
print('restored',n)
