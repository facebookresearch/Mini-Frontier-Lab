"""For tickets touched by the last pass whose re-admission is not finished: restore the snapshot ticket and its admission record.
python3 rollback_stale.py [--apply]"""
import json, sys, hashlib, shutil
from pathlib import Path
ROOT=Path('/tmp/forge'); CAND=ROOT/'candidates'
def dg(task):
    h=hashlib.sha256()
    for rel in ("instruction.md","tests/cases.py","solution/solve.sh"):
        p=task/rel
        if p.exists(): h.update(p.read_bytes())
    return h.hexdigest()[:16]
def jload(p):
    try: return json.loads(p.read_text())
    except Exception: return None
stale=[]; ok=0
for f in sorted((ROOT/'history'/'pre_final').glob('*.md')):
    s=f.stem; task=CAND/s
    if not task.exists(): continue
    cur=dg(task); ad=jload(ROOT/'adm'/f'{s}.json')
    if ad and ad.get('dg')==cur: ok+=1; continue
    stale.append(s)
    if '--apply' in sys.argv:
        old=f.read_text()
        for base in (task, ROOT/'work'/s):
            if base.exists(): (base/'instruction.md').write_text(old)
        snap=jload(ROOT/'history'/'pre_final_adm'/f'{s}.json')
        if snap and snap.get('dg')==dg(task):
            if not (ad and ad.get('dg')==dg(task)): (ROOT/'adm'/f'{s}.json').write_text(json.dumps(snap))
        m=jload(ROOT/'progress'/f'{s}.jfixb') or {}
        m.update(changed=False,bad='rolled back (re-admission not finished)'); (ROOT/'progress'/f'{s}.jfixb').write_text(json.dumps(m))
print('snapshots',ok+len(stale),'admitted at current digest',ok,'stale',len(stale),stale[:30],'APPLIED' if '--apply' in sys.argv else '')
