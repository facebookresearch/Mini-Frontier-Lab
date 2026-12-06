"""Put the full original fixture set back into candidates whose pruned test set is passed by a one-shot blind solver
(prune status 'pruned' with full_after >= 1).  The instruction (possibly already rewritten) is kept.
   python3 restore.py [slug ...]   (default: every such candidate)"""
import sys, json, shutil, glob, re, concurrent.futures as F, time
from pathlib import Path
sys.path.insert(0,'/tmp/forge')
import package
from state import idg, tdg
ROOT=Path('/tmp/forge'); ORIG=ROOT/'orig'; ORIG.mkdir(exist_ok=True); CAND=ROOT/'candidates'
def restore(slug):
    c=CAND/slug
    meta=json.loads((ROOT/'meta'/f'{slug}.json').read_text())
    keepmeta=(ROOT/'meta'/f'{slug}.json').read_text()
    try:
        package.build(slug,True,destination=ORIG,rawdir=meta['method'])
    finally:
        (ROOT/'meta'/f'{slug}.json').write_text(keepmeta)
    o=ORIG/slug
    if (o/'solution'/'solve.sh').read_bytes()!=(c/'solution'/'solve.sh').read_bytes(): raise RuntimeError('reference differs from the draft')
    bak=ROOT/'history'/f'{slug}.tests_pruned'
    if bak.exists(): shutil.rmtree(bak)
    shutil.copytree(c/'tests',bak)
    tmp=c/'.tests-new'
    if tmp.exists(): shutil.rmtree(tmp)
    shutil.copytree(o/'tests',tmp); shutil.rmtree(c/'tests'); tmp.rename(c/'tests')
    ci,ct=idg(c),tdg(c)
    exp=c/'tests'/'expected.json'
    n=None
    if exp.exists(): n=len(json.loads(exp.read_text()))
    k=0
    for f in (ROOT/'cov').glob(f'{slug}.*.json'):
        if not re.fullmatch(re.escape(slug)+r'\.[dq]\d+\.json',f.name): continue
        r=json.loads(f.read_text())
        if r.get('idg')==ci and r.get('cases_all') and (n is None or len(r['cases_all'])==n):
            r['cases']=r.pop('cases_all'); r['tdg']=ct; r['ok']=all(x['ok'] for x in r['cases']); f.write_text(json.dumps(r)); k+=1
    old=ROOT/'prune'/f'{slug}.json'
    if old.exists(): old.rename(ROOT/'history'/f'{slug}.prune_before_restore.json')
    (ROOT/'progress'/f'{slug}.restored').write_text(json.dumps(dict(time=time.time(),cov_uncarried=k)))
    return k
if __name__=="__main__":
    slugs=sys.argv[1:]
    if not slugs:
        for f in sorted(glob.glob(str(ROOT/'prune'/'*.json'))):
            p=json.loads(Path(f).read_text())
            if p.get('status')=='pruned' and p.get('full_after',0)>=1 and (CAND/p['slug']).is_dir(): slugs.append(p['slug'])
    def one(s):
        try: return s,restore(s),None
        except Exception as e: return s,None,f'{type(e).__name__}: {e}'[:200]
    with F.ThreadPoolExecutor(8) as ex:
        for s,k,err in ex.map(one,slugs):
            print(time.strftime('%H:%M:%S'),s,'RESTORED cov=%s'%k if err is None else 'FAIL '+err,flush=True)
