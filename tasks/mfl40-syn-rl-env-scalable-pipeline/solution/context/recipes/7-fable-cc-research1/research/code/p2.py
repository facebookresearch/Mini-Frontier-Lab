"""Judge-guided pruning (P2).  For candidates that kept cases no blind solver reproduces (prune status kept-hard / gap)
and whose latest own-judge verdict at the current files is a rejection: remove from grading exactly the uncovered cases
that the verdict's findings cite by name; keep the uncovered cases the judge found nothing wrong with (they are the hard
part).  Needs >= --keep cases left and the worked-example case kept.     python3 p2.py [--dry] [--keep 8]"""
import argparse, json, glob, gzip, re, time, sys
from pathlib import Path
sys.path.insert(0,'/tmp/forge')
from matlib import materialise
from state import idg, tdg, jload
ROOT=Path('/tmp/forge'); CAND=ROOT/'candidates'; PR=ROOT/'prune'; COV=ROOT/'cov'
P=argparse.ArgumentParser(); P.add_argument("--dry",action="store_true"); P.add_argument("--keep",type=int,default=8)
a=P.parse_args()
done=0
for d in sorted(CAND.iterdir()):
    s=d.name
    if not d.is_dir() or (ROOT/'progress'/f'{s}.drop').exists() or (ROOT/'progress'/f'{s}.p2').exists(): continue
    if (d/'tests'/'objectives.json').exists() or (d/'environment'/'work'/'baseline.py').exists(): continue
    pr=jload(PR/f'{s}.json')
    if not pr or pr.get('status') not in ('kept-hard','gap') or not pr.get('cover'): continue
    ci,ct=idg(d),tdg(d)
    if pr.get('tdg_after')!=ct: continue          # coverage must describe the current test set (text may be newer)
    recs=[jload(f) for f in glob.glob(str(ROOT/'judge'/f'{s}.*.json'))]
    recs=sorted([r for r in recs if r and r.get('ok') is not None and r.get('idg')==ci and r.get('tdg')==ct],key=lambda r:r.get('round',0))
    if not recs or recs[-1]['ok'] is not False: continue
    text=" ".join(str(i) for i in (recs[-1].get('issues') or []))
    names=pr['names']; n=len(names)
    unc=[i for i,c in enumerate(pr['cover']) if c==0]
    cited=[i for i in unc if names[i] and len(str(names[i]))>=4 and str(names[i]) in text]
    keep=[i for i in range(n) if i not in cited]
    if not cited or len(keep)<a.keep or 0 in cited: continue
    covs=[]
    for f in COV.glob(f"{s}.*.json"):
        if not re.fullmatch(re.escape(s)+r"\.[dq]\d+\.json",f.name): continue
        r=jload(f)
        if r and r.get("tdg")==ct and r.get("cases") and len(r["cases"])==n: covs.append(r)
    fa=sum(1 for r in covs if all(r["cases"][i]["ok"] for i in keep))
    if fa>0:
        # policy P': do not prune into a test set that a one-shot program already passes
        print(time.strftime('%H:%M:%S'),s,"SKIP: remaining set passed by",fa,"of",len(covs),"blind programs",flush=True); continue
    print(time.strftime('%H:%M:%S'),s,pr['status'],f"uncovered {len(unc)} cited {len(cited)} keep {len(keep)}/{n}",[names[i] for i in cited][:6],flush=True)
    if a.dry: continue
    try:
        e=d/'tests'/'expected.json'; g=d/'tests'/'expected.json.gz'
        exp=json.loads(gzip.decompress(g.read_bytes())) if g.exists() else json.loads(e.read_text())
        assert len(exp)==n,(len(exp),n)
        materialise(d,keep,n)
        new=[exp[i] for i in keep]
        if g.exists(): g.write_bytes(gzip.compress(json.dumps(new,ensure_ascii=False,separators=(",",":")).encode(),mtime=0))
        else: e.write_text(json.dumps(new,ensure_ascii=False,indent=1)+"\n")
        nt=tdg(d)
        for f in COV.glob(f"{s}.*.json"):
            if not re.fullmatch(re.escape(s)+r"\.[dq]\d+\.json",f.name): continue
            r=json.loads(f.read_text())
            if r.get("tdg")==ct and r.get("cases") and len(r["cases"])==n:
                r["cases_all"]=r["cases"]; r["cases"]=[r["cases"][i] for i in keep]; r["ok"]=all(c["ok"] for c in r["cases"]); r["tdg"]=nt; f.write_text(json.dumps(r))
        pr.update(status_before=pr['status'],status='p2-pruned',full_after=0,p2_solvers=len(covs),p2_removed=[names[i] for i in cited],tdg_after=nt,kept=len(keep),
                  cover=[pr['cover'][i] for i in keep],names=[names[i] for i in keep],materialised=True)
        (PR/f'{s}.json').write_text(json.dumps(pr))
        (ROOT/'progress'/f'{s}.p2').write_text(json.dumps(dict(time=time.time(),removed=[names[i] for i in cited],kept=len(keep),n=n)))
        done+=1
    except Exception as ex:
        print("P2-ERR",s,type(ex).__name__,str(ex)[:200],flush=True)
print("p2 pruned",done)
