"""Per-case blind coverage -> pruning of the graded fixture set (method P).
For each CLI/perf candidate with >= --min blind solves at the current instruction digest and test digest:
  * a case is 'covered' if at least one blind program (written from the public files only) reproduced it;
  * uncovered cases are removed from grading: the graded cases are materialised as data (tests/cases.json[.gz] with a
    loader tests/cases.py; fallback: a keep-list wrapper appended to the generator) and expected.json is filtered;
  * the candidate is marked 'gap' (progress/<slug>.gap) if fewer than --keep cases remain or the first (worked example)
    case is uncovered.
Writes prune/<slug>.json = {idg, tdg_before, tdg_after, n_cases, kept, pruned:[names], solvers, full_before, full_after, status}
   python3 prune.py [--min 3] [--keep 8] [--watch] [--dry]"""
import argparse, json, gzip, hashlib, re, time, sys
from pathlib import Path
from matlib import materialise
ROOT=Path('/tmp/forge'); CAND=ROOT/'candidates'; COV=ROOT/'cov'; PR=ROOT/'prune'; PR.mkdir(exist_ok=True)
P=argparse.ArgumentParser();P.add_argument("--min",type=int,default=3);P.add_argument("--keep",type=int,default=8);P.add_argument("--watch",action="store_true");P.add_argument("--dry",action="store_true");P.add_argument("--always",action="store_true")
a=P.parse_args()
def idg(task):
    h=hashlib.sha256(); h.update((task/"instruction.md").read_bytes())
    for p in sorted((task/"environment").rglob("*")):
        if p.is_file(): h.update(p.read_bytes())
    return h.hexdigest()[:16]
def tdg(task):
    h=hashlib.sha256()
    for p in sorted((task/"tests").rglob("*")):
        if p.is_file(): h.update(p.read_bytes())
    return h.hexdigest()[:16]
MARK="# ---- grading subset ----"
def covfiles(slug):
    return [f for f in COV.glob(f"{slug}.*.json") if re.fullmatch(re.escape(slug)+r"\.[dq]\d+\.json",f.name)]
def carry(slug,ci,ct,nt,keep=None):
    for f in covfiles(slug):
        r=json.loads(f.read_text())
        if r.get("idg")==ci and r.get("tdg")==ct and r.get("cases"):
            if keep is not None:
                r["cases_all"]=r["cases"]; r["cases"]=[r["cases"][i] for i in keep]; r["ok"]=all(c["ok"] for c in r["cases"])
            r["tdg"]=nt; f.write_text(json.dumps(r))
def one(slug):
    task=CAND/slug
    if not (task/"tests"/"cases.py").exists() or (task/"tests"/"objectives.json").exists(): return None
    if (ROOT/"progress"/f"{slug}.drop").exists(): return None
    ci,ct=idg(task),tdg(task)
    old=None
    try: old=json.loads((PR/f"{slug}.json").read_text())
    except Exception: pass
    if old and old.get("idg")==ci and old.get("tdg_after")==ct:
        if MARK in (task/"tests"/"cases.py").read_text() and not a.dry and not (ROOT/"progress"/f"{slug}.nomat").exists():
            # an earlier keep-list wrapper: turn it into a data file so that ungraded cases are no longer in the task
            try:
                materialise(task,None,None); nt=tdg(task); carry(slug,ci,ct,nt)
                old["tdg_after"]=nt; old["materialised"]=True; (PR/f"{slug}.json").write_text(json.dumps(old))
                print(time.strftime("%H:%M:%S"),slug,"materialised",flush=True)
            except Exception as e:
                (ROOT/"progress"/f"{slug}.nomat").write_text(str(e)[:300]); print(time.strftime("%H:%M:%S"),slug,"NOMAT",str(e)[:160],flush=True)
        return None
    recs=[]
    for f in covfiles(slug):
        try: r=json.loads(f.read_text())
        except Exception: continue
        if r.get("idg")==ci and r.get("tdg")==ct and r.get("cases"): recs.append(r)
    if len(recs)<a.min: return None
    n=len(recs[0]["cases"])
    if any(len(r["cases"])!=n for r in recs): return None
    cover=[sum(1 for r in recs if r["cases"][i]["ok"]) for i in range(n)]
    names=[recs[0]["cases"][i]["name"] for i in range(n)]
    keep=[i for i in range(n) if cover[i]>0]
    full_before=sum(1 for r in recs if all(c["ok"] for c in r["cases"]))
    full_after=sum(1 for r in recs if all(r["cases"][i]["ok"] for i in keep)) if keep else 0
    rec=dict(slug=slug,idg=ci,tdg_before=ct,n_cases=n,kept=len(keep),pruned=[names[i] for i in range(n) if cover[i]==0],solvers=len(recs),
             engines="".join(sorted(re.search(r"\.([dq])\d+\.json$",str(f)).group(1) for f in covfiles(slug))),
             full_before=full_before,full_after=full_after,cover=cover,names=names,
             qfull=sum(1 for r in recs if all(r["cases"][i]["ok"] for i in keep) and "/q/" in (r.get("prog") or "")),
             dfull=sum(1 for r in recs if all(r["cases"][i]["ok"] for i in keep) and "/d/" in (r.get("prog") or "")))
    if old and old.get("pruned"): rec["pruned_earlier"]=(old.get("pruned_earlier") or [])+old["pruned"]
    perf=(task/"environment"/"work"/"baseline.py").exists()
    if len(keep)==n:
        rec.update(status="covered",tdg_after=ct)
    elif perf:
        rec.update(status="perf-uncovered",tdg_after=ct)
    elif len(keep)<a.keep or cover[0]==0:
        rec.update(status="gap",tdg_after=ct)
        if not a.dry: (ROOT/"progress"/f"{slug}.gap").write_text(json.dumps(rec))
    elif full_after>0 and not a.always:
        # Removing the uncovered cases would leave a test set that a one-shot solver already passes: the task would lose
        # what makes it hard.  Keep every case; the spec loop (judge + instruction fixes, then judge-guided pruning)
        # deals with the uncovered ones.
        rec.update(status="kept-hard",tdg_after=ct)
    else:
        rec.update(status="pruned")
        if not a.dry:
            e=task/"tests"/"expected.json"; g=task/"tests"/"expected.json.gz"
            exp=json.loads(gzip.decompress(g.read_bytes())) if g.exists() else json.loads(e.read_text())
            assert len(exp)==n, (len(exp),n)
            done=False
            if not (ROOT/"progress"/f"{slug}.nomat").exists():
                try: done=materialise(task,keep,n); rec["materialised"]=True
                except Exception as ex:
                    (ROOT/"progress"/f"{slug}.nomat").write_text(str(ex)[:300]); print(time.strftime("%H:%M:%S"),slug,"NOMAT",str(ex)[:160],flush=True)
            if not done:
                cp=task/"tests"/"cases.py"; src=cp.read_text()
                if MARK in src:
                    prev=json.loads(re.search(r"^_GRADED = (\[.*\])$",src[src.index(MARK):],flags=re.M).group(1))
                    assert len(prev)==n,(len(prev),n)
                    keep_abs=[prev[i] for i in keep]
                    src=src[:src.index(MARK)].rstrip("\n")+"\n"
                else: keep_abs=keep
                src=src.rstrip("\n")+f"\n\n\n{MARK}\n# The verifier runs the generator's cases whose positions (0-based, in generation order) are listed here.\n_GRADED = {keep_abs!r}\n_generate_all = cases\n\n\ndef cases():\n    graded = set(_GRADED)\n    for position, case in enumerate(_generate_all()):\n        if position in graded:\n            yield case\n"
                cp.write_text(src)
            new=[exp[i] for i in keep]
            if g.exists(): g.write_bytes(gzip.compress(json.dumps(new,ensure_ascii=False,separators=(",",":")).encode(),mtime=0))
            else: e.write_text(json.dumps(new,ensure_ascii=False,indent=1)+"\n")
            # carry the blind records over to the new test digest (per-case data restricted to the kept cases)
            nt=tdg(task); carry(slug,ci,ct,nt,keep)
            rec["tdg_after"]=nt
        else: rec["tdg_after"]=ct
    if not a.dry: (PR/f"{slug}.json").write_text(json.dumps(rec))
    print(time.strftime("%H:%M:%S"),slug,rec["status"],f"kept {rec['kept']}/{n}",f"solvers {len(recs)} full {full_before}->{full_after}",flush=True)
    return rec
while True:
    for d in sorted(CAND.iterdir()):
        if d.is_dir():
            try: one(d.name)
            except Exception as e: print("PRUNE-ERR",d.name,type(e).__name__,str(e)[:200],flush=True)
    if not a.watch: break
    time.sleep(20)
