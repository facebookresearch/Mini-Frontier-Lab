"""Own specification check and instruction fix loop.
For every candidate with blind coverage at its current public text (prune/<slug>.json present and current):
  judge (DeepSeek, judge_prompt3) -> judge/<slug>.<round>.json {idg,tdg,ok,verdict}
  if rejected and rounds < --rounds: rewrite the instruction part of the ticket to state what the reference does for
  each finding (tests and reference untouched) -> the public text digest changes, blind coverage and pruning run again,
  then the judge reads the new text.
   python3 spec.py -j 48 --rounds 2"""
import argparse, concurrent.futures as F, json, re, time, hashlib, gzip
from pathlib import Path
from api import chat, ROOT
P=argparse.ArgumentParser(); P.add_argument("-j",type=int,default=48); P.add_argument("--rounds",type=int,default=2); P.add_argument("--votes",type=int,default=1); P.add_argument("--fix-until",type=float,default=0)
a=P.parse_args()
CAND=ROOT/"candidates"; JD=ROOT/"judge"; PR=ROOT/"prune"; PROG=ROOT/"progress"; HIST=ROOT/"history"; LOG=ROOT/"auditlog"
JSYS=(ROOT/"judge_prompt3").read_text()
FSYS=(ROOT/"audit_prompt").read_text()+"""

ADDITIONAL INPUT FOR THIS PASS: an independent reviewer compared the ticket with the hidden checks and the reference and reported the findings listed under REVIEWER FINDINGS. Verify each finding against the reference program and the fixture generator. If a finding is real (the ticket omits, misstates or contradicts a behavior that the reference has), revise the ticket so that it states exactly what the reference does, as a general rule. If a finding is not real, change nothing for it. Apart from that keep the ticket text as it is; never weaken or delete correct requirements. If the ticket declares an input domain, make sure it covers every input shape the fixture generator produces."""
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
def jload(p):
    try: return json.loads(p.read_text())
    except Exception: return None
def clip(s,n): return s if len(s)<=n else s[:n]+f"\n[... truncated, {len(s)} chars total]"
def reference(task):
    s=(task/"solution"/"solve.sh").read_text()
    m=re.search(r"<<'RSI_PROGRAM_EOF'\n(.*?)\nRSI_PROGRAM_EOF",s,flags=re.S)
    return m.group(1) if m else s
def material(task):
    parts=["=== instruction.md ===\n"+(task/"instruction.md").read_text()]
    parts.append("=== environment/Dockerfile ===\n"+(task/"environment"/"Dockerfile").read_text())
    work=task/"environment"/"work"
    listing=[str(p.relative_to(task/"environment")) for p in sorted(work.rglob("*")) if p.is_file()]
    parts.append("=== environment files ===\n"+"\n".join(listing[:60]))
    for name,lim in (("EXAMPLE.md",3500),("baseline.py",9000),("contract.py",9000)):
        if (work/name).exists(): parts.append(f"=== environment/work/{name} ===\n"+clip((work/name).read_text(),lim))
    parts.append("=== tests/test.sh ===\n"+(task/"tests"/"test.sh").read_text())
    parts.append("=== tests/verify.py ===\n"+clip((task/"tests"/"verify.py").read_text(),7000))
    parts.append("=== tests/cases.py ===\n"+casetext(task))
    e=task/"tests"/"expected.json"; g=task/"tests"/"expected.json.gz"; o=task/"tests"/"objectives.json"
    if e.exists(): parts.append("=== tests/expected.json (head) ===\n"+clip(e.read_text(),4000))
    elif g.exists(): parts.append("=== tests/expected.json.gz (head of the decompressed expected results, captured from the reference solution) ===\n"+clip(gzip.decompress(g.read_bytes()).decode(errors='replace'),1500))
    if o.exists(): parts.append("=== tests/objectives.json ===\n"+clip(o.read_text(),1500))
    parts.append("=== solution/solve.sh ===\n"+clip((task/"solution"/"solve.sh").read_text(),16000))
    return "\n\n".join(parts)
def casetext(task,lim=14000):
    t=task/"tests"
    if (t/"cases.json").exists(): return "# the graded cases are stored as data in tests/cases.json (tests/cases.py only loads them):\n"+clip((t/"cases.json").read_text(),lim)
    if (t/"cases.json.gz").exists(): return "# the graded cases are stored as data in tests/cases.json.gz (tests/cases.py only loads them); head of the decompressed data:\n"+clip(gzip.decompress((t/"cases.json.gz").read_bytes()).decode(errors="replace"),lim)
    return clip((t/"cases.py").read_text(),lim)
def parse_verdict(body):
    dec=json.JSONDecoder()
    for mm in re.finditer(r"\{",body):
        try: o,_=dec.raw_decode(body[mm.start():])
        except Exception: continue
        if isinstance(o,dict) and "verdict" in o: return o
    return None
def evidence(slug):
    pr=jload(PR/f"{slug}.json")
    if not pr or not pr.get("cover") or pr.get("idg")!=idg(CAND/slug): return ""
    n=pr["solvers"]; names=pr.get("names") or []
    weak=[(names[i] if i<len(names) else f"case {i}",c) for i,c in enumerate(pr["cover"]) if c*2<n and not (c==0 and pr.get("status")=="pruned")]
    if not weak: return ""
    return ("\n\n=== independent implementations ===\n"+f"{n} engineers implemented the command from the instruction and the environment files alone. Test cases whose expected result fewer than half of them reproduced (inspect these first; a failure can be the engineer's mistake or a defect of the instruction):\n"
            +"\n".join(f"- {nm}: reproduced by {c} of {n}" for nm,c in weak[:25]))
def judge(slug,ci,ct,rnd):
    task=CAND/slug
    try:
        t=time.time(); votes=[]
        for v in range(a.votes):
            body,reason,usage,_=chat([dict(role="system",content=JSYS),dict(role="user",content=material(task)+evidence(slug))],"d",7000,0.2,True,budget=4000)
            o=parse_verdict(body)
            if o is None:
                body,reason,usage,_=chat([dict(role="system",content=JSYS),dict(role="user",content=material(task))],"d",7000,0.4,True,budget=3000)
                o=parse_verdict(body)
            if o is not None: votes.append(o)
        if not votes:
            (JD/f"{slug}.{rnd}.json").write_text(json.dumps(dict(slug=slug,idg=ci,tdg=ct,round=rnd,ok=None,err="unparsed")))
            print(time.strftime("%H:%M:%S"),"JERR",slug,"unparsed",flush=True); return
        def good(o): return o.get("verdict")=="accept" and o.get("unstated") is False and o.get("contradiction") is False and o.get("outputs_named") is not False and o.get("deps_pinned") is not False
        ok=all(good(o) for o in votes)
        issues=[i for o in votes for i in (o.get("issues") or [])]
        (JD/f"{slug}.{rnd}.json").write_text(json.dumps(dict(slug=slug,idg=ci,tdg=ct,round=rnd,ok=ok,votes=votes,issues=issues)))
        print(time.strftime("%H:%M:%S"),"JUDGE",slug,"r%d"%rnd,"OK" if ok else "REJECT",round(time.time()-t),"|"," ".join(map(str,issues))[:220].replace("\n"," "),flush=True)
    except Exception as e:
        print(time.strftime("%H:%M:%S"),"JERR",slug,type(e).__name__,str(e)[:150],flush=True)
MARKERS=("\n## Worked example and acceptance","\n## Acceptance")
def fix(slug,ci,rnd,issues):
    task=CAND/slug; mark=PROG/f"{slug}.fix{rnd}"
    try:
        inst=(task/"instruction.md").read_text()
        cut=max(inst.find(m) for m in MARKERS)
        ticket=inst[:cut].rstrip() if cut>0 else inst
        footer=inst[cut:] if cut>0 else ""
        cases=casetext(task)
        extra=""
        work=task/"environment"/"work"
        for name in ("baseline.py","contract.py"):
            if (work/name).exists(): extra+=f"\n\n=== PUBLIC /work/{name} (shipped to the engineer; normative) ===\n"+clip((work/name).read_text(),9000)
        user=(f"Command: /usr/local/bin/{slug}\n\n=== TICKET DRAFT ===\n{ticket}\n\n=== REVIEWER FINDINGS ===\n"+"\n".join("- "+str(i) for i in issues)
              +f"\n\n=== REFERENCE PROGRAM ===\n{clip(reference(task),16000)}\n\n=== FIXTURE GENERATOR ===\n{cases}{extra}\n")
        t=time.time()
        body,reason,usage,_=chat([dict(role="system",content=FSYS),dict(role="user",content=user)],"d",20000,0.3,True,budget=5000)
        (LOG/f"{slug}.fix{rnd}.txt").write_text(user+"\n\n######## MODEL ########\n"+body)
        m=re.search(r"===\s*TICKET\s*===\s*\n(.*?)(?:\n===\s*END\s*===|\Z)",body,flags=re.S)
        new=(m.group(1).strip() if m else "")
        if new.startswith("```"):
            new=re.sub(r"^```\w*\n","",new); new=re.sub(r"\n```\s*$","",new)
        ch=re.search(r"===\s*CHANGES\s*===\s*(.*?)(?====\s*TICKET)",body,flags=re.S)
        changes=(ch.group(1).strip() if ch else "")
        low=new.lower(); bad=None
        if reason!="stop": bad="finish "+str(reason)
        elif len(new)<0.9*len(ticket): bad=f"short {len(new)}/{len(ticket)}"
        elif f"/usr/local/bin/{slug}" not in new: bad="no command path"
        elif any(w in low for w in ("reference program","reference implementation","fixture generator","hidden check","hidden fixture","this audit","reviewer")): bad="leak words"
        elif new.strip()==ticket.strip() or changes.strip().lower() in ("none","- none"): bad="unchanged"
        elif idg(task)!=ci: bad="digest moved"
        if bad:
            mark.write_text(json.dumps(dict(changed=False,bad=bad,old=ci)))
            print(time.strftime("%H:%M:%S"),"FIX-KEEP",slug,"r%d"%rnd,bad,flush=True); return
        (HIST/f"{slug}.instruction_pre_fix{rnd}.md").write_text(inst)
        (task/"instruction.md").write_text(new.rstrip()+"\n"+footer)
        mark.write_text(json.dumps(dict(changed=True,old=ci,new=idg(task),changes=changes[:1500],old_len=len(ticket),new_len=len(new))))
        print(time.strftime("%H:%M:%S"),"FIXED",slug,"r%d"%rnd,len(ticket),"->",len(new),round(time.time()-t),"|",changes[:160].replace("\n"," "),flush=True)
    except Exception as e:
        mark.write_text(json.dumps(dict(changed=False,bad=f"{type(e).__name__}: {e}"[:300],old=ci)))
        print(time.strftime("%H:%M:%S"),"FIXERR",slug,type(e).__name__,str(e)[:200],flush=True)
def prio(d):
    pr=jload(PR/f"{d.name}.json") or {}
    # candidates a one-shot solver already passes are the least likely to be hard for the 27B: they go last
    easy=pr.get("status") in ("covered","perf-uncovered") and (pr.get("full_before") or 0)>0
    return (1 if easy else 0, d.name)
inflight={}
with F.ThreadPoolExecutor(max_workers=300) as pool:
    while True:
        if (ROOT/"ctl"/"spec_stop").exists(): break
        for k in [k for k,f in inflight.items() if f.done()]: del inflight[k]
        for d in sorted([d for d in CAND.iterdir() if d.is_dir()],key=prio):
            if len(inflight)>=a.j: break
            slug=d.name
            if not d.is_dir() or slug in inflight or not (d/"instruction.md").exists(): continue
            if (PROG/f"{slug}.drop").exists(): continue
            ci,ct=idg(d),tdg(d)
            plan=(d/"tests"/"objectives.json").exists()
            pr=jload(PR/f"{slug}.json")
            if not plan:
                if not pr or pr.get("idg")!=ci or pr.get("tdg_after")!=ct:
                    # a rewritten instruction is judged at once; blind coverage and pruning follow when the text is final
                    marks=[jload(f) for f in PROG.glob(f"{slug}.fix*")]
                    if not any(m and m.get("changed") and m.get("new")==ci for m in marks): continue
            # latest judge record at this text
            recs=[jload(f) for f in sorted(JD.glob(f"{slug}.*.json"))]
            recs=[r for r in recs if r]
            bad=[r for r in recs if r.get("idg")==ci and r.get("tdg")==ct and r.get("ok") is None]
            cur=[r for r in recs if r.get("idg")==ci and r.get("tdg")==ct and (r.get("ok") is not None or len(bad)>=3)]
            if not cur:
                rnd=len(recs)
                inflight[slug]=pool.submit(judge,slug,ci,ct,rnd); continue
            r=cur[-1]
            if r.get("ok") is False and r.get("issues"):
                nfix=len(list(PROG.glob(f"{slug}.fix*")))
                if nfix<a.rounds and not (PROG/f"{slug}.fix{nfix}").exists() and (not a.fix_until or time.time()<a.fix_until):
                    inflight[slug]=pool.submit(fix,slug,ci,nfix,r["issues"])
        time.sleep(6)
