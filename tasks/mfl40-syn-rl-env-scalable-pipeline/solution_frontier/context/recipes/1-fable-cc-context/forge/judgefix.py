"""Targeted ticket fix for candidates the proxy judge flagged (complete/consistent/tests_relevant/formats_exact).
The reference and fixtures are fixed; the ticket is revised to state what the reference does for each real finding.
Marker progress/<slug>.jfix = {changed, old_dg, new_dg, ...}.   python3 judgefix.py -j 60"""
import argparse, concurrent.futures as F, json, re, time, hashlib, shutil
from pathlib import Path
from api import chat, ROOT
P=argparse.ArgumentParser(); P.add_argument("-j",type=int,default=60)
a=P.parse_args()
SYS=(ROOT/"audit_prompt").read_text()+"""

ADDITIONAL INPUT FOR THIS PASS: an independent reviewer compared the ticket with the hidden checks and reported the findings listed under REVIEWER FINDINGS. Verify each finding against the reference program and the fixture generator. If a finding is real (the ticket omits, misstates or contradicts a behavior that the reference has and the fixtures exercise), revise the ticket so that it states exactly what the reference does. If a finding is not real, change nothing for it. Apart from that, keep the ticket text as it is (it has already been audited once); never weaken or delete correct requirements."""
PROG=ROOT/"progress"; HIST=ROOT/"history"; CAND=ROOT/"candidates"; LOG=ROOT/"auditlog"
def dg(task):
    h=hashlib.sha256()
    for rel in ("instruction.md","tests/cases.py","solution/solve.sh"):
        p=task/rel
        if p.exists(): h.update(p.read_bytes())
    return h.hexdigest()[:16]
def jload(p):
    try: return json.loads(p.read_text())
    except Exception: return None
def reference(task):
    s=(task/"solution"/"solve.sh").read_text()
    return re.search(r"<<'RSI_PROGRAM_EOF'\n(.*?)\nRSI_PROGRAM_EOF",s,flags=re.S).group(1)
def work(slug,issues,old_dg,mark):
    task=CAND/slug
    try:
        inst=(task/"instruction.md").read_text()
        cut=inst.find("\n## Worked example and acceptance")
        ticket=inst[:cut].rstrip() if cut>0 else inst
        footer=inst[cut:] if cut>0 else ""
        cases=(task/"tests"/"cases.py").read_text()
        if len(cases)>14000: cases=cases[:14000]+"\n# [truncated]\n"
        user=(f"Command: /usr/local/bin/{slug}\n\n=== TICKET DRAFT ===\n{ticket}\n\n=== REVIEWER FINDINGS ===\n"+"\n".join("- "+str(i) for i in issues)
              +f"\n\n=== REFERENCE PROGRAM ===\n{reference(task)}\n\n=== FIXTURE GENERATOR ===\n{cases}\n")
        t=time.time()
        body,reason,usage,_=chat([dict(role="system",content=SYS),dict(role="user",content=user)],"d",20000,0.3,True,budget=5000)
        (LOG/f"{slug}.jfix.txt").write_text(user+"\n\n######## MODEL ########\n"+body)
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
        elif dg(task)!=old_dg: bad="digest moved"
        if bad:
            mark.write_text(json.dumps(dict(changed=False,bad=bad,old_dg=old_dg)))
            print(time.strftime("%H:%M:%S"),"JFIX-KEEP",slug,bad,flush=True); return
        (HIST/f"{slug}.ticket_pre_jfix.md").write_text(inst)
        try: shutil.copy(ROOT/"judge"/f"{slug}.json",HIST/f"{slug}.judge_pre_jfix.json")
        except Exception: pass
        for base in (CAND/slug, ROOT/"work"/slug):
            if base.exists(): (base/"instruction.md").write_text(new.rstrip()+footer)
        if not (PROG/f"{slug}.final").exists(): (PROG/f"{slug}.final").write_text("jfix")
        mark.write_text(json.dumps(dict(changed=True,old_dg=old_dg,new_dg=dg(task),changes=changes[:1500],old=len(ticket),new=len(new))))
        print(time.strftime("%H:%M:%S"),"JFIXED",slug,len(ticket),"->",len(new),round(time.time()-t),"|",changes[:160].replace("\n"," "),flush=True)
    except Exception as e:
        mark.write_text(json.dumps(dict(changed=False,bad=f"{type(e).__name__}: {e}"[:300],old_dg=old_dg)))
        print(time.strftime("%H:%M:%S"),"JFERR",slug,type(e).__name__,str(e)[:200],flush=True)
KEYS=("complete","consistent","tests_relevant","formats_exact")
inflight={}
with F.ThreadPoolExecutor(max_workers=200) as pool:
    while True:
        if (ROOT/"ctl"/"jfix_stop").exists(): break
        for k in [k for k,f in inflight.items() if f.done()]: del inflight[k]
        for jdir,mk in (("judge","jfix"),("judge2","jfixd"),("judge3","jfix3")):
          for f in sorted((ROOT/jdir).glob("*.json")):
            if len(inflight)>=a.j: break
            r=jload(f)
            if not r or r.get("ok") is not False: continue
            slug=r["slug"]
            if slug in inflight or (PROG/f"{slug}.qpass").exists(): continue
            marker=PROG/f"{slug}.{mk}"
            if marker.exists():
                # another round only when the previous fix was applied, the ticket was re-judged at the new digest and is still flagged
                jm=jload(marker) or {}
                if not (jm.get("changed") and jm.get("new_dg")==r.get("dg") and not (PROG/f"{slug}.jfix2").exists()): continue
            task=CAND/slug
            if not task.exists() or dg(task)!=r.get("dg"): continue
            v=r.get("verdict",{}); issues=v.get("issues") or []
            if not issues or not any(v.get(k) is not True for k in KEYS): continue
            # only final candidates (the fairness chain is finished for them)
            dpass=False
            for g in (ROOT/"xs"/"d").glob(f"{slug}.*.json"):
                x=jload(g)
                if x and x.get("dg")==r["dg"] and x.get("ok"): dpass=True
            if not dpass and not (PROG/f"{slug}.final").exists(): continue
            if marker.exists(): (PROG/f"{slug}.jfix2").write_text("1")
            inflight[slug]=pool.submit(work,slug,issues,r["dg"],marker)
        time.sleep(10)
