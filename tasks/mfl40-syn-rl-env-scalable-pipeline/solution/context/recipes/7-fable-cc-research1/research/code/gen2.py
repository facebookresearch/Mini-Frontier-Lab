"""Method A2: two calls per brief.  Call 1 writes the rule-tagged reference program and the fixture generator;
call 2 (fresh context) writes the ticket LAST, from the program and the fixtures, as the normative specification."""
import argparse, concurrent.futures as F, time, json, re, sys, traceback, random
from api import chat,ROOT
from sections import parse
P=argparse.ArgumentParser()
P.add_argument("briefs");P.add_argument("--dest",default="raw_a2");P.add_argument("-j",type=int,default=90)
P.add_argument("--limit",type=int,default=24000);P.add_argument("--budget",type=int,default=6000);P.add_argument("--max",type=int,default=100000);P.add_argument("--p1",default="prompt_a2_p1")
args=P.parse_args()
p1=(ROOT/args.p1).read_text(); p2=(ROOT/"prompt_a2_p2").read_text()
def work(item):
    fam,slug,brief=item
    path=ROOT/args.dest/(slug+".txt")
    if path.exists():return
    (ROOT/"ideas"/slug).write_text(fam+"|"+brief)
    user=f"Executable /usr/local/bin/{slug}.\nBrief: {brief}"
    for i in range(3):
        try:
            before=time.time()
            msgs=[dict(role="system",content=p1),dict(role="user",content=user)]
            body,reason,usage,_=chat(msgs,"d",args.limit,0.62,True,budget=args.budget)
            sec=parse(body)
            if "PROGRAM" not in sec:
                blocks=re.findall(r"```(?:python|py)?\s*\n(.*?)```",body,flags=re.S)
                big=max(blocks,key=len) if blocks else ""
                if big.lstrip().startswith("#!") and len(big)>3000 and "SCENARIOS" not in sec: sec["PROGRAM"]=big
            if "PROGRAM" in sec and "SCENARIOS" not in sec and reason=="stop":
                msgs+=[dict(role="assistant",content=body),dict(role="user",content="Now output the === SCENARIOS === section exactly as specified (Python code defining cases()), and nothing else.")]
                body2,reason2,usage2,_=chat(msgs,"d",12000,0.62,True,budget=2000)
                if "=== SCENARIOS ===" not in body2: body2="=== SCENARIOS ===\n"+body2
                sec.update(parse(body2)); reason=reason2
            if "PROGRAM" not in sec or "SCENARIOS" not in sec or reason=="length":
                print(time.strftime("%H:%M:%S"),slug,"STEP1-BAD",reason,sorted(sec),usage.get("completion_tokens"),flush=True); continue
            nl=sec["PROGRAM"].count("\n")
            if nl<120:
                print(time.strftime("%H:%M:%S"),slug,"STEP1-SHORT",nl,flush=True)
                if i<2: continue
            u2=f"Executable /usr/local/bin/{slug}.\nBrief the tool was designed from: {brief}\n\n=== PROGRAM ===\n{sec['PROGRAM']}\n=== SCENARIOS ===\n{sec['SCENARIOS']}"
            tb,treason,tusage,_=chat([dict(role="system",content=p2),dict(role="user",content=u2)],"d",14000,0.4,True,budget=3000)
            if "=== TICKET ===" not in tb: tb="=== TICKET ===\n"+tb
            ts=parse(tb)
            if "TICKET" not in ts or treason=="length" or len(ts["TICKET"])<1500:
                print(time.strftime("%H:%M:%S"),slug,"STEP2-BAD",treason,len(tb),flush=True); continue
            out=f"=== TICKET ===\n{ts['TICKET']}\n=== PROGRAM ===\n{sec['PROGRAM']}\n=== SCENARIOS ===\n{sec['SCENARIOS']}"
            tmp=path.with_suffix(".writing"); tmp.write_text(out); tmp.replace(path)
            print(time.strftime("%H:%M:%S"),slug,"ok",nl,usage.get("completion_tokens"),tusage.get("completion_tokens"),round(time.time()-before),flush=True)
            return
        except Exception as e:
            print(slug,type(e).__name__,str(e)[:300],flush=True);time.sleep(3)
items=[tuple(l.split("|",2)) for l in (ROOT/args.briefs).read_text().splitlines() if l.strip() and not l.startswith("#")]
items=items[:args.max]
with F.ThreadPoolExecutor(max_workers=args.j) as pool:
    list(pool.map(work,items))
