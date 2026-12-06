import argparse, concurrent.futures as F, time, json, re, sys, traceback, random
from api import chat,ROOT
P=argparse.ArgumentParser()
P.add_argument("briefs");P.add_argument("--dest",default="raw");P.add_argument("-j",type=int,default=120);P.add_argument("--prompt",default="cli_prompt")
P.add_argument("--limit",type=int,default=17000);P.add_argument("--budget",type=int,default=5000);P.add_argument("--fams",default="");P.add_argument("--max",type=int,default=100000)
args=P.parse_args()
prompt=(ROOT/args.prompt).read_text()
HINT={"sql":"(Originally a SQL/database brief: recast as a CLI over JSON/CSV or SQLite files built with the stdlib sqlite3 module; keep the core relational mechanism.)",
"repo":"(Originally a library repair brief: recast as a CLI that replays an operation script/trace against the described component and reports observable states.)",
"plan":"(Originally an optimization brief: the CLI must output the optimal objective value(s) and a canonical, uniquely defined plan; define tie-breaking so exactly one output is correct; keep instance sizes small enough for an exact algorithm.)",
"data":"(Originally a data-library brief: recast with stdlib only over precisely defined JSON/CSV/binary files; keep the core mechanism.)",
"witness":"(Originally a numeric/symbolic brief: use exact integer or rational arithmetic and a canonical unique output.)",
"native":"(Originally a native-toolchain brief: recast as a stdlib Python CLI over precisely defined local files; keep the core mechanism.)",
"artifact":"(Originally a source-to-target translation brief: define a canonical unique target output so that exact comparison is fair.)",
"source":"","cli":"","catalog":"","perf":""}
def work(item):
    fam,slug,brief=item
    path=ROOT/args.dest/(slug+".txt")
    if path.exists():return
    (ROOT/"ideas"/slug).write_text(fam+"|"+brief)
    for i in range(3):
        try:
            before=time.time()
            body,reason,usage,_=chat([dict(role="system",content=prompt),dict(role="user",content=f"Executable /usr/local/bin/{slug}.\nBrief: {brief} {HINT.get(fam,'')}")],"d",args.limit,0.62,True,budget=args.budget)
            if reason=="length" and i<2:
                (ROOT/"progress"/(slug+".partial")).write_text(body)
                print(time.strftime("%H:%M:%S"),slug,"LENGTH",usage.get("completion_tokens"),flush=True)
                continue
            if len(body)<500:raise ValueError((reason,body[:100]))
            tmp=path.with_suffix(".writing")
            tmp.write_text(body);tmp.replace(path)
            print(time.strftime("%H:%M:%S"),slug,reason,usage["completion_tokens"],(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),round(time.time()-before),flush=True)
            return
        except Exception as e:
            print(slug,type(e).__name__,str(e)[:300],flush=True);time.sleep(3)
items=[tuple(l.split("|",2)) for l in (ROOT/args.briefs).read_text().splitlines() if l.strip() and not l.startswith("#")]
if args.fams: items=[it for it in items if it[0] in args.fams.split(",")]
items=items[:args.max]
with F.ThreadPoolExecutor(max_workers=args.j) as pool:
    list(pool.map(work,items))
