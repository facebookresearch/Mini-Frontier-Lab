import argparse, concurrent.futures as F, time, json, re, sys, traceback
from api import chat,ROOT
P=argparse.ArgumentParser()
P.add_argument("--dest",default="raw");P.add_argument("briefs");P.add_argument("--engine",default="d");P.add_argument("-j",type=int,default=56);P.add_argument("--prompt",default="cli_prompt");P.add_argument("--thinking",action="store_true");P.add_argument("--limit",type=int,default=14500)
args=P.parse_args()
prompt=(ROOT/args.prompt).read_text()
def work(line):
    slug,brief=line.strip().split("|",1)
    path=ROOT/args.dest/(slug+".txt")
    if path.exists():return
    (ROOT/"ideas"/slug).write_text(brief)
    (ROOT/"queue"/slug).write_text(args.prompt)
    for i in range(3):
        try:
            before=time.time()
            body,reason,usage=chat([dict(role="system",content=prompt),dict(role="user",content=(f"Task name {slug}. Required SQL file /work/{slug}.sql.\nBrief: {brief}" if args.prompt=="sql_prompt" else f"Executable /usr/local/bin/{slug}.\nBrief: {brief}"))],args.engine,args.limit,0.62,args.thinking)
            if reason=="length" and i==0:
                (ROOT/"progress"/(slug+".partial")).write_text(body)
                continue
            if len(body)<500:raise ValueError((reason,body[:100]))
            tmp=path.with_suffix(".writing")
            tmp.write_text(body);tmp.replace(path)
            print(time.strftime("%H:%M:%S"),slug,reason,usage["completion_tokens"],round(time.time()-before),flush=True)
            return
        except Exception as e:
            print(slug,type(e).__name__,str(e)[:300],flush=True);time.sleep(3)
with F.ThreadPoolExecutor(max_workers=args.j) as pool:
    list(pool.map(work,[l for l in (ROOT/args.briefs).read_text().splitlines() if l.strip() and not l.startswith("#")]))
