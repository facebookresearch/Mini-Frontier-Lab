import argparse, concurrent.futures as F, time, json
from api import ROOT,chat
p=argparse.ArgumentParser();p.add_argument('briefs');p.add_argument('-j',type=int,default=70);p.add_argument('--engine',default='d');a=p.parse_args()
template=(ROOT/'repospec').read_text();profiles=json.loads((ROOT/'profiles.json').read_text())
def worker(line):
    slug,profile,brief=line.split('|',2)
    (ROOT/'ideas'/slug).write_text(brief);(ROOT/'queue'/slug).write_text('repospec')
    (ROOT/'profiles'/slug).write_text(profile)
    path=ROOT/'rawrepo'/(slug+'.txt')
    if path.exists():return
    user=f"Repository {slug}. Profile {profile}: substrate base {profiles[profile][0]}, apt packages {profiles[profile][1] or 'none'}, Python 3 stdlib.\nIssue brief: {brief}"
    for i in range(3):
        try:
            start=time.time()
            text,reason,usage=chat([dict(role='system',content=template),dict(role='user',content=user)],a.engine,20500,0.59,True)
            if reason=='length' and i<1:continue
            tmp=path.with_suffix('.writing');tmp.write_text(text);tmp.replace(path)
            print(time.strftime('%H:%M:%S'),slug,reason,usage['completion_tokens'],round(time.time()-start),flush=True)
            return
        except Exception as e:print(slug,type(e).__name__,str(e)[:200],flush=True);time.sleep(2)
with F.ThreadPoolExecutor(max_workers=a.j) as pool:
    list(pool.map(worker,[l for l in (ROOT/a.briefs).read_text().splitlines() if l and not l.startswith('#')]))
