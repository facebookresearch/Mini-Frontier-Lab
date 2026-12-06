import argparse,concurrent.futures as F,time
from api import ROOT,chat
from sections import parse
p=argparse.ArgumentParser();p.add_argument('briefs');p.add_argument('kind',choices=['perf','source']);p.add_argument('-j',type=int,default=50);a=p.parse_args()
auth=(ROOT/(a.kind+'_prompt')).read_text();scprompt=(ROOT/'scenario_prompt').read_text()
def worker(line):
    slug,brief=line.split('|',1)
    (ROOT/'ideas'/slug).write_text(brief);(ROOT/'queue'/slug).write_text(a.kind+'_prompt')
    target=ROOT/('raw'+a.kind)/(slug+'.txt');half=ROOT/'half'/(slug+'.txt')
    if target.exists():return
    start=time.time()
    for attempt in range(3):
        try:
            if not half.exists():
                txt,reason,usage=chat([dict(role='system',content=auth),dict(role='user',content=f'Required executable /usr/local/bin/{slug}. Technical brief: {brief}')],'d',19000,0.6,True)
                parts=parse(txt)
                if not {'TICKET','PROGRAM',('BASELINE' if a.kind=='perf' else 'COMPANION')} <= set(parts):
                    raise ValueError('missing program sections')
                half.write_text('\n'.join('=== '+k+' ===\n'+s for k,s in parts.items()))
            draft=half.read_text()
            text,reason,usage=chat([dict(role='system',content=scprompt),dict(role='user',content=f'{("PERFORMANCE" if a.kind=="perf" else "COMPANION")} task {slug}.\n'+draft)],'d',15000,0.47,True)
            sections=parse(text)
            if 'SCENARIOS' not in sections:raise ValueError("missing scenario section")
            out=target.with_suffix('.writing');out.write_text(draft+'\n=== SCENARIOS ===\n'+sections['SCENARIOS']);out.replace(target)
            print(time.strftime('%H:%M:%S'),slug,round(time.time()-start),flush=True);return
        except Exception as e:print('retry',slug,str(e)[:130],flush=True)
with F.ThreadPoolExecutor(max_workers=a.j) as pool:
    list(pool.map(worker,[l for l in (ROOT/a.briefs).read_text().splitlines() if l and not l.startswith('#')]))
