import argparse,concurrent.futures as F,json,time
from api import ROOT,chat
from sections import parse
p=argparse.ArgumentParser();p.add_argument('briefs');p.add_argument('-j',type=int,default=54);a=p.parse_args()
pins=json.loads((ROOT/'pip_profiles.json').read_text())
def produce(line):
    slug,pf,brief=line.split('|',2);target=ROOT/'rawplan'/(slug+'.txt');h=ROOT/'planhalf'/(slug+'.txt')
    (ROOT/'ideas'/slug).write_text(brief);(ROOT/'profiles'/slug).write_text(pf);(ROOT/'queue'/slug).write_text('plan_prompt')
    if target.exists():return
    for n in range(3):
        try:
            if not h.exists():
                text,reason,usage=chat([{'role':'system','content':(ROOT/'plan_prompt').read_text()},{'role':'user','content':f'Name {slug}; installed optional libraries: {pins.get(pf,"none (Python stdlib)")}. Original technical brief: {brief}'}],'d',17500,0.57,True)
                parts=parse(text)
                if not {'TICKET','CONTRACT','PROGRAM'}<=set(parts):raise ValueError('missing planner section')
                h.write_text('\n'.join('=== '+k+' ===\n'+v for k,v in parts.items()))
            text,reason,usage=chat([dict(role='system',content=(ROOT/'plan_cases_prompt').read_text()),dict(role='user',content=h.read_text())],'d',13500,0.48,True)
            sections=parse(text)
            if 'SCENARIOS' not in sections:raise ValueError('missing scenarios')
            tmp=target.with_suffix('.writing');tmp.write_text(h.read_text()+'\n=== SCENARIOS ===\n'+sections['SCENARIOS']);tmp.replace(target)
            print(time.strftime('%H:%M:%S'),slug,flush=True);return
        except Exception as e:print('plan retry',slug,str(e)[-100:],flush=True)
with F.ThreadPoolExecutor(max_workers=a.j) as pool:
    list(pool.map(produce,[l for l in (ROOT/a.briefs).read_text().splitlines() if l and not l.startswith('#')]))
