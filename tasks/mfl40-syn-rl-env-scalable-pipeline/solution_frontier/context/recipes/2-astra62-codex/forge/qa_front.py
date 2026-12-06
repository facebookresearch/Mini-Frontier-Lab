from concurrent.futures import ThreadPoolExecutor
import json,os,time,traceback
from pathlib import Path
from api import ROOT,chat
from actuals import materials
from quality3 import FMT
from selection import read
D=ROOT/'frozen-qa';D.mkdir(exist_ok=True)
def inspectrow(r):
    n,k=r['name'],r['key'];d=D/n;d.mkdir(exist_ok=True);dest=d/(k+'.json')
    try:
        path=Path(r['path'])
        src=materials(path)+'\nActual verifier semantics:\n'+(path/'tests'/'verify.py').read_text()[:13500]
        for f in sorted((path/'tests').iterdir()):
            if f.name=='schema.sql' or f.name=='contract.py':src+='\n'+f.name+'\n'+f.read_text()[:18000]
        msg=(ROOT/'qa_prompt').read_text()+'''\nYou are reviewing the frozen exact project. Reference, untouched, and touch-probe repeatability have already been tested. Independently evaluate the actual documented and observed behaviors. Do not confuse private fixtures with public API. Each name after environment/project/ or environment/work/ maps directly into /work/. A public normative source is part of the specification when the ticket says so. Variable valid solutions require semantic evaluation; legitimately canonical outputs can be compared directly. For each repair finding cite a code or fixture and a concrete contradiction. Allow normal standard library dependencies and check pins in all actual installation statements.'''
        ans,stop,usage=chat([dict(role='system',content=msg),dict(role='user',content=src[:168000])],'q',1950,.2,False,json_mode=FMT,timeout=1300)
        v=json.loads(ans)
        if stop!='stop' or not v.get('decision') in ('accept','repair'):return
        if v['decision']=='accept':v['issues']=[]
        elif not v.get('issues'):return
        v.update(hash=k,task=n,reviewer='Qwen frozen content review')
        dest.write_text(json.dumps(v,indent=1))
        primary=ROOT/'qa'/n/(k+'.json');primary.parent.mkdir(exist_ok=True)
        if v['decision']=='repair':
            sp=ROOT/'specific-findings'/n/(k+'.txt');sp.parent.mkdir(exist_ok=True)
            if not sp.exists():sp.write_text('Independent review of exact assembled checkout and comparator: '+'\n'.join(v['issues']))
        try:os.link(dest,primary)
        except FileExistsError:pass
        print(time.strftime('%H:%M:%S'),n,v['decision'],flush=True)
    except Exception:(d/(k+'.diag')).write_text(traceback.format_exc()[-1200:])
def main():
    seen=set();pending={}
    with ThreadPoolExecutor(max_workers=27) as pool:
        while True:
            rows=read(ROOT/'selection/rows.json',[]);selected={r['name'] for r in read(ROOT/'selection/chosen.json',[])}
            waiting=[r for r in rows if r['quality'] is None and set(r['flags'])=={'qa_pending'} and r['name'] not in selected and r['key'] not in seen and not (D/r['name']/(r['key']+'.json')).exists()]
            for r in sorted(waiting,key=lambda r:(-r['samples'].count('F'),-r['latest'],-r['score'])):
                if len(pending)>=27:break
                seen.add(r['key']);pending[pool.submit(inspectrow,r)]=r['name']
            for f in list(pending):
                if f.done():f.result();del pending[f]
            time.sleep(6)
if __name__=='__main__':main()
