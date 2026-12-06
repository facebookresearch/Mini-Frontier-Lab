from pathlib import Path
import concurrent.futures as F,json,time,traceback,sys,re
from api import ROOT,chat
from sharedhash import digest
from quality import parse_json
SCHEMA={"type":"object","properties":{"decision":{"type":"string","enum":["accept","repair"]},"issues":{"type":"array","maxItems":3,"items":{"type":"string","maxLength":620}},"difficulty":{"type":"integer","enum":[1,2,3,4,5]},"challenge":{"type":"string","maxLength":360},"confidence":{"type":"integer","enum":[1,2,3,4,5]}},"required":["decision","issues","difficulty","challenge","confidence"],"additionalProperties":False}
FMT={"type":"json_schema","json_schema":{"name":"engineering_audit","schema":SCHEMA}}
def review(t,key):
    folder=ROOT/'qa'/t.name;folder.mkdir(exist_ok=True)
    final=folder/(key+'.json');source=ROOT/'revisions'/t.name/'final.txt'
    if not source.is_file() or final.exists():return
    draft=source.read_text()
    public=t/'environment/work/EXAMPLE.md'
    example=public.read_text(errors='replace')[:3500] if public.exists() else ''
    msg='Final instruction:\n'+(t/'instruction.md').read_text()+'\nPublic example:\n'+example+'\nActual starter/reference, scenarios and signatures:\n'+draft
    retry=(folder/(key+'.error')).is_file()
    engine='q' if retry else 'd'
    for i in range(3):
        try:
            # Cross-check earlier failed readings with the second served model.
            text,stop,usage=chat([dict(role='system',content=(ROOT/'qa_prompt').read_text()),dict(role='user',content=msg[:185000])],engine,8500 if engine=='d' else 2700,0.34,engine=='d',budget=2000,json_mode=FMT)
            (folder/(key+'.review-text')).write_text(text)
            j=parse_json(text)
            issues=j['issues']
            if j['decision']=='accept':j['issues']=[]
            elif not issues:raise ValueError('empty repair justification')
            j.update(task=t.name,hash=key,reviewer=engine)
            tmp=folder/(key+'.qnew');tmp.write_text(json.dumps(j,indent=2));tmp.replace(final)
            print(time.strftime('%H:%M:%S'),engine,t.name,j['decision'],j['difficulty'],flush=True);return
        except Exception as e:
            (folder/(key+'.qdiag')).write_text(traceback.format_exc()[-1400:])
            print('retry',t.name,engine,str(e)[-110:],flush=True);engine='q' if engine=='d' else 'd'
def main():
    active={};seen=set()
    with F.ThreadPoolExecutor(max_workers=30) as pool:
        while True:
            for t in sorted((ROOT/'admitted').iterdir(),key=lambda p:p.stat().st_mtime_ns):
                if t.name.startswith('.'):continue
                key=digest(t)
                if key in seen or (ROOT/'qa'/t.name/(key+'.json')).is_file():continue
                if len(active)>=30:break
                seen.add(key);active[pool.submit(review,t,key)]=t.name
            for f in list(active):
                if f.done():f.result();del active[f]
            time.sleep(5)
if __name__=='__main__':main()
