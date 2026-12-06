import concurrent.futures as F,json,time,traceback,re
from pathlib import Path
from api import ROOT,chat
from sharedhash import digest
QA=ROOT/'qa';QA.mkdir(exist_ok=True)
def parse_json(text):
    parser=json.JSONDecoder()
    objs=[]
    for m in re.finditer(r'\{',text):
        try:
            x,_=parser.raw_decode(text[m.start():])
            if isinstance(x,dict) and x.get('decision') in ('accept','repair'):objs.append(x)
        except Exception:pass
    if not objs:raise ValueError('No judgment JSON')
    return objs[-1]
def judge(t,key,fast=False):
    loc=QA/t.name;loc.mkdir(exist_ok=True)
    response=loc/(key+'.json')
    if response.exists():return
    # The revised source has the exact teacher program and fixture code.
    final=ROOT/'revisions'/t.name/'final.txt'
    if final.exists():source=final.read_text()
    else:
        source='\n'.join(f'=== {f.relative_to(t)} ===\n'+f.read_text(errors='replace') for f in sorted(t.rglob('*')) if f.is_file() and f.stat().st_size<20000 and f.suffix in ('.sql','.py','.md'))
    sample=t/'environment/work/EXAMPLE.md'
    extra=sample.read_text(errors='replace')[:4500] if sample.is_file() else ''
    request='Actual final ticket:\n'+(t/'instruction.md').read_text()+'\n\nPublic computed example:\n'+extra+'\n\nTask sources:\n'+source
    try:
        text,reason,usage=chat([dict(role='system',content=(ROOT/'qa_prompt').read_text()),dict(role='user',content=request[:180000])],'d',3400 if fast else 10500,0.12,not fast,budget=2400,json_mode=fast)
        (loc/(key+'.reply')).write_text(text)
        val=parse_json(text);val.update(hash=key,task=t.name)
        tmp=response.with_suffix('.writing');tmp.write_text(json.dumps(val,indent=2));tmp.replace(response)
        print(time.strftime('%H:%M:%S'),t.name,val['decision'],val['difficulty'],flush=True)
    except Exception as e:
        (loc/(key+'.error')).write_text(traceback.format_exc()[-1000:]);print('qa error',t.name,str(e)[-120:],flush=True)
def main():
    running={};seen=set()
    with F.ThreadPoolExecutor(max_workers=32) as pool:
        while True:
            for t in sorted((ROOT/'admitted').iterdir(),key=lambda t:t.stat().st_mtime_ns):
                if t.name.startswith('.') or not (t/'task.toml').is_file():continue
                version=digest(t)
                if version in seen or (QA/t.name/(version+'.json')).exists():continue
                if len(running)>=32:break
                seen.add(version);running[pool.submit(judge,t,version)]=t.name
            for f in list(running):
                if f.done():f.result();del running[f]
            time.sleep(4)
if __name__=='__main__':main()
