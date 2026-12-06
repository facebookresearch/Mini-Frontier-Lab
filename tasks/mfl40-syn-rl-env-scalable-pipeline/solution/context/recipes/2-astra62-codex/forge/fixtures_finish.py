import concurrent.futures as F, json,re,time,traceback
from api import ROOT,chat
from sections import parse
from refine import serialized
FORMAT={'type':'json_schema','json_schema':{'name':'fixture_module','schema':{'type':'object','properties':{'python':{'type':'string'}},'required':['python'],'additionalProperties':False}}}
def job(t):
    key=t.stem
    d=ROOT/'fill-cases'/key;d.mkdir(parents=True,exist_ok=True)
    dest=ROOT/'rawplan'/(key+'.txt')
    if dest.is_file():return
    for i in range(3):
        try:
            system=(ROOT/'plan_cases_prompt').read_text()+"""\nUse the requested JSON schema instead of section markers. Put the complete Python module string in field 'python'. Authored sources are already correct API inputs; pay special attention to witnessing plans the actual validator accepts. Keep cases generated rather than handlisting long schedules. A small independent optimal value is optional. Every planted witness must be derived by construction. Include at least 12 diverse instances with a true attainable score and real conflict/coverage constraints."""
            txt,stop,usage=chat([dict(role='system',content=system),dict(role='user',content=t.read_text())],'d',12500,0.4,True,budget=2000,json_mode=FORMAT)
            code=json.loads(txt)['python'];compile(code,'instances.py','exec')
            if 'def instances(' not in code:raise ValueError('no instances')
            parts=parse(t.read_text());parts['SCENARIOS']=code
            out=d/'result.txt';out.write_text(serialized(parts))
            if not dest.exists():out.replace(dest)
            print(time.strftime('%H:%M:%S'),key,flush=True);return
        except Exception as e:(d/f'error-{i}').write_text(traceback.format_exc()[-1300:])
p=ROOT/'fill-cases';p.mkdir(exist_ok=True)
with F.ThreadPoolExecutor(max_workers=24) as pool:
    xs=[t for t in (ROOT/'planhalf').glob('*.txt') if not (ROOT/'rawplan'/t.name).exists()]
    list(pool.map(job,xs))
