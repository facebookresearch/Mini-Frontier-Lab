from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,time,os,re,traceback
from audit import material,getjson
from pack import R,dg,write
from sample import read
from api import chat
D=R/'confirm';D.mkdir(exist_ok=True)
def work(n,h):
 p=R/'cand'/n;q=read(R/'qa'/(n+'.json'));ad=read(R/'adm'/(n+'.json'));v=read(R/'probe'/(n+'.json'))
 try:
  prompt="""Resolve a disputed technical specification audit. A prior auditor claimed a concrete mismatch. Independently trace the actual files to decide whether that exact criticism is true; reviewers sometimes hallucinate (e.g. the existence of common standard-library functions, sample bytes, or wrong field names) and positive tests on actual data sometimes miss clear prose contradictions. If the finding is real state the exact smallest correction. If not, state the concrete code or execution evidence that disproves it. Consider remaining material issues visible in the files as well. Public files referenced by the instruction are available to the worker. Only reject for a real unstated observable requirement or contradiction, incorrect reference on supported data, or broken interface/dependencies. Do not object to legitimate nonuniqueness accepted by the checker. When you confirm a defect, ok MUST be false, with nonempty issues and kind other than none. When you overturn the auditor, ok MUST be true, with empty issues and kind none. Return ONLY JSON {"ok":true|false,"hard":1..5,"kind":"none|prose|checker|implementation|profile|mixed","issues":["confirmed issue with evidence"],"reason":"specific proof for or against the prior claim"}. No praise, vague maybes or alternative input-domain inventions."""
  evidence='Prior report:\n'+json.dumps(q)+'\nMeasured evidence (admission: two true oracle runs, untouched and probes; independent replay where present):\n'+json.dumps({'admission':ad,'extra':v})+'\nFiles:\n'+material(p)
  s,reason,u,_=chat([dict(role='system',content=prompt),dict(role='user',content=evidence)],'q',2900,.15,False,json_mode=True)
  j=getjson(s);assert type(j['ok'])==bool
  j['raw_ok']=j.get('ok');j['ok']=j.get('kind')=='none' and not any(str(e).strip() for e in j.get('issues',[]))
  j.update(hash=h,reviewer='Qwen independent second read',first=q)
  write(D/(n+'.json'),json.dumps(j))
  print(time.strftime('%H:%M:%S'),n,'overturn' if j['ok'] else 'confirm',str(j.get('reason'))[:200],flush=True)
 except Exception as e:print('confirm error',n,str(e)[:150],flush=True)
def main():
 seen=set();pending={}
 with ThreadPoolExecutor(8) as ex:
  while not (R/'CONFIRM_STOP').exists():
   pending={k:v for k,v in pending.items() if not v.done()}
   for f in sorted((R/'qa').glob('*.json'),key=lambda f:f.stat().st_mtime):
    if len(pending)>=8:break
    q=read(f);n=f.stem;h=q.get('hash')
    if q.get('ok')!=False or (n,h) in seen or read(D/f.name).get('hash')==h or read(R/'stats'/f.name).get('hash')!=h:continue
    seen.add((n,h));pending[n]=ex.submit(work,n,h)
   time.sleep(3)
if __name__=='__main__':main()
