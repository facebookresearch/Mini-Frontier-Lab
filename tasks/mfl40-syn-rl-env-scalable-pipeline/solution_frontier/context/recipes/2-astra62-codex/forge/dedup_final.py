from pathlib import Path
import concurrent.futures as F,json,re,sys,time,traceback
from api import ROOT,chat
from duplicates import key
fmt={'type':'json_schema','json_schema':{'name':'core_comparison','schema':{'type':'object','properties':{'core_a':{'type':'string','maxLength':310},'core_b':{'type':'string','maxLength':310},'same_core':{'type':'boolean'},'reason':{'type':'string','maxLength':450}},'required':['core_a','core_b','same_core','reason'],'additionalProperties':False}}}
def job(a,b):
    dest=ROOT/'full-pairs'/(key(a,b)+'.json')
    try:
        def content(n):
            t=ROOT/'admitted'/n
            return (t/'instruction.md').read_text()[:15000]+'\nOriginating technical brief: '+(ROOT/'ideas'/n).read_text()
        prompt="""Decide whether these original Linux terminal tasks are near-duplicates for a training collection. Compare the central engineering operation and the reasoning/code a solver must produce, considering the actual contracts. A changed interface, data format, story or naming for essentially the same problem counts as one. A shared domain, representation, algorithmic tool or vocabulary alone is insufficient. E.g. constructing an index vs repairing a broken checkout build are different, even if both use the same file format. Do not flag merely because both involve 'decoding', 'optimization', a graph, a merge, etc. If much the same mapping/state transitions/algorithm and corner cases implement both with small interface changes, same_core=true. State the specific procedure and decision."""
        out,reason,usage=chat([dict(role='system',content=prompt),dict(role='user',content='A. '+a+'\n'+content(a)+'\n\nB. '+b+'\n'+content(b))],'d',5600,0.28,True,budget=1500,json_mode=fmt)
        j=json.loads(out);j.update(a=a,b=b)
        dest.write_text(json.dumps(j,indent=1));print('same' if j['same_core'] else 'different',a,b,flush=True)
    except Exception as e:print('pair',a,b,str(e)[:100],flush=True)
def main():
    live={};seen=set()
    with F.ThreadPoolExecutor(max_workers=9) as pool:
        while True:
            possible=[]
            for p in (ROOT/'duplicates').glob('*.json'):
                try:
                    val=json.loads(p.read_text())
                    if val.get('duplicate'):possible.append((val['a'],val['b']))
                except ValueError:pass
            for p in (ROOT/'catalog-pairs').glob('*.json'):
                try:possible.extend(json.loads(p.read_text()))
                except ValueError:pass
            for a,b in sorted(set(tuple(sorted(z)) for z in possible)):
                kk=key(a,b)
                if kk in seen or (ROOT/'full-pairs'/(kk+'.json')).is_file():continue
                if not all((ROOT/'admitted'/n/'instruction.md').is_file() for n in (a,b)):continue
                if len(live)>=9:break
                seen.add(kk);live[pool.submit(job,a,b)]=kk
            for f in list(live):
                if f.done():f.result();del live[f]
            time.sleep(8)
if __name__=='__main__':main()
