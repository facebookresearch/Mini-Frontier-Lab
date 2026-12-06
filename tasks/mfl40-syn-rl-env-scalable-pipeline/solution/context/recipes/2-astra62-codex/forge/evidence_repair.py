import collections,concurrent.futures as F,json,re,time,traceback
from api import ROOT
from sharedhash import digest
from improve import go
def issues(t,k):
    name=t.name
    manual=ROOT/'specific-findings'/name/(k+'.txt')
    if manual.is_file():return 'observed',manual.read_text()
    a=ROOT/'public-check'/name/k/'verdict.json'
    if a.is_file():
        q=json.loads(a.read_text())
        if q['decision']=='broken_claim':return 'public',q['evidence']+'\n'+q['fix']+'\nExecution details:\n'+(a.parent/'executions.json').read_text()[-2400:]
    d=ROOT/'differentials'/name/k/'verdict.json'
    if d.is_file():
        q=json.loads(d.read_text())
        if q['verdict'] in ('ambiguous_ticket','reference_or_fixture_bug'):
            return 'differential',q['case']+': '+q['evidence']+'\n'+q['repair']+'\nActual observations:\n'+(d.parent/'observed.txt').read_text(errors='replace')[:3600]
    return None,''
def main():
    seen=set();active={}
    with F.ThreadPoolExecutor(max_workers=24) as pool:
        while True:
            for t in (ROOT/'reviewed').iterdir():
                if t.name.startswith('.') or not (t/'task.toml').exists():continue
                k=digest(t);n=t.name
                if k in seen or (ROOT/'improvelocks'/n).exists():continue
                m,reason=issues(t,k)
                if not m:continue
                prior=list((ROOT/'upgrades'/n).glob('*/reason.txt'))
                if sum(p.read_text().splitlines()[0]==m and (p.parent/'finished').exists() for p in prior)>=3:continue
                if len(active)>=24:break
                seen.add(k);active[pool.submit(go,n,k,m,reason)]=n
            for f in list(active):
                if f.done():f.result();del active[f]
            time.sleep(7)
if __name__=='__main__':main()
