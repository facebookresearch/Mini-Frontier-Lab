import collections,concurrent.futures as F,json,time,traceback
from api import ROOT
from sharedhash import digest
from rollstats import getstats
from improve import go
def main():
    done=set();live={}
    with F.ThreadPoolExecutor(max_workers=30) as pool:
        while True:
            try:
                stats=getstats();todo=[]
                for d in (ROOT/'reviewed').iterdir():
                    if d.name.startswith('.') or not(d/'task.toml').exists():continue
                    s=d.name;k=digest(d)
                    if k in done or (ROOT/'improvelocks'/s).exists():continue
                    job=ROOT/'upgrades'/s/k
                    if (job/'finished').exists() or (job/'exhausted').exists():continue
                    hist=collections.Counter()
                    for f in (ROOT/'upgrades'/s).glob('*/reason.txt'):
                        if (f.parent/'finished').exists():hist[f.read_text().splitlines()[0]]+=1
                    kind=(ROOT/'queue'/s).read_text().strip();check=ROOT/'checkbooks'/(s+'.json')
                    if not check.exists():continue
                    admission=json.loads(check.read_text())
                    if admission['hash']!=k:continue
                    qa=ROOT/'qa'/s/(k+'.json');q=json.loads(qa.read_text()) if qa.exists() else {}
                    if kind=='plan_prompt' and not admission['success'] and hist['mechanical']<3:
                        f=ROOT/'checkbooks'/(s+'.failure');todo.append((0,s,k,'mechanical',f.read_text()[-3200:]));continue
                    if not admission['success']:continue
                    blind=ROOT/'blind'/s/k/'verdict.json'
                    if blind.is_file():
                        b=json.loads(blind.read_text())
                        if b.get('classification') in ('reference_defect','ticket_ambiguity') and hist['blind']<2:
                            xs=json.loads((blind.parent/'values.json').read_text())
                            bad=[a for a in xs if not a['agreed'] and (not b['case_name'] or a['case'].get('name') in b['case_name'])]
                            evidence=b['explanation']+'\n'+json.dumps((bad or [a for a in xs if not a['agreed']])[:2])[:7000]
                            todo.append((0,s,k,'blind',evidence));continue
                    if kind=='plan_prompt' and q.get('decision')=='repair' and hist['quality']<3:
                        todo.append((1,s,k,'quality','\n'.join(q['issues'])));continue
                    if q.get('decision')!='accept':continue
                    v=list(stats.get((s,k),{}).values())
                    if hist['hard']==0 and (v.count('S')>=2 and v.count('F')==0 or q.get('difficulty',5)<=2 and len(v)<2):
                        why=('Two or more completed attempts solved it with no finished failures.' if len(v)>=2 else 'Independent technical review rated the core 1-2/5 in difficulty. Its assessment: '+q.get('challenge',''))
                        todo.append((2,s,k,'hard',why))
                for _,s,k,m,why in sorted(todo):
                    if len(live)>=30:break
                    done.add(k);live[pool.submit(go,s,k,m,why)]=s
                for f in list(live):
                    if f.done():f.result();del live[f]
            except Exception as e:print('supplement',repr(e)[-200:],flush=True)
            time.sleep(6)
if __name__=='__main__':main()
