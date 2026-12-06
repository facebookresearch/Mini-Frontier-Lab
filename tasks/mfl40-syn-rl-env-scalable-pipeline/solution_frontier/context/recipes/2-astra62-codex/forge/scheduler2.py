from api import ROOT
from sharedhash import digest
from pathlib import Path
import collections,json,time,subprocess,urllib.request,re,random
def submit(tasks,first,k):
    name='validation-'+str(time.time_ns());lst=ROOT/'waves'/(name+'.list')
    lst.write_text('\n'.join(t.name for t in tasks)+'\n')
    with (ROOT/'waves'/(name+'.log')).open('w') as log:
        subprocess.Popen(['python3',str(ROOT/'sample_batch.py'),name,'--source','admitted','--list',str(lst),'--start',str(first),'-n',str(len(tasks)),'-k',str(k),'-w',str(min(60,len(tasks)*k))],stdout=log,stderr=subprocess.STDOUT)
    print(time.strftime('%H:%M:%S'),name,len(tasks),f'seeds {first}:{first+k-1}',flush=True)
def main():
    while True:
        try:
            booked=collections.defaultdict(set);pending=0
            for d in (ROOT/'studies').iterdir():
                ls=d/'tasks.list'
                if not ls.exists():continue
                for slug in ls.read_text().split():
                    f=ROOT/'registry'/(d.name+'-'+slug+'.json')
                    if not f.exists():continue
                    q=json.loads(f.read_text());first=q.get('start',1)
                    for sd in range(first,first+q['k']):
                        booked[(slug,q['digest'])].add(sd)
                        if not (d/'samples/run'/f'{slug}--seed-{sd}'/'result.json').exists():pending+=1
            with urllib.request.urlopen('http://127.0.0.1:8001/metrics',timeout=5) as r:metrics=r.read().decode()
            wait=sum(map(float,re.findall(r'^vllm:num_requests_waiting\{[^\n]*?\} ([\d.]+)',metrics,re.M)))
            if pending<190 and wait<6:
                pools=collections.defaultdict(list)
                for t in sorted((ROOT/'admitted').iterdir()):
                    if t.name.startswith('.'):continue
                    key=digest(t);seeds=booked[t.name,key]
                    if {1,2,3,4}<=seeds:continue
                    qa=ROOT/'qa'/t.name/(key+'.json')
                    j=json.loads(qa.read_text()) if qa.exists() else {}
                    if j.get('decision')=='repair':continue
                    n=0 if j.get('decision')=='accept' else 1
                    first=1 if 1 not in seeds else 3 if 3 not in seeds else 0
                    if first:pools[first].append((n,key,t))
                choice=1 if len(pools[1])>=6 else 3 if len(pools[3])>=6 else 0
                if choice:
                    selected=[t for _,_,t in sorted(pools[choice])[:min(26,max(8,(220-pending)//2))]]
                    submit(selected,choice,2);time.sleep(8)
        except Exception as e:print(type(e).__name__,str(e)[-200:],flush=True)
        time.sleep(9)
if __name__=='__main__':main()
