import collections,json,re,time,subprocess,urllib.request
from api import ROOT
from sharedhash import digest

def measurements():
    with urllib.request.urlopen('http://127.0.0.1:8001/metrics',timeout=6) as r:txt=r.read().decode()
    rv={}
    for label in ('num_requests_running','num_requests_waiting','kv_cache_usage_perc'):
        rv[label]={int(rank):float(v) for rank,v in re.findall(r'^vllm:'+label+r'\{engine="(\d+)",[^\n]+?\} ([\d.]+)',txt,re.M)}
    return rv

def submit(tasks,first,k,rank):
    name='validation-'+str(time.time_ns());lst=ROOT/'waves'/(name+'.list');lst.write_text('\n'.join(t.name for t in tasks)+'\n')
    with (ROOT/'waves'/(name+'.log')).open('w') as log:
        subprocess.Popen(['python3',str(ROOT/'sample_batch.py'),name,'--source','admitted','--list',str(lst),'--start',str(first),'--rank',str(rank),'-n',str(len(tasks)),'-k',str(k),'-w',str(len(tasks)*k)],stdout=log,stderr=subprocess.STDOUT)
    print(time.strftime('%H:%M:%S'),rank,name,len(tasks),f'seeds {first}-{first+k-1}',flush=True)
def main():
    last={0:0,1:0}
    while True:
        try:
            m=measurements()
            eligible=[]
            for rank in (0,1):
                running=m['num_requests_running'][rank];waiting=m['num_requests_waiting'][rank];kv=m['kv_cache_usage_perc'][rank]
                if time.time()-last[rank]>65 and running+waiting<93 and waiting<3 and (kv<0.90 or running<35):
                    eligible.append((running+waiting+20*kv,rank))
            if eligible:
                _,rank=min(eligible);running=m['num_requests_running'][rank]
                booked=collections.defaultdict(set)
                for f in (ROOT/'registry').glob('*.json'):
                    try:j=json.loads(f.read_text());first=j.get('start',1);booked[j['task'],j['digest']].update(range(first,first+j['k']))
                    except (OSError,ValueError):continue
                pools=collections.defaultdict(list)
                for t in (ROOT/'admitted').iterdir():
                    if t.name.startswith('.') or not (t/'task.toml').exists():continue
                    key=digest(t);ss=booked[t.name,key]
                    if {1,2,3,4}<=ss:continue
                    qa=ROOT/'qa'/t.name/(key+'.json');j=json.loads(qa.read_text()) if qa.exists() else {}
                    if j.get('decision')=='repair':continue
                    first=1 if 1 not in ss else 3 if 3 not in ss else 0
                    if first:pools[first].append((0 if j.get('decision')=='accept' else 1,-j.get('difficulty',3),key,t))
                choice=1 if len(pools[1])>=4 else 3 if len(pools[3])>=4 else 0
                if choice:
                    count=min(24,max(5,int((108-running)/2)))
                    targets=[t for _,_,_,t in sorted(pools[choice])[:count]]
                    submit(targets,choice,2,rank);last[rank]=time.time();time.sleep(9)
        except Exception as e:print('scheduler',type(e).__name__,str(e)[-150:],flush=True)
        time.sleep(6)
if __name__=='__main__':main()
