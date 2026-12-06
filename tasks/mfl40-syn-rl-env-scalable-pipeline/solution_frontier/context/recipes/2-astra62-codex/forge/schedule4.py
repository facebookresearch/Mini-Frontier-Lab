import collections,hashlib,json,time,traceback
from api import ROOT
from sharedhash import digest
from scheduler3 import measurements,submit
from rollstats import getstats
def balanced(pool,limit):
    groups=collections.defaultdict(list)
    for key,t in sorted(pool,key=lambda x:x[0]):
        groups[(ROOT/'queue'/t.name).read_text().strip()].append((key,t))
    chosen=[]
    while groups and len(chosen)<limit:
        for typ in sorted(groups,key=lambda g:groups[g][0][0]):
            chosen.append(groups[typ].pop(0)[1])
            if not groups[typ]:del groups[typ]
            if len(chosen)>=limit:break
    return chosen
def main():
    last={0:0,1:0};seq=0
    while True:
        try:
            m=measurements()
            eligible=[]
            for rank in (0,1):
                running=m['num_requests_running'][rank];waiting=m['num_requests_waiting'][rank];kv=m['kv_cache_usage_perc'][rank]
                if time.time()-last[rank]>70 and running+waiting<94 and waiting<3 and (kv<0.9 or running<35):
                    eligible.append((running+waiting+25*kv,rank))
            if eligible:
                _,rank=min(eligible);running=m['num_requests_running'][rank]
                avail=max(10,min(48,round(109-running)))
                booked=collections.defaultdict(set)
                for f in (ROOT/'registry').glob('*.json'):
                    j=json.loads(f.read_text());first=j.get('start',1);booked[j['task'],j['digest']].update(range(first,first+j['k']))
                st=getstats();firsts=[];seconds=[]
                for t in (ROOT/'admitted').iterdir():
                    if t.name.startswith('.') or not (t/'task.toml').is_file():continue
                    n=t.name;k=digest(t);ss=booked[n,k]
                    if {1,2,3,4}<=ss or (ROOT/'improvelocks'/n).exists():continue
                    qa=ROOT/'qa'/n/(k+'.json')
                    if not qa.exists():continue
                    q=json.loads(qa.read_text())
                    if q['decision']!='accept':continue
                    con=ROOT/'contracts'/n/k/'report.json'
                    if con.exists() and json.loads(con.read_text())['decision']=='repair':continue
                    stand=ROOT/'desk'/n/k/'result.json';desk=json.loads(stand.read_text())['reward'] if stand.exists() else None
                    diff=ROOT/'differentials'/n/k/'verdict.json';d=json.loads(diff.read_text()) if diff.exists() else {}
                    if d.get('verdict') in ('ambiguous_ticket','reference_or_fixture_bug'):continue
                    vals=list(st.get((n,k),{}).values())
                    # Prioritize stable contracts. Keep a mixture of difficulty levels and subject areas.
                    rankval=(0 if d.get('verdict')=='independent_solver_bug' else 1 if desk==0 else 2 if con.exists() else 3,
                             -q['difficulty'],hashlib.sha256(n.encode()).hexdigest())
                    if 1 not in ss:firsts.append((rankval,t))
                    elif 3 not in ss:
                        seconds.append(((0 if 'F' in vals else 1 if not vals else 2,-len(vals),*rankval),t))
                if seconds and (seq%3==0 or not firsts):
                    batch=balanced(seconds,max(3,avail//2));start,k=3,2
                elif firsts:
                    k=4 if seq%4==1 else 2;start=1;batch=balanced(firsts,max(3,avail//k))
                else:batch=[]
                if batch:
                    submit(batch,start,k,rank);seq+=1;last[rank]=time.time();time.sleep(10)
        except Exception:print(traceback.format_exc()[-1000:],flush=True)
        time.sleep(7)
if __name__=='__main__':main()
