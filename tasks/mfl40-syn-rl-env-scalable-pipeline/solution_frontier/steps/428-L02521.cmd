cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
p=Path('microcohort.py');s=p.read_text()
a=s.index("m=urllib.request.urlopen(");b=s.index("\n   except Exception",a)
s=s[:a]+'''m=urllib.request.urlopen('http://127.0.0.1:8001/metrics',timeout=5).read().decode()
    def per(metric,r):return float(next(line for line in m.splitlines() if line.startswith('vllm:'+metric+'{engine="'+str(r)+'"')).rsplit(' ',1)[1])
    rank=min((0,1),key=lambda r:per('kv_cache_usage_perc',r)+.025*per('num_requests_waiting',r));kv=per('kv_cache_usage_perc',rank);w=per('num_requests_waiting',rank)'''+s[b:]
s=s.replace('live>=279','live>=325').replace('279-live','325-live').replace('ex.submit(launch,group,k,0)','ex.submit(launch,group,k,rank)').replace("if idx not in panel and (S or F):continue","if idx not in panel and (S or F) and F==0:continue")
s=s.replace("if f=='archive' and not st.get('extended') and int(h[:2],16)%3:continue","if f=='archive' and not st.get('extended') and int(h[:2],16)%3:continue")
s=s.replace("if idx not in panel and any(z.get('n')==n for z in panel.values()):continue","if idx not in panel and f!='corrected' and any(z.get('n')==n for z in panel.values()):continue")
s=s.replace("score=8*(f=='corrected')","score=8*(f=='corrected')+5*F+2.5*(f in ('campaign','stress','repo'))")
p.write_text(s)
p=Path('rank_sample.py');s=p.read_text().replace('live>=244','live>=316').replace('244-live','316-live').replace('own>=72','own>=110').replace('72-own','110-own').replace('min(9,110-own','min(5,110-own').replace("if len(used)>0 and F==0:continue","if len(used)>0 and F==0:continue").replace("'stress','campaign'","'stress','campaign','repo'").replace("'scan':17,","'repo':23,'scan':17,")
p.write_text(s)
p=Path('near_mechanism.py');s=p.read_text().replace("for q in ('equations.py','plan.py'):","if (cd/'readback.c').is_file() and not (sol/'equations.py').is_file():return (cd/'readback.c').read_text().split('word measurement(',1)[-1]\n  for q in ('equations.py','plan.py'):")
p.write_text(s)
PY
true
python3 -u microcohort.py > logs/microcohort3 2>&1