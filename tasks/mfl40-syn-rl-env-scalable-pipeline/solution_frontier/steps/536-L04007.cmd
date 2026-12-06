cat >near_parallel.py <<'PY'
"""Screen nearest algorithmic neighbors with a second local reader, using behavior cards instead of filenames."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time,random,hashlib,shutil
from routed_q import request as qwen
import near_mechanism as mod
from pack import R
from sample import read
def route(msg,engine,max_tokens,temp,thinking=False,**kw):
 return qwen(msg,max_tokens,temp,kw.get('json_mode',False),.74)
def main():
 mod.chat=route;md=R/'mechanisms-q';pairs=R/'nearq';md.mkdir(exist_ok=True);pairs.mkdir(exist_ok=True);mod.D=md;mod.N=pairs
 rng=random.Random(7762);seen=set();isp=set();a={};b={};last=0;neighbors=[]
 with ThreadPoolExecutor(10) as ax,ThreadPoolExecutor(8) as bx:
  while not (R/'MECHANISM_STOP').exists():
   a={k:v for k,v in a.items() if not v.done()};b={k:v for k,v in b.items() if not v.done()};cards={};options=[];cores=mod.pick()
   for c,(v,n,p,st) in cores.items():
    if st.get('fam')=='fieldbook':src=(p/'solution/portable.py').read_text()
    elif st.get('fam')=='campaign-long':src=(p/'environment/work/twin.c').read_text().split('word measurement(',1)[-1]
    else:
     try:src=mod.source(p,st)
     except:continue
    h=hashlib.sha256((c+'\0'+src).encode()).hexdigest()
    j=read(md/(h+'.json')) or read(R/'mechanisms'/(h+'.json'))
    if j.get('operation'):cards[c]=j
    elif h not in seen:options.append((v+rng.random(),n,p,st,c,h,src))
   options.sort(reverse=True)
   for j in range(0,min(len(options),3*(10-len(a))),3):
    gr=options[j:j+3];seen.update(x[5] for x in gr);a[gr[0][5]]=ax.submit(mod.request,gr)
   if time.time()-last>35:
    vv={c:(x['operation']+' '+x.get('keywords',''),x['distinctive']) for c,x in cards.items() if x.get('distinctive')};neighbors=mod.sim_pairs(vv) if vv else [];last=time.time();print(time.strftime('%H:%M:%S'),len(vv),'grounded mechanisms,',len(neighbors),'neighbor pairs',flush=True)
   os=[z for z in neighbors if z[1] in cards and z[2] in cards and (z[1],z[2]) not in isp and not (pairs/(mod.key(z[1],z[2])+'.json')).is_file()]
   for j in range(0,min(len(os),8*(8-len(b))),8):
    gr=os[j:j+8];isp.update((x,y) for _,x,y in gr);b[gr[0][1:]]=bx.submit(mod.compare,gr,cards.copy())
   time.sleep(6)
if __name__=='__main__':main()
PY
python3 - <<'PY'
from pathlib import Path as P
p=P('select_rules.py');s=p.read_text().replace("*(R/'near2').glob('*.json')","*(R/'near2').glob('*.json'),*(R/'nearq').glob('*.json')");p.write_text(s)
p=P('final_report.py');s=p.read_text().replace("'near','near2','rank'","'near','near2','nearq','rank'").replace("in ('near','near2'):","in ('near','near2','nearq'):");p.write_text(s)
p=P('report_write.py');s=p.read_text().replace("for dr in ('near','near2')","for dr in ('near','near2','nearq')");s=s.replace("cp=[r for r in st.values() if r.get('c_source_solver')];","cp=[r for r in st.values() if r.get('c_source_solver') and r.get('fam') in ('synth','scan')];")
s=s.replace("timestamp=f'This is a running report", """shifts=[x for x in st.values() if x.get('fam')=='campaign-long'];fc=[x for x in st.values() if x.get('fam')=='fieldbook'];aged=Counter(read(x).get('ok') for x in (R/'aged').glob('*.json'));cross=Counter(read(x).get('ok') for x in (R/'crossqa').glob('*.json'));rc=len(list((R/'repo-drafts').glob('*/increment.py')));rw=len(list((R/'repo-drafts').glob('*/cases.py')));rq=len(list((R/'repo-drafts').glob('*/q-cases.py')));fok=len(list((R/'field-repair').glob('*/metric.json')));fer=len(list((R/'field-repair').glob('*/error')));rr=read(LOG/'final-validation.json')
 timestamp=f'This is a running report""")
s=s.replace("No model verdict is itself proof.","""No model verdict is itself proof. A second-model crosswalk flagged the rope grapheme query whose four-byte input yielded byte offset 6. The ELF and Python agreed in eight executed calls. The documentation promised ordinary offsets, but the old implementation really counts the current chunk prefix twice, returns an interior cluster offset of zero, and handles the next cluster specially at chunk ends. The right compatibility repair was to fix that guide and preserve its accurate worked example. Conversely, a reviewer asserted that decimal-accumulator accepted an empty value list. Both implementations returned exit 1 and empty stdout for encode 2 and equal 16-byte output for encode 2 1.25; the guide already required one or more values.""")
s=s.replace("- **Learner feedback and selection.**","""- **Evidence derived from operations.** A separate fieldbook branch replaces unverified generalizations with a searchable index of literal release procedures/argument declarations and controlled changes to the public sample transactions. It requires at least two successful *different* output/file effects from changed inputs, repeats each in distinct scratch directories and replays the shipped record file; the same new sessions join the native/Python verifier with all original jobs. {len(fc)} editions met these conditions, totaling {sum(u.get('changed_records',0) for u in fc)} controlled changes. The original domain core remains a single selection slot. Standalone Qwen clause-to-code reviews, separate from authentic agent attempts and with no access to agent trajectories, returned {cross[True]}/{sum(cross.values())} positive latest votes. Delayed repetitions of the actual admission at least 15 min after the first gave {aged[True]}/{sum(aged.values())} passing. A separate workflow recovery normalized executable names erroneously included as operands and archived *inputs only* if nine different ordinary-user transaction effects succeeded: {fok} recoveries, {fer} unsuccessful attempts logged. Native release still provides expected outputs.
- **Escalation and source-first integration.** The 14–26 tick shift arm required two or more misses in seven fresh orders for an expanded chronology-first DFS (35,000 transitions/4.5 CPU seconds per order) and a public-C-derived full solver passing main and extra cases with a margin: {len(shifts)} packaged, {sum(z.get('dfs_failed',0) for z in shifts)}/{sum(z.get('dfs_orders',0) for z in shifts)} control misses for those qualified shifts. This is conditioned on qualification; base-plan results above use all measured models. The maintenance feature arm received {rc} feature implementations, {rw} field-corpus programs including {rq} separately written by Qwen, {packages['repo']} full packages. Source generation and corpus success are distinct. Construction and all-version/selection outcome denominators are in FINAL-MEASUREMENTS.md.
- **Learner feedback and selection.**""")
s=s.replace("No external grade or counted-task total is available during the run.", "No external grade or counted-task total is available during the run. {('Frozen independent format/receipt validation: '+str(rr.get('folders'))+' folders, '+str(rr.get('format',{}).get('format_ok'))+' format-valid, '+str(len(rr.get('issues',[])))+' outstanding validation issues.') if rr else 'Final frozen validation is pending.'}")
p.write_text(s)
PY
python3 -m py_compile near_parallel.py final_report.py report_write.py
python3 report_write.py
python3 -u near_parallel.py >logs/near-q 2>&1