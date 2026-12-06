"""Design integrated revisions only when multiple concrete successful implementations indicate an easy task."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import json,time,traceback
from pathlib import Path
from api import ROOT,chat
from actuals import public,texts
from improve import go
from rollstats import getstats
from sharedhash import digest
from passing_counterexamples import candidate_sources
STORE=ROOT/'integrated-revisions';STORE.mkdir(exist_ok=True)
PROMPT="""Act as the maintainer of the real software system described here. Multiple independent developer implementations have already solved its current behavior. Design ONE genuinely demanding, naturally integrated change to the same core subsystem. Pick a realistic nonlocal case the current implementation and earlier attempts fundamentally cannot handle, e.g. a real format feature omitted by the current reader, retraction/correction of persisted overlapping state, an exact certificate/optimality requirement, or an inverse that genuinely occurs in this product's workflow. The feature must be fully specifiable and executable offline with this checkout, fit one coherent customer ticket, and admit a general computed solution plus black-box independent observations. Avoid cosmetic output fields, an arbitrary switch, unrelated modules, contrived timing rules or ambiguous ties. The new problem should need a substantial design change even for an engineer who already solved the old one. Return a brief implementable design, the exact input and output or behavioral semantics the revised public contract would need, and 3 concrete regression case constructions where **both previously working solutions are actually insufficient under the legitimately expanded contract**. Do not prescribe an arbitrary implementation or write a story about grading. If a technically elegant and well-motivated expansion cannot be stated concisely, return KEEP. No offensive security, weapons or biology."""
def author(t,k,why):
    n=t.name;d=STORE/n/k;d.mkdir(parents=True,exist_ok=True)
    try:
        alt=ROOT/'desk'/n/k
        payload=why+'\nOriginal topic:\n'+(ROOT/'ideas'/n).read_text()+'\nUser-facing project:\n'+public(t)[:48000]+'\nCurrent general implementation:\n'+texts(t,'solution')[:44000]
        if (alt/'changes').is_dir():payload+='\nSuccessful independent solution:\n'+candidate_sources(alt)[:28000]
        ans,stop,_=chat([dict(role='system',content=PROMPT),dict(role='user',content=payload[:142000])],'d',6000,.50,True,budget=1700)
        (d/'design').write_text(ans)
        if not ans.strip() or ans.strip()=='KEEP' or stop!='stop':return
        if digest(ROOT/'reviewed'/n)!=k:return
        explanation=why+'\nA maintainer proposed this bounded change after comparing the actual previous implementations. Adopt it or a narrower rigorous variant if needed. Preserve documented existing behavior where compatible and verify the new cases explicitly.\n'+ans[:6500]
        go(n,k,'hard',explanation)
        job=ROOT/'upgrades'/n/k/'finished'
        if job.exists():
            (d/'outcome').write_text(job.read_text());print(time.strftime('%H:%M:%S'),n,job.read_text()[:10],flush=True)
    except Exception:(d/'error').write_text(traceback.format_exc()[-1000:])
def main():
    seen=set();live={}
    with ThreadPoolExecutor(max_workers=24) as pool:
        while True:
            cand=[];stats=getstats()
            rows=json.loads((ROOT/'selection/rows.json').read_text());solid={r['name'] for r in rows if not r['flags'] and r['samples'].count('F')>=2}
            for r in rows:
                n,k=r['name'],r['key']
                if r['flags'] or not r['latest'] or n in solid or k in seen or (STORE/n/k).exists() or (ROOT/'improvelocks'/n).exists():continue
                if (ROOT/'upgrades'/n/k/'reason.txt').exists():continue
                earlier=[p for p in (ROOT/'upgrades'/n).glob('*/reason.txt') if p.read_text().startswith('hard\n') and (p.parent/'finished').exists()]
                if len(earlier)>1:continue
                sc=list(stats.get((n,k),{}).values())
                if 'F' in sc:continue
                replay=[json.loads(p.read_text()) for p in (ROOT/'rollout-replays'/n/k).glob('upgrade-*/cross-grade.json')]
                reg=ROOT/'regress-upgrades'/n/k/'outcome.json';rg=json.loads(reg.read_text()) if reg.exists() else {}
                if sc.count('S')>=2:
                    level,why=0,'At least two fully finished local Qwen terminal submissions already solve this exact revision.'
                elif any(v['revised_replay_reward']==1 for v in replay) and (r['desk']==1 or earlier):
                    level,why=1,'An earlier Qwen submission was re-executed successfully on its original snapshot and the very same commands also passed this later version.'
                elif rg.get('previous_reference')==1 and rg.get('previous_independent')==1:
                    level,why=2,'Both the original reference and an independently successful implementation still pass this revised suite unchanged.'
                elif earlier and r['desk']==1 and r['depth']<=3.5:
                    level,why=3,'A fresh independent implementation in a single response again passed the new verifier after an earlier round of strengthening.'
                else:continue
                if not earlier and level>=2:continue
                cand.append((level,r['depth'],n,k,why,Path(r['path'])))
            for _,__,n,k,why,t in sorted(cand):
                if len(live)>=24:break
                seen.add(k);live[pool.submit(author,t,k,why)]=n
            for f in list(live):
                if f.done():f.result();del live[f]
            time.sleep(9)
if __name__=='__main__':main()
