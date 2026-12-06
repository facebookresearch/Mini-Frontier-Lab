from concurrent.futures import ThreadPoolExecutor
from collections import Counter,defaultdict
from api import ROOT
from sharedhash import digest
from rollstats import getstats
from improve import go
import json,time,traceback
def main():
    active={};seen=set()
    with ThreadPoolExecutor(max_workers=36) as pool:
        while True:
            try:
                st=getstats();historical=defaultdict(list)
                for (name,key),r in st.items():historical[name].append(list(r.values()))
                priority=[]
                for result in (ROOT/'desk').glob('*/*/result.json'):
                    if json.loads(result.read_text()).get('reward')!=1:continue
                    k=result.parent.name;n=result.parent.parent.name
                    if k in seen or (ROOT/'improvelocks'/n).exists():continue
                    task=ROOT/'reviewed'/n
                    if not (task/'task.toml').exists() or digest(task)!=k:continue
                    q=ROOT/'qa'/n/(k+'.json')
                    if not q.exists():continue
                    j=json.loads(q.read_text())
                    if j.get('decision')!='accept':continue
                    if any(x.count('F')>=2 and x.count('S')<=2 for x in historical[n]):continue
                    if (ROOT/'upgrades'/n/k/'finished').exists() or (ROOT/'upgrades'/n/k/'exhausted').exists():continue
                    already=[p for p in (ROOT/'upgrades'/n).glob('*/reason.txt') if (p.parent/'finished').is_file() and p.read_text().splitlines()[0]=='hard']
                    if already:continue
                    vals=list(st.get((n,k),{}).values())
                    if 'F' in vals and 'S' not in vals:continue
                    kind=(ROOT/'queue'/n).read_text().strip()
                    priority.append((j.get('difficulty',3),{'sql_prompt':0,'repospec':1,'cli_prompt':2}.get(kind,3),n,k,result.parent))
                for _,_,n,k,p in sorted(priority):
                    if len(active)>=36:break
                    reason=('A fresh DeepSeek implementation built using only the public ticket and starting checkout passed the complete private verifier in a single response. This is a development signal, not a Qwen attempt. Extend the underlying engineering problem so an inference or repair which suffices for the old profile genuinely fails a substantive new requirement. Prefer coexisting historical representations, complex boundary semantics, an adjoint/inverse with a constructive witness, a compilable stored artifact, nontrivial incremental maintenance, or similar DOMAIN-SPECIFIC engineering, whichever actually fits. A core extension needs natural motivation, precise semantics and distinguishing black-box verification, while preserving original behavior. Only one cohesive extension. The existing ticket must still make sense to users. Do not add arbitrary switches, failing environment setup, faster artificial deadlines, unrelated objectives or brittle formatting. For a repository, make the change necessary in real public functions that compile/run. For SQL, exercise actual mutations, multi-row effects or nonlocal maintenance when relevant. For a public companion or baseline, keep original and updated canonical semantics aligned. Prior reviewer assessment: '+json.loads((ROOT/'qa'/n/(k+'.json')).read_text()).get('challenge',''))
                    seen.add(k);active[pool.submit(go,n,k,'hard',reason)]=n
                for f in list(active):
                    if f.done():f.result();del active[f]
            except Exception as e:print('challenge loop',str(e)[-160:],flush=True)
            time.sleep(7)
if __name__=='__main__':main()
