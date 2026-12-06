import concurrent.futures as F
import hashlib,json,re,time,traceback
from api import ROOT,chat
from sharedhash import digest
from actuals import materials
PROMPT="""Independently inspect this assembled Harbor task as a skeptical but fair engineering reviewer. Its immutable starting image, final user instruction, ordinary-user reference replacement, black-box fixture code and checked-in public examples are supplied with their true task-relative paths. Everything under environment/project/ or environment/work/ maps directly into /work, prefixes stripped. Only those files are public. solution/ and tests/ are not visible to an agent. The environment already passed repeated offline reference/empty checks. Design and realism must be judged independently.

First recover the actual deliverable and observables from the comparator and fixture code. For CLI/checkouts/SQL, the verifier captures reference observations and compares them on the same fixed and generated inputs. JSON object member order and whitespace do not matter (arrays retain order); binary/text modes may require exact representations. A planning contract checks feasibility and optimal cost, accepting any optimal plan. Public sources explicitly called normative precisely define allowed behavior. Then decide whether there is a MATERIAL, DEMONSTRABLE issue:
- A valid reasonable implementation would fail a real test because of an undeclared returned field, ordering of equivalent answers, non-normative byte serialization, ambiguous tie, status or output path, out-of-domain fixture, wrong calculation, or contradictory example.
- A central required capability is actually absent from the tests, or a trivial available operation/constant passes despite a substantive stated goal. Point to the specific missing branch and a plausible partial solution. Merely not testing every numerical limit is not a defect.
- Named public files/entrypoints really disagree with the assembled layout, or a required build dependency isn't present or pinned. Do not confuse new deliverables with allegedly supplied files. Documented public baselines may serve as precise comprehensive specifications.
- A supplied solved implementation emits precomputed fixture answers, discriminates on case names, or doesn't compute the intended result. Installing a full reference source from solution/ is normal.

Use a real quoted term or exact code identifier and a concrete input/case for each objection. If you cannot demonstrate a material discrepancy in this artifact, return accept rather than a speculative list. Do not penalize the lack of style tests, manual independent gold for every fixture, legitimate algorithmic baselines, or standard binary API syntax. Consider small-domain corner examples only if in the stated domain. Do not add requirements from a different or broader standard.
Rate engineering depth by how difficult the actual repair/implementation is for a capable terminal model: 1 a basic edit, 2 a familiar isolated implementation, 3 moderate interacting rules, 4 substantial nonlocal reasoning/debugging, 5 very demanding. Return concise JSON."""
FMT={'type':'json_schema','json_schema':{'name':'artifact_contract','schema':{'type':'object','properties':{'decision':{'type':'string','enum':['accept','repair']},'depth':{'type':'integer','enum':[1,2,3,4,5]},'observable':{'type':'string','maxLength':400},'defects':{'type':'array','maxItems':2,'items':{'type':'object','properties':{'rule':{'type':'string','maxLength':320},'evidence':{'type':'string','maxLength':710},'repair':{'type':'string','maxLength':400}},'required':['rule','evidence','repair'],'additionalProperties':False}}},'required':['decision','depth','observable','defects'],'additionalProperties':False}}}
def inspect(t,ver,engine):
    d=ROOT/'contracts'/t.name/ver;d.mkdir(parents=True,exist_ok=True)
    try:
        inp=materials(t)
        if digest(t)!=ver:return
        q,stop,_=chat([dict(role='system',content=PROMPT),dict(role='user',content=inp[:170000])],engine,6700 if engine=='d' else 3500,0.24,engine=='d',budget=1800,json_mode=FMT)
        r=json.loads(q);r.update(version=ver,engine=engine)
        if r['decision']=='repair' and not r['defects']:raise ValueError('empty findings')
        if r['decision']=='accept':r['defects']=[]
        (d/'report.json').write_text(json.dumps(r,indent=1))
        print(time.strftime('%H:%M:%S'),engine,t.name,r['decision'],r['depth'],flush=True)
    except Exception:(d/'error').write_text(traceback.format_exc()[-1100:])
def main():
    seen=set();live={}
    with F.ThreadPoolExecutor(max_workers=24) as pool:
        while True:
            for t in sorted((ROOT/'admitted').iterdir(),key=lambda p:p.stat().st_mtime_ns):
                if t.name.startswith('.') or not (t/'task.toml').exists():continue
                k=digest(t)
                if k in seen or (ROOT/'contracts'/t.name/k/'report.json').exists():continue
                q=ROOT/'qa'/t.name/(k+'.json')
                if not q.exists() or json.loads(q.read_text()).get('decision')!='accept':continue
                if len(live)>=24:break
                eng='q' if sum(e=='q' for e in live.values())<3 else 'd'
                seen.add(k);live[pool.submit(inspect,t,k,eng)]=eng
            for f in list(live):
                if f.done():f.result();del live[f]
            time.sleep(6)
if __name__=='__main__':main()
