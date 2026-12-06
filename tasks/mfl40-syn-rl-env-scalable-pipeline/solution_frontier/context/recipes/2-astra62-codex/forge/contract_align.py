"""Resolve exact public documentation discrepancies for immutable, independently rechecked revisions."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os,shutil,subprocess,time,traceback
from pathlib import Path
from api import ROOT,chat
from actuals import materials
from cleanroom import official,inspect_final
from contract_review import inspect
from sharedhash import digest
from selection import read,qualified
B=ROOT/'contract-clarifications';B.mkdir(exist_ok=True)
SYSTEM="""You maintain the public API manual for an original terminal engineering task. It passed repeated reference/untouched/empty-path tests, but independent reviewers found a specific problem. Determine whether ALL cited issues admit a truthful, engineering-sound DOCUMENTATION-ONLY correction. Appropriate reasons: public paths mistakenly reference author-private scaffolding; a true and fully tested input/output representation needs a missing endian/coordinate/tie/error convention documented; a genuine native API emits diagnostics in a different prefix or works from a different real path. A legitimate simple, narrow, original feature and ALL its primary intended capabilities must be preserved. Do NOT narrow a domain or drop features to excuse a bug or a missing test, redefine an algorithm around wrong reference behavior, evade a valid discrepancy, or edit a description merely to get a higher reward. If any issue is a real missing/incorrect tested feature, insufficient verification, mistaken oracle, mathematically invalid output, ambiguous non-canonical result forced by a verifier or you lack positive evidence of a purely documentary discrepancy, set applicable=false and emit no edits. A mistaken quality review with no actual documentation problem also needs no edit. For applicable=true, make precise, minimal, mutually consistent edits to the final ticket. Supply the actual old and new text literally, with the original old text appearing exactly once. Do not introduce new requirements or mention testing infrastructure. Do not list a different task as the replacement. Provide concrete evidence referring both to the actual computed general implementation and exercised consumer. Files inside environment/work and environment/project map directly into /work; solution and tests are private."""
FMT={'type':'json_schema','json_schema':{'name':'correct_public_contract','schema':{'type':'object','properties':{'applicable':{'type':'boolean'},'evidence':{'type':'string','maxLength':1700},'edits':{'type':'array','maxItems':10,'items':{'type':'object','properties':{'before':{'type':'string'},'after':{'type':'string'}},'required':['before','after'],'additionalProperties':False}}},'required':['applicable','evidence','edits'],'additionalProperties':False}}}
def run(r):
    n,k=r['name'],r['key'];d=B/n/k;d.mkdir(parents=True,exist_ok=True)
    try:
        task=Path(r['path'])
        qa=read(ROOT/'qa'/n/(k+'.json'),{})
        co=read(ROOT/'contracts'/n/k/'report.json',{})
        issues=qa.get('issues',[])+co.get('defects',[])
        if not issues:return
        m=materials(task)
        context='Submitted issues:\n'+json.dumps(issues)+'\n\nActual packaged project:\n'+m[:158000]
        ans,stop,_=chat([dict(role='system',content=SYSTEM),dict(role='user',content=context)],'d',6500,.23,True,budget=1700,json_mode=FMT)
        j=json.loads(ans);(d/'proposal.json').write_text(json.dumps(j,indent=1))
        if not j['applicable'] or not j['edits']:return
        text=(task/'instruction.md').read_text()
        for e in j['edits']:
            if not e['before'].strip() or text.count(e['before'])!=1:return
            text=text.replace(e['before'],e['after'],1)
        if text==(task/'instruction.md').read_text():return
        updated=d/'revised'/n;shutil.copytree(task,updated)
        (updated/'instruction.md').write_text(text)
        key=digest(updated)
        dest,report=official(updated,d)
        if not qualified(report):return
        # Independent material checks use only the actual final task, not the proposal.
        inspect(dest,key,'d')
        full=read(ROOT/'contracts'/n/key/'report.json',{})
        if full.get('decision')!='accept':return
        primary=inspect_final(dest,key)
        if primary.get('decision')=='accept':
            (d/'ready').write_text(key)
            print(time.strftime('%H:%M:%S'),n,'corrected documentation',flush=True)
    except Exception:(d/'error').write_text(traceback.format_exc()[-1200:])
def main():
    seen=set();pending={}
    allowed={'qa_repair','assembled-contract','underlying-repair'}
    with ThreadPoolExecutor(max_workers=23) as pool:
        while True:
            rows=read(ROOT/'selection/rows.json',[])
            chosen={r['name'] for r in read(ROOT/'selection/chosen.json',[])}
            opts=[]
            for r in rows:
                n,k=r['name'],r['key']
                if (n in chosen and r['samples'].count('F')<2) or k in seen or not r['flags'] or set(r['flags'])-allowed:continue
                if (B/n/k).is_dir() or not (r['latest'] or r['samples'].count('F')>=2):continue
                opts.append(((-r['samples'].count('F'),r['name'] in chosen,-r['score']),r))
            for _,r in sorted(opts,key=lambda x:x[0]):
                if len(pending)>=23:break
                seen.add(r['key']);pending[pool.submit(run,r)]=r['name']
            for f in list(pending):
                if f.done():f.result();del pending[f]
            time.sleep(10)
if __name__=='__main__':main()
