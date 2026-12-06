"""Exercise two genuine implementations that both pass, with fresh public-domain boundary cases."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json,os,re,shutil,sys,subprocess,time,traceback
from pathlib import Path
from actuals import public,texts
from api import ROOT,chat
from compare_changes import trial
from desk import image_tag
from refine import serialized
from sections import parse
from sharedhash import digest

STORE=ROOT/'cross-inputs';STORE.mkdir(exist_ok=True)
GEN="""You are doing differential testing of TWO independently written implementations of one developer ticket. Both already passed every original private regression. Find a *valid, fully specified* case from the existing public domain that exposes a meaningful behavior the shorter or more superficial implementation missed. Actually reason from both sources. A difference must follow the stated contract or explicitly normative code, not an arbitrary tie break, unsupported malformed input or performance trick. Keep the existing task scope and the two programs unchanged. Construct one or more small case(s) that can be run normally, named extra-boundary-... . You may alternatively generate a small principled deterministic family around a delicate boundary. Do not inspect the candidate source from the test, hard-code any known implementation's filename, select by outputs, use timing as an oracle, or assume private methods. If both genuinely handle the plausible cases correctly or no meaningful difference is justified, reply exactly NO DIFFERENCE. Otherwise return === RATIONALE === with the exact existing rule and the predicted semantic divergence, then === FIXTURE === with ONLY the extra complete Python function plus optional helper definitions. This small source will be appended to the existing fixture module and exercised as another case. The generator must not call the reference implementation. Use helper names beginning with _extra so as to avoid collisions. Names and args must conform to the actual PUBLIC interface. Do not repeat the earlier fixtures. General correctness is valued above forcing a disagreement."""
JUDGE="""You adjudicate a concrete differential test. Two independently developed implementations both passed all of the original regression suite. A new probe now distinguishes them: the reference passed it, a previously successful alternative actually failed. Inspect the public requirements independently; the proposed probe author can be mistaken. Classify 'clear_alternative_bug' ONLY if the input is within the explicit domain, the public documents or normative runtime uniquely require the reference behavior (including ordering/ties or acceptance), AND the test observes the normal interface. Use 'reference_bug' if a valid case actually demonstrates that the reference contradicts the public requirement, 'underspecified' if the reasonable alternative should also be allowed, and 'invalid_probe' if invalid or inconclusive. Check that the new fixture has no internal dependency, incidental formatting constraints or assumptions about source names not in the contract. Provide a single short evidence string identifying a concrete input and rule. Do not approve on the basis that the reference consistently returns a value."""
FMT={'type':'json_schema','json_schema':{'name':'counterexample_verdict','schema':{'type':'object','properties':{'verdict':{'type':'string','enum':['clear_alternative_bug','reference_bug','underspecified','invalid_probe']},'evidence':{'type':'string','maxLength':950}},'required':['verdict','evidence'],'additionalProperties':False}}}

def candidate_sources(d):
    b=d/'changes';entries=[]
    for f in sorted(b.rglob('*')):
        if f.is_file():
            s=f.read_text(errors='replace')
            if '\0' not in s:entries.append(str(f.relative_to(b))+'\n'+s[:24000])
    return '\n\n'.join(entries)[:45000]

def run(task,k,iteration,*,alternative=None,location=None,target_clause=''):
    n=task.name;desk=alternative or ROOT/'desk'/n/k;loc=location or STORE/n/k/f'pass-{iteration}';loc.mkdir(parents=True,exist_ok=True)
    try:
        orig=loc/'task';shutil.copytree(task,orig,dirs_exist_ok=True)
        if digest(orig)!=k:return
        origin=ROOT/'revisions'/n/'final.txt'
        # Select the source corresponding to the actual immutable checked version.
        reviewed=ROOT/'reviewed'/n
        if not origin.exists() or digest(reviewed)!=k:return
        source=origin.read_text();base=parse(source)
        if digest(reviewed)!=k:return
        typ=(ROOT/'queue'/n).read_text().strip()
        if typ=='repospec': key='FILE test/scenarios.py'; signature='observations';addname='additional_observations';args='box'
        elif typ=='plan_prompt':key='SCENARIOS';signature='instances';addname='additional_instances';args=''
        else:key='SCENARIOS';signature='cases';addname='additional_cases';args=''
        prev=base[key]
        kind={'repospec':"""Define additional_observations(box), yielding (unique case name, JSON-serializable semantic observation). The supplied support.run is the only way to invoke candidate/native code. Use independent client(s) written as literals under box, or documented tools/files already there; do not import a candidate into the verifier. Never expect a private helper/symbol or inspect source. The reference checkout overlaid with the known fix and the other candidate checkout each have only public files. A positive data-dependent observation is compared across the two. Do not yield unstable filesystem addresses/timestamps. Ensure an earlier scenario removing or generating files does not affect this case; prepare necessary temporary subdirectories and rebuild using the real public API.""",
              'sql_prompt':"""Define additional_cases() yielding schema/setup/steps case dictionaries strictly like the existing SQL fixtures exercising the installed migration; include actual query results through meaningful operations. Rely on the existing /work/schema.sql contract for constraints, order only when semantically defined or sorted by SQL.""",
              'plan_prompt':"""Define additional_instances() yielding dicts with name, input and a feasible independently constructed witness if appropriate. The validator grades the candidate plan's feasibility/optimal cost, no representation tie restriction. Keep bounds modest, and do not guess an optimal objective.""",
              'source_prompt':"""Define additional_cases() yielding fixture dicts {name, files, steps}. Use the existing fixture_writer producer to construct the data where applicable. Each step MUST include expect: an independent public-contract JSON stdout value. Use actual byte inputs, command args and proper out mode. Validate the exact producer API using the code supplied.""",
              'perf_prompt':"""Define additional_cases() yielding {name,files,steps} exactly like the existing suite. Derive from the public baseline semantics. Prefer a small distinguishing correctness corner over a timing case; keep the honest baseline tractable on any added small probes.""",
              'cli_prompt':"""Define additional_cases() yielding dicts {name,files,steps}, with actual case-file contents as str or bytes. Steps take args (strings), optional stdin text/bytes, out as a literal format mode json/jsonl/text/bytes/ignore, optional check (relative output path -> format mode), optional rc (status). For JSON stdout, include a small independently calculated expect when certain. Never put an expected literal in out/check."""}[typ]
        public_text=public(orig)
        alt=candidate_sources(desk);ref=texts(orig,'solution')[:49000]
        if not alt:return
        packet='Public task and starter:\n'+public_text[:42000]+'\nImplementation A (author):\n'+ref+'\nImplementation B (independent, also passed):\n'+alt+'\nExisting tested cases:\n'+prev[:25000]
        if target_clause:
            packet+='\nA development-only mutation replaced one uncovered operation by NotImplementedError. It passed the full original suite. The substantive PUBLIC rule to exercise is: '+target_clause+'\nConstruct a valid case that requires this rule through the normal documented interface. Do not change the task or invent a rule. Apply the same high standard of public-domain evidence.'
        if iteration:
            old=loc.parent/'pass-0'/'reason';packet+='\nEarlier probe did not distinguish the programs: '+(old.read_text() if old.exists() else '')[:1600]+'. Try a different rule, or answer NO DIFFERENCE.'
        resp,stop,u=chat([dict(role='system',content=GEN+'\n'+kind),dict(role='user',content=packet[:169000])],'d',9000,.5,True,budget=2200)
        (loc/'reply').write_text(resp)
        if stop!='stop' or '=== FIXTURE ===' not in resp:
            (loc/'status').write_text('no probe');return
        reason,code=resp.split('=== FIXTURE ===',1);reason=reason.replace('=== RATIONALE ===','').strip()[:2500]
        from sections import body
        code=body(code);compile(code,'proposed-extra','exec')
        if not re.search(r'(?m)^def '+addname+r'\(',code):
            (loc/'status').write_text('no requested generator');return
        (loc/'reason').write_text(reason);(loc/'probes.py').write_text(code)
        base[key]=prev.rstrip()+'\n\n'+code+'\n_original_before_independent_probe = '+signature+'\n\ndef '+signature+'('+args+'):\n    yield from _original_before_independent_probe('+args+')\n    yield from '+addname+'('+args+')\n'
        updated=loc/'updated.txt';updated.write_text(serialized(base))
        built=loc/'prepared';cap=subprocess.run([sys.executable,str(ROOT/'build_one.py'),typ,n,str(updated),str(built),str(loc/'work')],capture_output=True,timeout=500)
        if cap.returncode:
            (loc/'status').write_text('reference probe rejected');(loc/'reference.error').write_bytes((cap.stdout+cap.stderr)[-3300:]);return
        new=built/n
        if image_tag(orig/'environment')!=image_tag(new/'environment'):
            (loc/'status').write_text('unrelated environment delta');return
        observed=trial(desk/'changes',new,'rsi-crossprep-'+k[:14]+str(iteration),'independent',loc)
        if observed==1:(loc/'status').write_text('both pass');return
        evidence=(loc/'independent.log').read_text(errors='replace')[-2400:]
        payload=packet+'\nFresh added fixture:\n'+code+'\nProposed reason:\n'+reason+'\nObserved alternative failure:\n'+evidence
        ans,stop,u=chat([dict(role='system',content=JUDGE),dict(role='user',content=payload[:178000])],'d',6800,.22,True,budget=2000,json_mode=FMT)
        verdict=json.loads(ans);(loc/'verdict.json').write_text(json.dumps(verdict,indent=1))
        if verdict['verdict']!='clear_alternative_bug':
            (loc/'status').write_text(verdict['verdict'])
            if verdict['verdict']=='reference_bug':
                f=ROOT/'specific-findings'/n/(k+'.txt');f.parent.mkdir(exist_ok=True)
                if not f.exists():f.write_text('Cross-check between two implementations exposed a contract error: '+verdict['evidence']+'\nFixture:\n'+code[:6500])
            return
        lock=ROOT/'improvelocks'/n
        for i in range(9):
            try:lock.mkdir();break
            except FileExistsError:
                if digest(reviewed)!=k:(loc/'status').write_text('superseded');return
                time.sleep(4)
        else:(loc/'status').write_text('awaiting source lock');return
        try:
            if digest(reviewed)!=k:(loc/'status').write_text('superseded');return
            dest=loc/'prior';os.rename(reviewed,dest);os.rename(new,reviewed)
            (loc/'prior-source.txt').write_text(source);origin.write_text(updated.read_text())
            (loc/'installed').write_text(digest(reviewed));(loc/'status').write_text('installed independently witnessed regression')
            print(time.strftime('%H:%M:%S'),'installed',n,verdict['evidence'][:140],flush=True)
        finally:lock.rmdir()
    except Exception:(loc/'error').write_text(traceback.format_exc()[-1600:])

def main():
    live={};seen=set()
    with ThreadPoolExecutor(max_workers=28) as pool:
        while True:
            try:
                candidates=[]
                for f in (ROOT/'desk').glob('*/*/result.json'):
                    k=f.parent.name;n=f.parent.parent.name
                    if json.loads(f.read_text())['reward']!=1 or (ROOT/'improvelocks'/n).exists():continue
                    t=ROOT/'admitted'/n
                    if not t.is_dir() or digest(t)!=k:continue
                    q=ROOT/'qa'/n/(k+'.json')
                    if not q.exists() or json.loads(q.read_text())['decision']!='accept':continue
                    if any((STORE/n).glob('*/*/installed')):continue
                    att=0
                    first=STORE/n/k/'pass-0'
                    if first.exists():
                        if not (first/'status').exists() or (first/'status').read_text() not in ('both pass','reference probe rejected') or not (first/'reason').exists():continue
                        att=1
                    if (k,att) in seen or (STORE/n/k/f'pass-{att}').exists():continue
                    # Prioritize an authentic boundary gap in already strengthened/easy-to-solve tasks.
                    recent=any((j.parent/'reason.txt').read_text().startswith('hard\n') for j in (ROOT/'upgrades'/n).glob('*/finished'))
                    candidates.append((att,0 if recent else 1,f.stat().st_mtime_ns,t,k))
                for att,_,__,t,k in sorted(candidates):
                    if len(live)>=28:break
                    seen.add((k,att));live[pool.submit(run,t,k,att)]=t.name
                for f in list(live):
                    if f.done():f.result();del live[f]
            except Exception:print(traceback.format_exc()[-800:],flush=True)
            time.sleep(8)
if __name__=='__main__':main()
