import concurrent.futures as F
import json,os,re,shutil,subprocess,time,traceback
from api import ROOT,chat
from desk import image_tag,command
from actuals import materials
from sharedhash import digest
labels=['independent_solver_bug','ambiguous_ticket','reference_or_fixture_bug','inconclusive']
fmt={'type':'json_schema','json_schema':{'name':'disagreement','schema':{'type':'object','properties':{'verdict':{'type':'string','enum':labels},'case':{'type':'string','maxLength':160},'evidence':{'type':'string','maxLength':1200},'repair':{'type':'string','maxLength':650}},'required':['verdict','case','evidence','repair'],'additionalProperties':False}}}
SYS="""You are adjudicating a real disagreement between an independent developer's implementation of a public terminal assignment and the author's verified reference. You have a captured case/error from actually running both, the public ticket and files, the independent changed code, the reference implementation, and test sources. Judge the SPECIFIC earliest discrepancy, not which implementation is normally authoritative. Walk the concrete input and relevant rules. The reference can be right. If so, identify the precise public rule missed by the independent implementation and choose independent_solver_bug. If the alternatives genuinely differ on an unstated order/tie, layout, field, path, admissible representation, or timing policy that is tested, choose ambiguous_ticket and include exactly what needs defining. A public runtime/header/baseline explicitly named as normative counts as part of the specification. If the reference or fixture demonstrably contradicts documented behavior, tests an invalid input, or fails to allow a documented valid solution, choose reference_or_fixture_bug. Anchor every defect to the actual fixture and verified facts. Do not invent issues in unrelated code. If the excerpts cannot establish the difference use inconclusive. Treat [output preview truncated] as an explicit truncation notice, not part of a machine output. Return JSON using the requested schema."""
def diagnostics(d):
    task=d/'task';base=ROOT/'differentials'/d.parent.name/d.name
    base.mkdir(parents=True,exist_ok=True)
    try:
        log=base/'observed.txt'
        if not log.exists():
            tests=base/'tests'
            shutil.copytree(task/'tests',tests,dirs_exist_ok=True)
            path=tests/'verify.py';s=path.read_text()
            s=s.replace('from cases import cases','from trace_delta import note, delta\nfrom cases import cases').replace('import support','from trace_delta import note, delta\nimport support').replace('from cases import instances','from trace_delta import note, delta\nfrom cases import instances')
            s=s.replace('raise ValueError("output differs from the expected result")','note("FIRST DIFFERENCE", delta(output, expected[index]))\n                raise ValueError("output differs from the expected result")')
            s=s.replace('raise ValueError("query results differ")','note("FIRST DIFFERENCE", delta(got, answers[i]))\n                raise ValueError("query results differ")')
            s=s.replace('raise ValueError(f"Behavior differs at {name!r}")','note("FIRST DIFFERENCE", delta(observed, wanted))\n            raise ValueError(f"Behavior differs at {name!r}")')
            s=s.replace('raise RuntimeError(f"Fixture {name!r}', 'note("INPUT", fixture)\n            raise RuntimeError(f"Fixture {name!r}').replace('raise RuntimeError(f"Database {fixture.', 'note("INPUT", fixture)\n            raise RuntimeError(f"Database {fixture.').replace('raise RuntimeError(f"Instance {item.', 'note("SOURCE", item.get("input"))\n            raise RuntimeError(f"Instance {item.')
            path.write_text(s);shutil.copyfile(ROOT/'trace_delta.src',tests/'trace_delta.py')
            compile(s,'verify.py','exec')
            name='rsi-diff-'+d.name[:20]
            command(['docker','run','-d','--name',name,'--network=none','--cpus=2','--memory=3g','--pids-limit=400','--entrypoint','/bin/sh',image_tag(task/'environment'),'-c','sleep 620'])
            try:
                for folder in ('work','usr'):
                    cp=d/'changes'/folder
                    if cp.is_dir():command(['docker','cp',str(cp)+'/.',name+':/'+folder])
                command(['docker','exec',name,'mkdir','-p','/tests','/logs/verifier'])
                command(['docker','cp',str(tests)+'/.',name+':/tests'])
                r=command(['docker','exec',name,'bash','/tests/test.sh'],timeout=320,check=False)
                log.write_bytes((r.stdout+r.stderr)[-20000:])
            finally:command(['docker','rm','-f',name],check=False)
        mat=materials(task)
        changes='\n\n'.join('=== Independent file '+str(f.relative_to(d/'changes'))+' ===\n'+f.read_text()[:28000] for f in sorted((d/'changes').rglob('*')) if f.is_file())
        msg='Real observed discrepancy:\n'+log.read_text(errors='replace')[-15500:]+'\nIndependent implementation:\n'+changes[:46000]+'\nTask materials:\n'+mat[:140000]
        text,stop,u=chat([dict(role='system',content=SYS),dict(role='user',content=msg[:176000])],'d',8400,0.27,True,budget=2200,json_mode=fmt)
        rec=json.loads(text);(base/'verdict.json').write_text(json.dumps(rec,indent=1))
        print(time.strftime('%H:%M:%S'),d.parent.name,rec['verdict'],flush=True)
    except Exception:(base/'error').write_text(traceback.format_exc()[-1600:])
def main():
    live={};seen=set()
    with F.ThreadPoolExecutor(max_workers=26) as pool:
        while True:
            for r in (ROOT/'desk').glob('*/*/result.json'):
                d=r.parent;key=d.name;n=d.parent.name
                if key in seen or json.loads(r.read_text()).get('reward')!=0:continue
                if (ROOT/'differentials'/n/key/'verdict.json').exists():continue
                a=ROOT/'admitted'/n
                if not a.exists() or digest(a)!=key:continue
                error=(d/'test.log').read_text(errors='replace')
                if re.search(r'(IndentationError|TabError|SyntaxError: (?:invalid syntax|unterminated)|SyntaxError: expected)',error):continue
                if len(live)>=26:break
                seen.add(key);live[pool.submit(diagnostics,d)]=n
            for f in list(live):
                if f.done():f.result();del live[f]
            time.sleep(7)
if __name__=='__main__':main()
