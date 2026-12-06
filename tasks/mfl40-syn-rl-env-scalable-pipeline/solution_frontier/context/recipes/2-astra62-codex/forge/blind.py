from pathlib import Path
import concurrent.futures as F,json,os,re,shutil,subprocess,time,traceback
from api import ROOT,chat
from sections import body
from sharedhash import digest
from refine import kindof
schema={'type':'object','properties':{'classification':{'type':'string','enum':['reference_defect','ticket_ambiguity','invalid_probe','correct_reference']},'explanation':{'type':'string','maxLength':820},'case_name':{'type':'string','maxLength':100}},'required':['classification','explanation','case_name'],'additionalProperties':False}
def inspect(t,key):
    folder=ROOT/'blind'/t.name/key;folder.mkdir(parents=True,exist_ok=True)
    try:
        demo=t/'environment/work'
        if not (demo/'EXAMPLE.md').exists():return
        public=(t/'instruction.md').read_text()+'\nExample instructions and outputs:\n'+(demo/'EXAMPLE.md').read_text()
        for p in demo.rglob('*'):
            if p.is_file() and p.name!='EXAMPLE.md' and p.stat().st_size<2200:
                data=p.read_bytes()
                try:value=data.decode('utf-8')
                except UnicodeError:value='hex: '+data.hex()
                public+='\n'+str(p.relative_to(demo))+'\n'+value
        txt,stop,usage=chat([dict(role='system',content=(ROOT/'blind_prompt').read_text()),dict(role='user',content=public)],'d',9500,0.48,True,budget=2500)
        if '=== PROBES ===' not in txt:
            (folder/'skipped').write_text('No definite JSON cases');return
        source=body(txt.rsplit('=== PROBES ===',1)[1])
        compile(source,'probes.py','exec')
        tests=folder/'tests';tests.mkdir(exist_ok=True);tests.chmod(0o700)
        (tests/'probes.py').write_text(source);(tests/'cases.py').write_text('def cases(): return []\n')
        shutil.copy(t/'tests/verify.py',tests/'verify.py')
        img='python:3.12-slim-bookworm'
        cmd=['docker','run','--rm','--network=none','--read-only','--tmpfs','/tmp:rw,exec,mode=1777,size=256m','--memory=900m','--cpus=1.5','--pids-limit=64','-v',f'{tests}:/tests:ro','-v',f'{demo}:/work:ro','-v',f'{t}/solution/{t.name}:/usr/local/bin/{t.name}:ro','-v',f'{ROOT}/blind_capture.py:/capture.py:ro','-e','PYTHONDONTWRITEBYTECODE=1',img,'python3','/capture.py']
        r=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=150)
        if r.returncode:raise ValueError(r.stderr.decode(errors='replace')[-1000:])
        values=json.loads(r.stdout)
        (folder/'values.json').write_text(json.dumps(values,indent=1))
        bad=[v for v in values if not v['agreed']]
        if bad:
            diagnostic=json.dumps(bad[:3],ensure_ascii=False,indent=1)[:10000]
            prompt="""Independently adjudicate a discrepancy between a terminal tool's public specification, its actual reference behavior and proposed third-party test cases. The proposed manually derived expected answer may be wrong, even if it looks plausible. Ask whether a specific proposed case is within the documented input domain (including exact file format) and whether its asserted answer follows all the rules. Examine the actual program. If one valid case exposes a real bug or a material ambiguity that makes a unique golden output unfair, report that single concrete case and explain the contradictory rule/result. Otherwise classify the probe as invalid or the reference as correct. Do not find imaginary errors in unrelated formats, sampling or out-of-domain inputs. Return the required JSON."""
            msg=public+'\n\nObserved discrepancies (case.want is proposed, got is actual):\n'+diagnostic+'\n\nActual implementation:\n'+(t/'solution'/t.name).read_text()
            report,reason,usage=chat([dict(role='system',content=prompt),dict(role='user',content=msg)],'d',8200,0.26,True,budget=2300,json_mode={'type':'json_schema','json_schema':{'name':'discrepancy','schema':schema}})
            verdict=json.loads(report)
        else:verdict={'classification':'agreement','case_name':'','explanation':''}
        verdict['agreed']=len(values)-len(bad);verdict['total']=len(values)
        (folder/'verdict.json').write_text(json.dumps(verdict,indent=1));print(time.strftime('%H:%M:%S'),t.name,verdict['classification'],verdict['agreed'],len(values),flush=True)
    except Exception:
        (folder/'error').write_text(traceback.format_exc()[-1400:])
def main():
    seen=set();jobs={}
    with F.ThreadPoolExecutor(max_workers=16) as pool:
        while True:
            for t in sorted((ROOT/'admitted').iterdir(),key=lambda t:t.stat().st_mtime_ns):
                if t.name.startswith('.') or not (t/'task.toml').exists():continue
                if kindof(t.name)[0]!='cli_prompt':continue
                key=digest(t)
                if key in seen or (ROOT/'blind'/t.name/key/'verdict.json').exists():continue
                q=ROOT/'qa'/t.name/(key+'.json')
                if not q.exists() or json.loads(q.read_text())['decision']!='accept':continue
                if len(jobs)>=16:break
                seen.add(key);jobs[pool.submit(inspect,t,key)]=t.name
            for f in list(jobs):
                if f.done():f.result();del jobs[f]
            time.sleep(5)
if __name__=='__main__':main()
